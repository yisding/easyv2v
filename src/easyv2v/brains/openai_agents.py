"""Adapter for the OpenAI Agents SDK."""

from __future__ import annotations

import copy
import json
import sys
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

from easyv2v.brains._shared import (
    _approval,
    _check_memory,
    _first_line,
    _framework_answer,
    _maybe_await,
    _per_call,
    _request,
    _settled,
    _ToolFailure,
)
from easyv2v.brains.protocol import BrainInfo, ToolControl
from easyv2v.errors import error
from easyv2v.tools import Deny, Replayed

if TYPE_CHECKING:
    from easyv2v.brains.protocol import (
        Brain,
        BrainContext,
        BrainEvent,
        BrainTask,
        BrainThread,
        Deps,
        Memory,
        ToolGateway,
    )


# ---- the adapter -----------------------------------------------------------------------------------------
def OpenAIAgents(agent: Any, *, session_factory: Callable[[str], Any] | None = None, context: Deps = None,
                 run_config: Any = None, max_turns: int = 10, allow_ungated: Sequence[str] = (),
                 memory: Memory = "thread", window: int = 12) -> Brain:
    # allow_ungated: tools that may run without the gate; they are left out of BrainInfo.ungated and its warning
    from agents import Agent

    if not isinstance(agent, Agent):
        raise error("E104", message=f"OpenAIAgents() takes an Agent of the OpenAI Agents SDK, not {type(agent).__name__}")
    if session_factory is not None and not callable(session_factory):
        raise error("E112", message=f"session_factory= is a {type(session_factory).__name__}: one session for every call")
    _check_memory(memory, window)
    return _OpenAIBrain(agent, session_factory, context, run_config, max_turns, tuple(allow_ungated), memory, window)


class _OpenAIBrain:
    def __init__(self, agent: Any, session_factory: Callable[[str], Any] | None, context: Deps, run_config: Any,
                 max_turns: int, allow_ungated: tuple[str, ...], memory: Memory, window: int) -> None:
        self.agent, self.context, self.run_config, self.max_turns = agent, context, run_config, max_turns
        self.session_factory = session_factory
        self.window = window if memory == "window" else None
        self._allow_ungated = allow_ungated
        self._info = _describe(agent, allow_ungated, memory)
        self.needs_live_model = _live(agent, run_config)

    @property
    def info(self) -> BrainInfo:
        return self._info

    async def open(self, conversation_id: str) -> BrainThread:
        if self.window is not None:
            return _OpenAIThread(self, conversation_id, None)
        if self.session_factory is not None:
            return _OpenAIThread(self, conversation_id, await _maybe_await(self.session_factory(conversation_id)))
        from agents import SQLiteSession

        session = SQLiteSession(conversation_id)
        return _OpenAIThread(self, conversation_id, session, close=session.close)

    def _windowed(self, turns: int) -> Brain:
        return _OpenAIBrain(self.agent, self.session_factory, self.context, self.run_config, self.max_turns,
                            self._allow_ungated, "window", turns)


class _OpenAIThread:
    def __init__(self, brain: _OpenAIBrain, conversation_id: str, session: Any,
                 close: Callable[[], None] | None = None) -> None:
        self._brain = brain
        self._id = conversation_id
        self._session = session                            # None: window memory
        self._close = close

    async def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
        from agents import Runner

        brain = self._brain
        staged = None if self._session is None else _StagedSession(self._session, self._id)
        agent = _GatedAgents(ctx.tools).of(brain.agent)
        options: dict[str, Any] = {"session": staged, "context": await _per_call(brain.context, ctx.call),
                                   "run_config": brain.run_config, "max_turns": brain.max_turns}
        result: Any = await Runner.run(agent, _request(task, brain.window), **options)
        while result.interruptions:
            state = result.to_state()
            for item in result.interruptions:
                call_id = getattr(item, "call_id", None) or ""
                refused = await _approval(ctx, item.name or "tool", _parse(item.arguments) or {}, call_id)
                if refused is None:
                    state.approve(item)
                else:
                    state.reject(item, rejection_message=refused)
            result = await Runner.run(agent, state, **options)
        yield _framework_answer(result.final_output)
        if staged is not None and ctx.current:             # a cancelled, failed or superseded run never gets here
            settings = result.last_agent.model_settings.resolve(getattr(brain.run_config, "model_settings", None))
            await _settled(staged.commit(result.last_response_id, settings.store))

    async def steer(self, task: BrainTask) -> bool:
        return False

    async def aclose(self) -> None:
        if self._close is not None:                        # a session of session_factory= belongs to the developer
            self._close()


class _StagedSession:
    """The Session of one run: reads the real one, keeps every change to itself until commit()."""
    def __init__(self, real: Any, conversation_id: str) -> None:
        self.session_id = conversation_id
        self.session_settings = getattr(real, "session_settings", None)
        self._real = real
        self._added: list[Any] = []
        self._popped = 0                                   # items taken off the end of the real session
        self._cleared = False

    async def get_items(self, limit: int | None = None) -> list[Any]:
        if limit is not None and limit <= len(self._added):
            return copy.deepcopy(self._added[len(self._added) - max(limit, 0):])
        older: list[Any] = []
        if not self._cleared:
            older = await self._real.get_items(None if limit is None else limit - len(self._added) + self._popped)
        return [*older[:len(older) - self._popped], *copy.deepcopy(self._added)]

    async def add_items(self, items: list[Any]) -> None:
        self._added += copy.deepcopy(items)

    async def pop_item(self) -> Any:
        if self._added:
            return self._added.pop()
        older = [] if self._cleared else await self._real.get_items(self._popped + 1)
        if len(older) <= self._popped:
            return None
        self._popped += 1
        return older[0]

    async def clear_session(self) -> None:
        self._added, self._popped, self._cleared = [], 0, True

    async def commit(self, response_id: str | None = None, store: bool | None = None) -> None:
        """`response_id`: the last response of the run, which a session may use to compact its history. `store`: does the
        server keep it? None: the default."""
        from agents.memory import OpenAIConversationsSession, is_openai_responses_compaction_aware_session

        if self._cleared:
            await self._real.clear_session()
        for _ in range(self._popped):
            await self._real.pop_item()
        items = self._added
        if isinstance(self._real, OpenAIConversationsSession):       # the SDK does this only when it sees the real type
            from agents.run_internal import session_persistence as sdk

            items = [sdk._sanitize_openai_conversation_item(item) for item in items
                     if not sdk._is_unpersistable_for_openai_conversation(item)]
        if items:
            await self._real.add_items(items)
        if is_openai_responses_compaction_aware_session(self._real):
            known: Any = {"response_id": response_id} | ({} if store is None else {"store": store})
            await self._real.run_compaction(known)         # its own threshold decides; the runner saw only this object


# ---- the gate --------------------------------------------------------------------------------------------
class _GatedAgents:
    """Shallow clones of an agent and of its handoff targets, for one run. Their function tools pass the gate."""
    def __init__(self, gateway: ToolGateway) -> None:
        self._gateway = gateway
        self._clones: dict[int, tuple[Any, Any]] = {}      # id -> (the object with that id, its clone)

    def of(self, agent: Any) -> Any:
        from agents import FunctionTool

        if id(agent) in self._clones:
            return self._clones[id(agent)][1]
        clone = agent.clone(handoffs=[], tools=[_gated(tool, self._gateway) if isinstance(tool, FunctionTool) else tool
                                                for tool in agent.tools])
        self._clones[id(agent)] = self._clones[id(clone)] = (agent, clone)     # before its handoffs: they may lead back
        clone.handoffs += [self._handoff(item) for item in agent.handoffs]
        return clone

    def _handoff(self, item: Any) -> Any:
        from agents import Handoff

        if not isinstance(item, Handoff):
            return self.of(item)
        gated = copy.copy(item)
        invoke = item.on_invoke_handoff

        async def on_invoke_handoff(ctx: Any, arguments: str) -> Any:
            return self.of(await invoke(ctx, arguments))

        gated.on_invoke_handoff = on_invoke_handoff
        target = _target(item)
        if target is not None:
            gated._agent_ref = weakref.ref(self.of(target))
        return gated


def _gated(tool: Any, gateway: ToolGateway) -> Any:
    from agents import default_tool_error_function
    from agents.tool import (
        default_tool_timeout_error_message,
        invoke_function_tool,
        maybe_invoke_function_tool_failure_error_function,
        resolve_function_tool_failure_error_function,
    )

    async def body(ctx: Any, arguments: str) -> Any:
        """The original tool, with its own error texts and timeout. What it turned into a text still raises here."""
        failures: list[Exception] = []

        def noting(texts: Callable[[Any, Exception], Any]) -> Callable[[Any, Exception], Any]:
            async def text(context: Any, failure: Exception) -> Any:
                failures.append(failure)
                return await _maybe_await(texts(context, failure))
            return text

        original = copy.copy(tool)
        texts = resolve_function_tool_failure_error_function(tool, ctx)
        if texts is not None:
            if texts is default_tool_error_function:       # keep run_config.tool_error_formatter, which only the default has
                async def default(context: Any, failure: Exception) -> Any:
                    return await maybe_invoke_function_tool_failure_error_function(function_tool=tool, context=context,
                                                                                   error=failure)
                texts = default
            original._failure_error_function = noting(texts)
            original._use_default_failure_error_function = False
        if tool.timeout_seconds is None or tool._is_agent_tool:
            result = await original.on_invoke_tool(ctx, arguments)
        else:
            original.timeout_error_function = noting(tool.timeout_error_function or (
                lambda _, failure: default_tool_timeout_error_message(tool_name=tool.name,
                                                                      timeout_seconds=tool.timeout_seconds)))
            result = await invoke_function_tool(function_tool=original, context=ctx, arguments=arguments)
        if failures:
            raise _ToolFailure(str(failures[-1]) or type(failures[-1]).__name__, result)
        if tool._is_agent_tool and _agent_tool_paused(ctx):
            gateway.parked(ctx.tool_call_id)
        return result

    async def on_invoke_tool(ctx: Any, arguments: str) -> Any:
        given = _parse(arguments)
        if given is None:
            return f"ERROR: the arguments of {tool.name} are not a JSON object. It was not run."
        ruling = await gateway.admit(tool.name, given, ctx.tool_call_id)
        if isinstance(ruling, Deny):
            return ruling.reason
        if isinstance(ruling, Replayed):
            return ruling.result
        if ruling.arguments is not None and dict(ruling.arguments) != given:
            arguments = ctx.tool_arguments = json.dumps(dict(ruling.arguments), ensure_ascii=False, default=str)
            ctx._function_tool_arguments = None            # prepared from the old ones
        try:
            return await gateway.run(ctx.tool_call_id, lambda: body(ctx, arguments))
        except _ToolFailure as failure:
            return failure.output
        except TimeoutError as failure:                    # ToolRule.run_timeout_s
            text = await maybe_invoke_function_tool_failure_error_function(function_tool=tool, context=ctx, error=failure)
            if text is None:
                raise
            return text

    gated = copy.copy(tool)
    gated.on_invoke_tool = on_invoke_tool
    if not tool._is_agent_tool:
        gated.timeout_seconds = None                       # it limits the tool, not the wait for an approval
    if callable(tool.needs_approval):
        gated.needs_approval = _same_approval(tool)
    return gated


def _same_approval(tool: Any) -> Callable[[Any, dict[str, Any], str], Awaitable[bool]]:
    """The SDK asks for an approval whenever validation would change the arguments that the tool's own policy looks at. It
    does so only for its own invoker, which the gate replaces."""
    async def needs_approval(ctx: Any, arguments: dict[str, Any], call_id: str) -> bool:
        prepare = getattr(tool.on_invoke_tool, "prepare_arguments", None)
        prepared = None if prepare is None else prepare(json.dumps(arguments), tool.name)
        if prepared is not None and not prepared.unchanged:
            return True
        return bool(await _maybe_await(tool.needs_approval(ctx, arguments, call_id)))
    return needs_approval


def _agent_tool_paused(ctx: Any) -> bool:
    """agent.as_tool() returns normally when the agent inside it waits for an approval."""
    from agents.agent_tool_state import get_agent_tool_state_scope, peek_agent_tool_run_result

    inner = peek_agent_tool_run_result(ctx.tool_call, scope_id=get_agent_tool_state_scope(ctx))
    return bool(getattr(inner, "interruptions", None))


def _parse(arguments: str | None) -> dict[str, Any] | None:
    """The arguments of a call; None when they are not an object."""
    try:
        given = json.loads(arguments) if arguments and arguments.strip() else {}
    except ValueError:
        return None
    return given if isinstance(given, dict) else None


# ---- what the agent can do -------------------------------------------------------------------------------
def _target(handoff: Any) -> Any:
    """The agent a Handoff leads to, or None when only the call will tell."""
    ref = getattr(handoff, "_agent_ref", None)
    return ref() if ref is not None else None


def _agents(first: Any) -> Iterator[Any]:
    """The agent and everything it can hand off to. None stands for a target that is not known before the call."""
    from agents import Handoff

    seen, todo = set[int](), [first]
    while todo:
        agent = todo.pop(0)
        if agent is None or id(agent) in seen:
            if agent is None:
                yield None
            continue
        seen.add(id(agent))
        yield agent
        todo += [_target(item) if isinstance(item, Handoff) else item for item in agent.handoffs]


def _describe(agent: Any, allow_ungated: tuple[str, ...], memory: Memory) -> BrainInfo:
    from agents import FunctionTool

    tools: dict[str, str] = {}
    pausing: set[str] = set()
    ungated: dict[str, str] = {}                           # what is reported -> the name that allow_ungated= may use
    known = True
    for member in _agents(agent):
        if member is None:
            known = False
            continue
        for tool in member.tools:
            if not isinstance(tool, FunctionTool):
                ungated[tool.name] = tool.name
                continue
            tools.setdefault(tool.name, _first_line(tool.description))
            if tool.needs_approval:
                pausing.add(tool.name)
            if tool._is_agent_tool and tool._agent_instance is not None:
                for inner in filter(None, _agents(tool._agent_instance)):
                    for item in inner.tools:
                        ungated[f"{item.name} (inside {tool.name})"] = item.name
                        if getattr(item, "needs_approval", False):
                            pausing.add(item.name)
                    ungated |= {f"MCP server {server.name} (inside {tool.name})": server.name
                                for server in inner.mcp_servers}
        ungated |= {f"MCP server {server.name}": server.name for server in member.mcp_servers}
    return BrainInfo(name=f"{agent.name} (OpenAI Agents SDK)", tools=ToolControl.INTERCEPT, memory=memory,
                     asks=True, tool_list=tuple(tools.items()) if known else None, needs_approval=frozenset(pausing),
                     ungated=tuple(shown for shown, name in ungated.items() if not {shown, name} & set(allow_ungated)))


def _live(agent: Any, run_config: Any) -> bool:
    """False only when every agent runs on the SDK's ScriptedModel."""
    testing = sys.modules.get("agents.testing")            # a scripted model exists only where this was imported
    if testing is None:
        return True
    override = run_config.get("model") if isinstance(run_config, dict) else getattr(run_config, "model", None)
    models = [override] if override is not None else [None if member is None else member.model for member in _agents(agent)]
    return not all(isinstance(model, testing.ScriptedModel) for model in models)
