"""Adapter for PydanticAI."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Sequence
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
)
from easyv2v.brains.protocol import BrainInfo, ToolControl
from easyv2v.errors import error
from easyv2v.tools import Deny, Replayed

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain, BrainContext, BrainEvent, BrainTask, BrainThread, Deps, Memory


def PydanticAI(agent: Any, *, deps: Deps = None, history: Any = None, allow_ungated: Sequence[str] = (),
               memory: Memory = "thread", window: int = 12) -> Brain:
    # history: a store with load(conversation_id) and save(conversation_id, messages), sync or async.
    # allow_ungated: tools that may run without the gate; they are left out of BrainInfo.ungated and its warning
    from pydantic_ai.agent import AbstractAgent

    if not isinstance(agent, AbstractAgent):
        raise error("E104", message=f"PydanticAI() takes a pydantic_ai Agent, not {type(agent).__name__}")
    if history is not None and not (callable(getattr(history, "load", None)) and callable(getattr(history, "save", None))):
        raise error("E101", message="history= needs load(conversation_id) and save(conversation_id, messages)",
                    fix="pass an object with these two methods; leave it out to remember for the length of the call")
    _check_memory(memory, window)
    return _PydanticBrain(agent, deps, history, tuple(allow_ungated), memory, window)


class _PydanticBrain:
    def __init__(self, agent: Any, deps: Deps, history: Any, allow_ungated: tuple[str, ...], memory: Memory,
                 window: int) -> None:
        self.agent, self.deps, self.history = agent, deps, history
        self.window = window if memory == "window" else None
        self._allow_ungated = allow_ungated
        self._info = _describe(agent, allow_ungated, memory)
        self.needs_live_model = _live(getattr(agent, "model", None))

    @property
    def info(self) -> BrainInfo:
        return self._info

    async def open(self, conversation_id: str) -> BrainThread:
        messages: Sequence[Any] = ()
        if self.window is None and self.history is not None:
            messages = await _maybe_await(self.history.load(conversation_id)) or ()
        return _PydanticThread(self, conversation_id, messages)

    def _windowed(self, turns: int) -> Brain:
        return _PydanticBrain(self.agent, self.deps, self.history, self._allow_ungated, "window", turns)


class _PydanticThread:
    def __init__(self, brain: _PydanticBrain, conversation_id: str, messages: Sequence[Any]) -> None:
        self._brain = brain
        self._id = conversation_id
        self._messages = list(messages)                    # replaced as a whole, and only by a run that succeeded
        self._running: list[Any] = []                      # the RunContext of the run that is going on
        self._unread: dict[str, asyncio.Future[bool]] = {}     # queued messages that no model request has carried yet

    async def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
        brain = self._brain
        try:
            result = await brain.agent.run(
                _request(task, brain.window), message_history=self._messages or None,
                deps=await _per_call(brain.deps, ctx.call), capabilities=_capabilities(ctx, self._running, self._unread))
        finally:
            self._running.clear()
            for waiting in self._unread.values():
                if not waiting.done():
                    waiting.set_result(False)
            self._unread.clear()
        yield _framework_answer(result.output)
        if brain.window is None and ctx.current:           # a cancelled, failed or superseded run never gets here
            self._messages = result.all_messages()
            if brain.history is not None:
                await _settled(_maybe_await(brain.history.save(self._id, list(self._messages))))

    async def steer(self, task: BrainTask) -> bool:
        """New words for the run that is going on. It reads them before its next model request, and is not over before.
        True once that request goes out: what the model answers to an older one was decided without these words, and the
        gateway refuses it, because the run's lease has not moved."""
        if not self._brain.info.steer or not self._running:
            return False
        from pydantic_ai.exceptions import UserError

        try:
            id = self._running[-1].enqueue(task.render())
        except UserError:                                  # it has just ended
            return False
        if id is None:
            return False
        self._unread[id] = asyncio.get_running_loop().create_future()
        return await self._unread[id]

    async def aclose(self) -> None:
        return None


def _capabilities(ctx: BrainContext, running: list[Any], unread: dict[str, asyncio.Future[bool]]) -> list[Any]:
    """The gate around every tool, and an answer for every pause: without a handler, a paused run fails."""
    from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, HandleDeferredToolCalls
    from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ToolFailed
    from pydantic_ai.tools import ToolDenied
    from pydantic_core import to_jsonable_python

    gateway = ctx.tools
    checked: dict[str, dict[str, Any]] = {}                # call id -> arguments after validation, as plain values

    def plain(arguments: Any) -> dict[str, Any]:
        return dict(to_jsonable_python(arguments, fallback=str))

    class Gate(AbstractCapability[Any]):
        def get_ordering(self) -> Any:
            return CapabilityOrdering(position="innermost")          # a retry by another capability is gated again

        async def before_run(self, ctx: Any) -> None:
            running.append(ctx)

        async def before_model_request(self, ctx: Any, request_context: Any) -> Any:
            """The framework has put the queued messages into this request by now."""
            queued = {message.enqueue_id for message in ctx.pending_messages or ()}
            read = [id for id in unread if id not in queued]
            for id in read:
                waiting = unread.pop(id)
                if not waiting.done():
                    waiting.set_result(True)
            if read:
                await asyncio.sleep(0)                     # the bridge moves the lease before the model answers
            return request_context

        async def wrap_tool_validate(self, ctx: Any, *, call: Any, tool_def: Any, args: Any, handler: Any) -> Any:
            valid = await handler(args)
            checked[call.tool_call_id] = plain(valid)      # the question to the caller and the gate see the same values
            return valid

        async def wrap_tool_execute(self, ctx: Any, *, call: Any, tool_def: Any, args: Any, handler: Any) -> Any:
            name, call_id, given = call.tool_name, call.tool_call_id, plain(args)
            ruling = await gateway.admit(name, given, call_id)
            if isinstance(ruling, Deny):
                return ruling.reason
            if isinstance(ruling, Replayed):
                return ruling.result
            final = args
            if ruling.arguments is not None:               # what the gate left alone keeps its validated type
                final = {key: args[key] if key in given and given[key] == value else value
                         for key, value in ruling.arguments.items()}

            async def invoke() -> Any:
                try:
                    return await handler(final)
                except (ApprovalRequired, CallDeferred):
                    gateway.parked(call_id)
                    raise

            try:
                return await gateway.run(call_id, invoke)
            except TimeoutError as late:                   # e.g. ToolRule.run_timeout_s: the model should hear of it
                raise ToolFailed(str(late) or f"{name} took too long.") from late

    async def answer(_: Any, requests: Any) -> Any:
        approvals: dict[str, Any] = {}
        for call in requests.approvals:
            arguments = checked.get(call.tool_call_id)
            refused = await _approval(ctx, call.tool_name, call.args_as_dict() if arguments is None else arguments,
                                      call.tool_call_id)
            approvals[call.tool_call_id] = True if refused is None else ToolDenied(refused)
        nobody = "ERROR: nothing in this call can run {}. It has NOT happened."
        return requests.build_results(approvals=approvals, calls={
            call.tool_call_id: ToolFailed(nobody.format(call.tool_name)) for call in requests.calls})

    return [Gate(), HandleDeferredToolCalls(handler=answer)]


# ---- what the agent can do -------------------------------------------------------------------------------
def _describe(agent: Any, allow_ungated: tuple[str, ...], memory: Memory) -> BrainInfo:
    from pydantic_ai.tools import RunContext
    from pydantic_ai.toolsets import FunctionToolset

    tools: dict[str, str] | None = {}
    pausing: set[str] = set()
    for toolset in agent.toolsets:
        if not isinstance(toolset, FunctionToolset):       # MCP, dynamic and wrapped toolsets list their tools in a run
            tools = None
            continue
        for name, tool in toolset.tools.items():
            if tools is not None:
                tools[name] = _first_line(tool.description)
            if tool.requires_approval or getattr(toolset, "requires_approval", False):
                pausing.add(name)
    capability = getattr(agent, "root_capability", None)
    native = [getattr(tool, "kind", "a provider tool chosen for each run")
              for tool in (capability.get_native_tools() if capability is not None else ())
              if not getattr(tool, "optional", False)]
    return BrainInfo(name=f"{agent.name or 'agent'} (PydanticAI)", tools=ToolControl.INTERCEPT, memory=memory,
                     steer=callable(getattr(RunContext, "enqueue", None)), asks=True,
                     tool_list=None if tools is None else tuple(tools.items()), needs_approval=frozenset(pausing),
                     ungated=tuple(name for name in dict.fromkeys(native) if name not in allow_ungated))


def _live(model: Any) -> bool:
    """False only for the framework's own TestModel and FunctionModel."""
    kinds = [getattr(sys.modules.get(f"pydantic_ai.models.{module}"), name, None)
             for module, name in (("test", "TestModel"), ("function", "FunctionModel"))]
    return not any(isinstance(kind, type) and isinstance(model, kind) for kind in kinds)
