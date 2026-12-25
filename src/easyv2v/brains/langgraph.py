"""Adapter for LangGraph graphs and LangChain agents."""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import inspect
import json
import secrets
import threading
import types
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from easyv2v.brains._shared import (
    _approval,
    _check_memory,
    _first_line,
    _framework_answer,
    _maybe_await,
    _refusal,
    _request,
    _settled,
    _ToolFailure,
)
from easyv2v.brains.protocol import Answer, BrainInfo, Question, ToolControl
from easyv2v.errors import error
from easyv2v.tools import Allow, Deny, Replayed, ToolRefused

if TYPE_CHECKING:
    from easyv2v.brains.protocol import (
        Brain,
        BrainContext,
        BrainEvent,
        BrainTask,
        BrainThread,
        Memory,
        Reply,
        ToolGateway,
    )

_GATE_KEY = "easyv2v_gate"                                 # the state key by which a compiled graph shows its EasyV2VGate
_RUN_KEY = "easyv2v_run"                                   # in the metadata of every checkpoint: the run that wrote it
_THREAD_WAIT_S = 5.0                                       # how long a tool in a worker thread waits for the event loop
_gateway: ContextVar[ToolGateway | None] = ContextVar("easyv2v_langgraph_gateway", default=None)
_handoffs: ContextVar[set[str] | None] = ContextVar("easyv2v_langgraph_handoffs", default=None)
_in_gate: ContextVar[bool] = ContextVar("easyv2v_langgraph_in_gate", default=False)


def LangGraph(graph: Any, *, input: Callable[[str], Any] | None = None, config: Any = None,
              question: Callable[[Any], str] | None = None, resume: Callable[[Reply], Any] | None = None,
              memory: Memory = "thread", window: int = 12) -> Brain:
    # input: the request as the graph's input; default {"messages": [the request]}, or the text itself for a Runnable.
    # config: a RunnableConfig, or a function of the CallHandle that returns one.
    # question and resume: for interrupt() payloads of your own. question may also return a Question
    from langchain_core.runnables import Runnable

    if not isinstance(graph, Runnable):
        raise error("E104", message=f"LangGraph() takes a compiled graph or a LangChain Runnable, not {type(graph).__name__}",
                    fix="compile the graph first: graph.compile(checkpointer=InMemorySaver())")
    if (question is None) != (resume is None):
        raise error("E101", message="question= and resume= belong together: one reads your interrupt payload, the other "
                                    "builds the value the graph continues with", fix="pass both, or neither")
    _check_memory(memory, window)
    if (saver := _checkpointer(graph)) is not None and _sync_only(saver):
        raise error("E104", message=f"{type(saver).__name__} has no async methods, and easyv2v runs a graph with ainvoke()",
                    fix="compile the graph with the async saver of the same package, for example AsyncSqliteSaver or AsyncPostgresSaver")
    channels = _of_graph(graph, "channels")
    if input is None and channels is not None and "messages" not in channels:
        raise error("E104", message="this graph has no `messages` in its state, so it cannot be told the request as it is",
                    fix='say how: LangGraph(graph, input=lambda text: {"question": text})')
    return _LangGraphBrain(graph, input, config, question, resume, memory, window)


def _checkpointer(graph: Any) -> Any:
    saver = _of_graph(graph, "checkpointer")
    return None if isinstance(saver, bool) else saver


def _sync_only(saver: Any) -> bool:
    """Is aget_tuple() nothing but a NotImplementedError? It is inherited (PostgresSaver) or says so itself (SqliteSaver)."""
    code = getattr(getattr(type(saver), "aget_tuple", None), "__code__", None)
    return code is not None and code.co_names[:1] == ("NotImplementedError",)


class _LangGraphBrain:
    def __init__(self, graph: Any, input: Callable[[str], Any] | None, config: Any, question: Callable[[Any], Any] | None,
                 resume: Callable[[Reply], Any] | None, memory: Memory, window: int) -> None:
        from langgraph.pregel import Pregel

        self.graph, self.input, self.config, self.question, self.resume = graph, input, config, question, resume
        self.saver = _checkpointer(graph)
        self.window = None if memory == "thread" and self.saver is not None else window
        info = _describe(graph, "thread" if self.window is None else "window", asks=self.saver is not None)
        warn = memory == "thread" and self.saver is None and isinstance(graph, Pregel)
        self._info = replace(info, notes=(f"W105: {error('W105').message}",)) if warn else info
        self.needs_live_model = _live(graph)

    @property
    def info(self) -> BrainInfo:
        return self._info

    async def open(self, conversation_id: str) -> BrainThread:
        return _LangGraphThread(self, conversation_id)

    def _windowed(self, turns: int) -> Brain:
        return _LangGraphBrain(self.graph, self.input, self.config, self.question, self.resume, "window", turns)

    def payload(self, text: str) -> Any:
        if self.input is not None:
            return self.input(text)
        return {"messages": [{"role": "user", "content": text}]} if hasattr(self.graph, "channels") else text


class _LangGraphThread:
    def __init__(self, brain: _LangGraphBrain, conversation_id: str) -> None:
        self._brain = brain
        self._id = conversation_id
        self._runs = 0
        self._handoffs: set[str] = set()                   # the calls that sent the graph to another node
        self._spoilt = 0                                   # threads that a saver could not forget after a failed first run

    async def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
        brain = self._brain
        tripwire = _tripwire(ctx.tools)
        self._runs += 1
        # A window is resent with every task. A graph with a checkpointer can then still pause, on a thread for this run only
        thread_id = f"{self._id}:{task.id}.{task.revision}.{self._runs}" if brain.window is not None else (
            f"{self._id}:{self._spoilt}" if self._spoilt else self._id)
        run_id = f"{task.id}.{task.revision}.{secrets.token_hex(8)}"
        config = await self._config(ctx, thread_id, run_id, tripwire)
        before = (await brain.graph.aget_state(config)).config if brain.window is None else None
        keep = False
        try:
            yield await self._answer(brain.payload(_request(task, brain.window)), config, ctx, tripwire)
            keep = brain.window is None and ctx.current and tripwire.ended is None
        finally:
            if not keep and brain.saver is not None:
                await _settled(self._roll_back(run_id, thread_id, before))

    async def steer(self, task: BrainTask) -> bool:
        return False

    async def aclose(self) -> None:
        return None

    async def _config(self, ctx: BrainContext, thread_id: str, run_id: str, tripwire: Any) -> Any:
        from langchain_core.runnables.config import merge_configs

        own = self._brain.config
        given: Any = (await _maybe_await(own(ctx.call)) if callable(own) else own) or {}
        return merge_configs({"configurable": {"easyv2v_deps": ctx.call.deps}}, given,
                             {"configurable": {"thread_id": thread_id}, "callbacks": [tripwire], "metadata": {_RUN_KEY: run_id}})

    async def _roll_back(self, run_id: str, thread_id: str, before: Any) -> None:
        """Make the state before the run the newest one again. Otherwise the thread ends in a tool call without a result."""
        if before is not None and before["configurable"].get("checkpoint_id"):
            await self._roll_back_subgraphs(run_id, thread_id)
            await self._brain.graph.aupdate_state(before, None, as_node="__copy__")
            return
        try:
            await self._brain.saver.adelete_thread(thread_id)          # there was nothing before the run
        except NotImplementedError:                        # a saver that cannot forget: the conversation goes on under
            self._spoilt += 1                              # another thread id, as long as this thread object lives

    async def _roll_back_subgraphs(self, run_id: str, thread_id: str) -> None:
        """The same for each subgraph with a memory of its own (checkpointer=True), whose name has no task id. The saver finds
        the checkpoints of this run by its id: reading a long conversation as a whole would take seconds."""
        from langgraph.checkpoint.base import empty_checkpoint

        saver, first = self._brain.saver, dict[str, str]()       # the oldest checkpoint of this run, by subgraph
        async for saved in saver.alist({"configurable": {"thread_id": thread_id}}, filter={_RUN_KEY: run_id}):
            name, id = saved.config["configurable"].get("checkpoint_ns", ""), saved.checkpoint["id"]
            if name and ":" not in name:
                first[name] = min(id, first.get(name, id))
        for name, id in first.items():
            state: Any = empty_checkpoint()
            metadata = {"source": "fork", "step": -1, "parents": {}}
            where = {"configurable": {"thread_id": thread_id, "checkpoint_ns": name}}
            async for saved in saver.alist(where, before={"configurable": {"checkpoint_id": id}}, limit=1):
                state = {**saved.checkpoint, "id": state["id"], "ts": state["ts"]}
                where, metadata = saved.parent_config or where, {**saved.metadata, "source": "fork"}
            await saver.aput(where, state, metadata, {})

    async def _answer(self, value: Any, config: Any, ctx: BrainContext, tripwire: Any) -> Answer:
        from langgraph.types import Command

        while True:
            token, kept = _gateway.set(ctx.tools), _handoffs.set(self._handoffs)
            try:
                result = await self._brain.graph.ainvoke(value, config)
            except Exception:
                if tripwire.ended is None:
                    raise
                result = None
            finally:
                _gateway.reset(token)
                _handoffs.reset(kept)
            if tripwire.ended is not None:                 # refused: this kind of agent stops as a whole
                ended: Answer = tripwire.ended
                return ended
            pauses = result.get("__interrupt__", ()) if isinstance(result, dict) else ()
            if self._brain.saver is None and pauses:
                raise error("E114", message="the graph paused, and without a checkpointer it cannot be resumed")
            if not pauses:
                if self._brain.saver is not None and (waiting := (await self._brain.graph.aget_state(config)).next):
                    raise error("E114", message=f"the graph stopped before {', '.join(waiting)} without a question",
                                fix="use interrupt() with question= and resume= instead of interrupt_before or interrupt_after")
                return _framework_answer(_output(result))
            value = Command(resume={pause.id: await self._decide(pause, ctx) for pause in pauses})

    async def _decide(self, pause: Any, ctx: BrainContext) -> Any:
        """The caller's answer to one interrupt(), in the shape the graph expects. Nothing is guessed: E114."""
        asked = pause.value
        if isinstance(asked, Mapping) and asked.get("type") == "tool_approval" and isinstance(asked.get("name"), str):
            allowed = _choices(getattr(pause, "response_schema", None))
            return await _decision(ctx, asked, allowed, asked.get("tool_call_id") or pause.id)
        if isinstance(asked, Mapping) and _is_review(asked.get("action_requests")):
            configs = [item for item in asked.get("review_configs") or () if isinstance(item, Mapping)]
            allowed_for = {item.get("action_name"): item.get("allowed_decisions") or () for item in configs}
            return {"decisions": [
                await _decision(ctx, action, allowed_for.get(action["name"], ("approve", "reject")), f"{pause.id}:{index}")
                for index, action in enumerate(asked["action_requests"])]}
        if self._brain.question is None or self._brain.resume is None:
            raise error("E114", message=f"the graph paused with a payload easyv2v does not know: {asked!r:.200}")
        try:
            put = self._brain.question(asked)
        except Exception as failure:
            raise error("E114", message=f"question= could not read the payload {asked!r:.200}: {failure!r}") from failure
        if isinstance(put, str) and put.strip():
            put = Question(put)
        if not isinstance(put, Question):
            raise error("E114", message=f"question= gave no question for the payload {asked!r:.200}: {put!r:.80}")
        return self._brain.resume(await ctx.ask(put))


def _is_review(actions: Any) -> bool:
    """The action_requests of LangChain's HumanInTheLoopMiddleware, and nothing that only looks like them."""
    return isinstance(actions, list) and all(
        isinstance(action, Mapping) and isinstance(action.get("name"), str) for action in actions)


def _choices(schema: Any) -> tuple[str, ...]:
    """The decisions that a per-call approval takes, read from the schema that LangGraph checks the answer against."""
    if isinstance(schema, Mapping):
        many = (schema.get("discriminator") or {}).get("mapping")
        one = ((schema.get("properties") or {}).get("type") or {}).get("const")
        if isinstance(many, Mapping):
            return tuple(str(name) for name in many)
        if isinstance(one, str):
            return (one,)
    return ("approve", "reject")


async def _decision(ctx: BrainContext, action: Mapping[str, Any], allowed: Any, call_id: str) -> dict[str, Any]:
    """One decision of LangChain's HumanInTheLoopMiddleware."""
    name = action["name"]
    if "approve" in allowed:
        refused = await _approval(ctx, name, action.get("args", {}), call_id)
        if refused is None:
            return {"type": "approve"}
    elif "respond" in allowed:                             # a tool that is a question: the answer is its result
        closed = ctx.tools.allowed_now(name)
        reply = None if closed else await ctx.ask(Question(action.get("description") or name, kind="open"))
        if reply is not None and reply.kind in ("yes", "no", "text"):
            return {"type": "respond", "message": reply.text or reply.kind}
        refused = closed.reason if closed else _refusal(name, reply) if reply else ""
    else:
        raise error("E114", message=f"{name} waits for a decision a caller cannot make by voice: {', '.join(allowed)}",
                    fix="allow approve and reject in HumanInTheLoopMiddleware(interrupt_on=...)")
    if "reject" in allowed:
        return {"type": "reject", "message": refused}
    if "respond" in allowed:
        return {"type": "respond", "message": refused}
    raise error("E114", message=f"{name} was not approved, and its configuration does not allow a rejection",
                fix='add "reject" to allowed_decisions')


def _output(result: Any) -> Any:
    """The answer in what the graph returned: its structured response, or the text of its last message. None when that
    message is the request itself: the graph has added nothing, and the request is never told as the answer."""
    if isinstance(result, dict):
        if result.get("structured_response") is not None:
            return result["structured_response"]
        if result.get("messages"):
            result = result["messages"][-1]
            kind = result.get("role", result.get("type")) if isinstance(result, Mapping) else getattr(result, "type", None)
            if kind in ("human", "user", "system"):
                return None
            if isinstance(result, Mapping) and "content" in result:
                return str(result["content"])
    return _text(result) if hasattr(result, "content") else result


def _text(message: Any) -> str:
    """The text of a message. `text` leaves out reasoning and other blocks."""
    text = getattr(message, "text", None)
    return text if isinstance(text, str) else str(getattr(message, "content", message))


# ---- the gate as middleware ------------------------------------------------------------------------------
def EasyV2VGate() -> Any:
    # LangChain middleware for create_agent (awrap_tool_call)
    return _gate_class()()


@functools.cache
def _gate_class() -> Any:
    from typing import Annotated, NotRequired, get_type_hints

    import typing_extensions
    from langchain.agents.middleware.types import AgentMiddleware, AgentState, PrivateStateAttr
    from langchain_core.messages import ToolMessage
    from langgraph.errors import GraphBubbleUp

    # TypedDict's functional form: with postponed annotations the names of a local class could not be resolved
    typed_dict: Any = typing_extensions.TypedDict
    marked = typed_dict("EasyV2VGateState", {**get_type_hints(AgentState, include_extras=True),
                                             _GATE_KEY: NotRequired[Annotated[bool, PrivateStateAttr]]})

    class EasyV2VGate(AgentMiddleware[Any, Any, Any]):
        """Every tool call passes the gateway of the easyv2v run. Outside easyv2v it does nothing."""
        state_schema = marked

        def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
            return handler(request)                        # a synchronous graph inside a run: the tripwire judges the call

        async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
            gateway = _gateway.get()
            if gateway is None:
                return await handler(request)
            call = request.tool_call
            name, call_id = call["name"], call["id"] or call["name"]
            ruling = await gateway.admit(name, call["args"], call_id)

            def message(content: Any, status: Any = "success") -> Any:
                return ToolMessage(content=content if isinstance(content, str | list) else str(content), name=name,
                                   tool_call_id=call["id"], status=status)

            if isinstance(ruling, Deny):
                return message(ruling.reason, "error")
            handoffs, same = _handoffs.get(), f"{name}/{json.dumps(call['args'], sort_keys=True, default=str)}"
            if isinstance(ruling, Replayed):
                if handoffs and same in handoffs:          # its text says that the graph moved; a repeat moves nothing
                    return message(f"{name} was already called in this request. It was not run again, and nothing was handed over now.",
                                   "error")
                return message(ruling.result)
            if ruling.arguments is not None:
                request = request.override(tool_call={**call, "args": dict(ruling.arguments)})
            returned: Any = None

            async def invoke() -> Any:
                nonlocal returned
                token = _in_gate.set(True)                 # the tripwire lets this call pass
                try:
                    returned = await handler(request)
                except GraphBubbleUp:                      # interrupt() inside the tool: it starts again on resume
                    gateway.parked(call_id)
                    raise
                finally:
                    _in_gate.reset(token)
                if _failed(returned, call["id"]):
                    raise _ToolFailure(str(_recorded(returned)), returned)
                if handoffs is not None and _is_command(returned) and returned.goto:
                    handoffs.add(same)
                return _recorded(returned)

            try:
                await gateway.run(call_id, invoke)
            except _ToolFailure as failure:
                return failure.output
            except TimeoutError as late:                   # ToolRule.run_timeout_s: the model should hear of it
                return message(str(late) or f"{name} took too long.", "error")
            return returned

    return EasyV2VGate


def _recorded(returned: Any) -> Any:
    """What the task ledger keeps of a tool's outcome, and what a repeated call gets."""
    if isinstance(returned, list):
        return "\n".join(str(_recorded(item)) for item in returned)
    if _is_command(returned):                              # the tool messages it carries
        return "\n".join(map(_text, _messages(returned))) or "done"
    return returned.content if hasattr(returned, "content") else returned


def _is_command(returned: Any) -> bool:
    return hasattr(returned, "goto") and hasattr(returned, "resume")


def _messages(command: Any) -> list[Any]:
    update = command.update
    messages = update.get("messages") if isinstance(update, Mapping) else None
    return list(messages) if isinstance(messages, list | tuple) else [messages] if messages else []


def _failed(returned: Any, call_id: str | None) -> bool:
    """Does the tool's own message say that it failed? A Command may also carry older messages of the conversation."""
    if isinstance(returned, list):
        return any(_failed(item, call_id) for item in returned)
    if _is_command(returned):
        return any(getattr(item, "tool_call_id", None) == call_id and _failed(item, call_id) for item in _messages(returned))
    return getattr(returned, "status", None) == "error"


# ---- the gate as a tripwire ------------------------------------------------------------------------------
def _tripwire(gateway: ToolGateway) -> Any:
    """A callback that sees every LangChain tool start, whoever starts it. It can refuse a call, which ends the run, and
    record what happened. It cannot wait: LangChain swallows what an async callback raises, and the tool still runs."""
    from langchain_core.callbacks import BaseCallbackHandler
    from langgraph.errors import GraphBubbleUp

    loop, home = asyncio.get_running_loop(), threading.get_ident()

    class Tripwire(BaseCallbackHandler):
        raise_error = True
        run_inline = True

        def __init__(self) -> None:
            self.ended: Answer | None = None               # what the run ends with once a call was refused
            self._open: dict[Any, str] = {}                # callback run id -> call id

        def on_tool_start(self, serialized: Any, input_str: str, *, run_id: Any, inputs: Any = None,
                          tool_call_id: str | None = None, **kwargs: Any) -> None:
            self._stop_if_ended()
            if _in_gate.get():                             # the middleware has admitted it, with what the tool does inside
                return
            name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
            call_id = tool_call_id or str(run_id)
            arguments = inputs if isinstance(inputs, dict) else {"input": input_str}
            ruling = self._on_loop(lambda: self._admit(name, arguments, call_id))
            if isinstance(ruling, Allow):
                self._open[run_id] = call_id
                return
            if isinstance(ruling, Replayed):                # the stored result cannot be handed to the graph
                stored = ruling.result
                done = Answer(f"{name} has already been done.") if stored is None or stored == "" else _framework_answer(stored)
                self.ended = self.ended or done
                raise ToolRefused(f"{name} has already run")
            self.ended = self.ended or Answer(ruling.reason, status="failed")
            raise ToolRefused(ruling.reason)

        def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
            self._stop_if_ended()                          # a graph that handles tool errors itself would go on

        def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
            self._stop_if_ended()

        def _stop_if_ended(self) -> None:
            if self.ended is not None:
                raise ToolRefused(self.ended.text)

        def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
            self._finished(run_id, not _failed(output, self._open.get(run_id)), _recorded(output))

        def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
            if isinstance(error, GraphBubbleUp):
                call_id = self._open.pop(run_id, None)
                if call_id is not None:
                    self._on_loop(lambda: gateway.parked(call_id))
            elif isinstance(error, asyncio.CancelledError):
                self._open.pop(run_id, None)               # nobody knows how far it got; the gateway records "unknown"
            else:
                self._finished(run_id, False, str(error) or type(error).__name__)

        def _finished(self, run_id: Any, ok: bool, result: Any) -> None:
            call_id = self._open.pop(run_id, None)
            if call_id is not None:
                self._on_loop(lambda: gateway.finished(call_id, ok=ok, result=result))

        def _admit(self, name: str, arguments: dict[str, Any], call_id: str) -> Allow | Deny | Replayed:
            at_once = getattr(gateway, "_admit_now", None)     # the gateway of a run has it; a test double may not
            ruling: Allow | Deny | Replayed | None = (
                at_once(name, arguments, call_id) if at_once is not None else _one_step(gateway.admit(name, arguments, call_id)))
            if ruling is None:
                return Deny(f"DENIED: {name} has to wait for an approval or for the caller, and this agent's tools cannot "
                            "wait. It has NOT happened.")
            if isinstance(ruling, Allow) and ruling.arguments is not None and dict(ruling.arguments) != arguments:
                gateway.finished(call_id, ok=False, result="not run: its arguments cannot be changed")
                return Deny(f"DENIED: {name} may run only with other arguments, and this agent's tools cannot be given "
                            "any. It has NOT happened.")
            return ruling

        def _on_loop(self, act: Callable[[], Any]) -> Any:
            """The gateway belongs to the event loop. A synchronous node runs its tools in a worker thread."""
            if threading.get_ident() == home:
                return act()
            done: concurrent.futures.Future[Any] = concurrent.futures.Future()

            def do() -> None:
                if done.set_running_or_notify_cancel():
                    try:
                        done.set_result(act())
                    except Exception as failure:
                        done.set_exception(failure)

            loop.call_soon_threadsafe(do)
            try:
                return done.result(_THREAD_WAIT_S)
            except concurrent.futures.TimeoutError:
                if not done.cancel():                      # the check has just begun: its ruling counts
                    return done.result()
                raise ToolRefused("The tool could not be checked in time. It has NOT happened.") from None

    return Tripwire()


def _one_step(asking: Any) -> Any:
    """The result of a coroutine that ends without waiting. None when it would wait."""
    assert inspect.iscoroutine(asking)
    try:
        asking.send(None)
    except StopIteration as done:
        return done.value
    asking.close()
    return None


# ---- what the graph can do -------------------------------------------------------------------------------
def _describe(graph: Any, memory: Any, *, asks: bool) -> BrainInfo:
    from langgraph.prebuilt import ToolNode
    from langgraph.pregel import Pregel

    graphs: list[Any] = [graph, *(inner for _, inner in graph.get_subgraphs(recurse=True))] if isinstance(graph, Pregel) else []
    nodes = [(owner, node.bound) for owner in graphs for node in owner.nodes.values() if isinstance(node.bound, ToolNode)]
    gated = [owner for owner in graphs if _GATE_KEY in owner.channels]
    intercepts = bool(gated) and all(any(owner is one for one in gated) for owner, _ in nodes)
    # The shape create_agent builds, where the tools node holds every tool. Nodes of middleware are "<name>.<hook>"
    whole = bool(graphs) and "model" in graph.nodes and all(
        name in ("__start__", "model", "tools") or "." in name for name in graph.nodes)
    tools = {name: _first_line(tool.description) for _, node in nodes for name, tool in node.tools_by_name.items()}
    waits = [set(rules) for item in _reachable(graph) if isinstance(rules := _attribute(item, "interrupt_on"), dict)]
    name = _attribute(graph, "name") or type(graph).__name__
    return BrainInfo(name=f"{name} ({'LangGraph' if graphs else 'LangChain'})",
                     tools=ToolControl.INTERCEPT if intercepts else ToolControl.ABORT, memory=memory, asks=asks,
                     tool_list=tuple(tools.items()) if whole else None, needs_approval=frozenset().union(*waits),
                     ungated=() if whole else ("code that is not a LangChain tool",), shields_writes=intercepts)


def _live(graph: Any) -> bool:
    """False only when every model that can be found is one of LangChain's fake models."""
    from langchain_core.language_models import BaseLanguageModel

    parts = list(_reachable(graph))
    models = [item for item in parts if issubclass(type(item), BaseLanguageModel)]
    return not models or len(parts) >= _MOST or not all(
        any(kind.__module__.startswith("langchain_core.language_models.fake") for kind in type(model).__mro__)
        for model in models)


_PARTS = ("nodes", "bound", "func", "afunc", "first", "middle", "last", "steps__", "_wrap_tool_call", "_awrap_tool_call")
_MOST = 10_000                                             # objects looked at; a closure may hold the developer's data


def _reachable(root: Any) -> Iterator[Any]:
    """What a graph or a chain is made of: its nodes, their functions, and what these close over. A closure may hold
    anything of the developer's, so an object is judged by its type and none of its attributes is read."""
    from langchain_core.runnables import Runnable
    from langgraph.pregel._read import PregelNode

    seen: dict[int, Any] = {}
    todo = [root]
    while todo and len(seen) < _MOST:
        item = todo.pop()
        kind = type(item)
        if item is None or id(item) in seen or issubclass(kind, str | bytes | int | float | type):
            continue
        seen[id(item)] = item
        yield item
        if issubclass(kind, dict):
            todo += list(item.values())[:_MOST]
        elif issubclass(kind, list | tuple):
            todo += item[:_MOST]
        elif kind is types.MethodType:
            todo += [item.__self__, item.__func__]
        elif kind is types.FunctionType:
            todo += [cell.cell_contents for cell in item.__closure__ or () if _filled(cell)]
        elif issubclass(kind, functools.partial):
            todo += [item.func, *item.args]
        elif issubclass(kind, Runnable | PregelNode):
            todo += [_attribute(item, part) for part in _PARTS]


def _attribute(item: Any, name: str) -> Any:
    """An attribute of an object that may be anything. object's own lookup leaves out __getattr__ and __getattribute__ of
    its class: a configurable model builds the real client there, and a proxy may fail."""
    try:
        return object.__getattribute__(item, name)
    except Exception:
        return None


def _of_graph(graph: Any, name: str) -> Any:
    """An attribute of the graph inside bind(), with_retry() and the like."""
    while (inner := _attribute(graph, "bound")) is not None:
        graph = inner
    return _attribute(graph, name)


def _filled(cell: Any) -> bool:
    try:
        return cell.cell_contents is not cell
    except ValueError:
        return False
