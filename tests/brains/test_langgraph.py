"""The adapter for LangGraph and LangChain, on LangChain's fake chat models."""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, cast

import pytest

from easyv2v.brains.langgraph import EasyV2VGate, LangGraph
from easyv2v.brains.protocol import Question, Reply, ToolControl
from easyv2v.bridge.approvals import Approvals
from easyv2v.bridge.gateway import Gateway
from easyv2v.bridge.ledger import TaskLedger
from easyv2v.errors import EasyV2VError, error
from easyv2v.events import Problem, ToolWaiting
from easyv2v.profiles import BALANCED, BridgePolicy
from easyv2v.steering.stages import StageMachine
from easyv2v.testing.brain import Ask, Call
from easyv2v.tools import Allow, Deny, Replayed, ToolCall, ToolRule, ToolSpec
from easyv2v.types import Floor, TaskStatus
from easyv2v.view import bind_call, current_call, unbind_call
from tests.contract.brain_contract import BrainContract, Desk, context, run
from tests.support.brain import FakeBrainContext, FakeToolGateway
from tests.support.build import assistant, caller, make_brain_task, make_row
from tests.support.double import double
from tests.support.runtime import FakeRuntime

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain

fake = pytest.importorskip("langchain_core.language_models.fake_chat_models")
core = pytest.importorskip("langchain_core.messages")
runnables = pytest.importorskip("langchain_core.runnables")
lc_tools = pytest.importorskip("langchain_core.tools")
langchain = pytest.importorskip("langchain.agents")
middleware = pytest.importorskip("langchain.agents.middleware")
lg = pytest.importorskip("langgraph.graph")
prebuilt = pytest.importorskip("langgraph.prebuilt")
lg_types = pytest.importorskip("langgraph.types")
memory = pytest.importorskip("langgraph.checkpoint.memory")

pytestmark = pytest.mark.usefixtures("stand_ins")


class FakeChat(fake.GenericFakeChatModel):  # type: ignore[misc,name-defined]
    """The fake chat model with bind_tools(), which it lacks. Keeps what it was sent."""
    requests: list[Any] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        self.requests.append(messages)
        return super()._generate(messages, *args, **kwargs)

    def seen(self) -> list[str]:
        return [str(message.text) for message in self.requests[-1]]


def scripted(*script: Any) -> FakeChat:
    said = [core.AIMessage(content="", tool_calls=[{"name": step.tool, "args": dict(step.arguments), "id": f"call{index}"}])
            if isinstance(step, Call) else core.AIMessage(content=step) for index, step in enumerate(script)
            if not isinstance(step, Ask)]
    return FakeChat(messages=iter(said), requests=[])


def lc_tool(spec: ToolSpec) -> Any:
    return lc_tools.StructuredTool(name=spec.name, description=spec.description, args_schema=dict(spec.parameters),
                                   coroutine=spec.run)


def approvals(names: Sequence[str], mode: str = "batched") -> Any:
    return middleware.HumanInTheLoopMiddleware({name: True for name in names}, interrupt_mode=mode)


def make_agent(model: FakeChat, tools: Sequence[Any], *extra: Any, gate: bool = True, saver: Any = None) -> Any:
    return langchain.create_agent(model, tools=list(tools), name="support",
                                  middleware=[*extra, *([EasyV2VGate()] if gate else [])],
                                  checkpointer=saver or memory.InMemorySaver())


def make_graph(model: FakeChat, tools: Sequence[Any], *, saver: Any = None, needs_approval: Sequence[str] = ()) -> Any:
    """A graph of the developer's own, without the middleware."""
    async def think(state: Any) -> Any:
        return {"messages": [await model.ainvoke(state["messages"])]}
    asks = {"awrap_tool_call": approvals(needs_approval, "per_call").awrap_tool_call} if needs_approval else {}
    graph = lg.StateGraph(lg.MessagesState)
    graph.add_node("think", think)
    graph.add_node("act", prebuilt.ToolNode(list(tools), **asks))
    graph.add_edge(lg.START, "think")
    graph.add_conditional_edges("think", prebuilt.tools_condition, {"tools": "act", lg.END: lg.END})
    graph.add_edge("act", "think")
    return graph.compile(checkpointer=saver)


class TestCreateAgentWithGate(BrainContract):
    def make_brain(self, tools: Sequence[ToolSpec], *, needs_approval: Sequence[str] = (),
                   script: Sequence[Any] = ()) -> Brain:
        self.model = scripted(*script)
        extra = [approvals(needs_approval)] if needs_approval else []
        return LangGraph(make_agent(self.model, [lc_tool(spec) for spec in tools], *extra))

    def seen_by_model(self) -> Sequence[str] | None:
        return self.model.seen()


class TestGraphWithTripwire(BrainContract):
    def make_brain(self, tools: Sequence[ToolSpec], *, needs_approval: Sequence[str] = (),
                   script: Sequence[Any] = ()) -> Brain:
        self.model = scripted(*script)
        return LangGraph(make_graph(self.model, [lc_tool(spec) for spec in tools], saver=memory.InMemorySaver(),
                                    needs_approval=needs_approval))

    def seen_by_model(self) -> Sequence[str] | None:
        return self.model.seen()


class TestGraphWithoutCheckpointer(BrainContract):
    def make_brain(self, tools: Sequence[ToolSpec], *, needs_approval: Sequence[str] = (),
                   script: Sequence[Any] = ()) -> Brain:
        if any(isinstance(step, Ask) for step in script):
            pytest.skip("a graph without a checkpointer cannot pause for the caller")
        return LangGraph(make_graph(scripted(*script), [lc_tool(spec) for spec in tools]))


async def answer_of(graph: Any, ctx: FakeBrainContext | None = None, **options: Any) -> Any:
    return await run(await LangGraph(graph, **options).open("c1"), make_brain_task(), ctx or FakeBrainContext())


def code_of(raised: pytest.ExceptionInfo[EasyV2VError]) -> str:
    return raised.value.code.removeprefix("EASYV2V_")


class Waiting(FakeBrainContext):
    """Its caller never answers."""
    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.waiting = asyncio.Event()

    async def ask(self, question: Question, *, tool: str | None = None, arguments: Mapping[str, Any] | None = None,
                  call_id: str | None = None) -> Reply:
        self.asked.append((question, tool, None if arguments is None else dict(arguments), call_id))
        self.waiting.set()
        return await asyncio.Future()


def over_the_real_gateway(*, caller_quiet_s: float = 5.0, rules: Mapping[str, ToolRule] | None = None) -> tuple[FakeBrainContext, TaskLedger, Gateway]:
    """A context whose tools are the real Gateway's, for the one running task t1 of a real ledger."""
    runtime = FakeRuntime()
    runtime.set_floor(Floor.QUIET, caller_quiet_s=caller_quiet_s)
    try:
        ledger = TaskLedger("c1")
        task = ledger.open("book Friday", origin="handoff", provider_id=None, stage_rev=0)
        ledger.set_status(task.id, TaskStatus.RUNNING)
        stages = double(StageMachine, allows=lambda *_: None, current=None, revision=0)
        gateway = Gateway(ledger, stages, rules or {}, {}, make_row(), BALANCED, BridgePolicy(), double(Approvals), None, runtime)
        tools = gateway.for_task(task.id, task.revision)
    except NotImplementedError:
        pytest.skip("the bridge is not written yet")
    return FakeBrainContext(tools=cast("FakeToolGateway", tools), runtime=runtime), ledger, gateway


def recorded(ledger: TaskLedger) -> list[tuple[str, str]]:
    return [(action.tool, action.status) for action in ledger.get("t1").actions]


def one_node(node: Callable[[Any], Any], *, saver: Any = None) -> Any:
    graph = lg.StateGraph(lg.MessagesState)
    graph.add_node("only", node)
    graph.add_edge(lg.START, "only")
    return graph.compile(checkpointer=saver)


# ---- the gate --------------------------------------------------------------------------------------------
async def test_rewritten_arguments_and_a_replayed_result_reach_the_agent() -> None:
    desk, model = Desk(), scripted(Call("book", day="Friday"), Call("book", day="Friday"), "Done.")
    ctx = context(desk, rulings={"book": [Allow({"day": "Monday"}), Replayed("booked before")]})
    await answer_of(make_agent(model, [lc_tool(desk.tools[0])]), ctx)
    assert (desk.booked, ctx.tools.outcomes["call0"]) == (["Monday"], (True, "booked Monday"))
    assert {"booked Monday", "booked before"} <= set(model.seen())


async def test_a_tool_that_fails_is_recorded_as_failed() -> None:
    async def book() -> str:
        """Book."""
        raise ValueError("the desk is closed")

    async def polite() -> str:
        """Book."""
        raise lc_tools.ToolException("the desk is closed")
    ctx = FakeBrainContext()
    with pytest.raises(ValueError, match="the desk is closed"):          # LangChain's default: the run fails
        await answer_of(make_agent(scripted(Call("book"), "Done."), [book]), ctx)
    assert [ok for ok, _ in ctx.tools.outcomes.values()] == [False]
    model, ctx = scripted(Call("polite"), "Sorry."), FakeBrainContext()
    tool = lc_tools.StructuredTool.from_function(coroutine=polite, handle_tool_error=True)
    assert (await answer_of(make_agent(model, [tool]), ctx)).text == "Sorry."
    assert [ok for ok, _ in ctx.tools.outcomes.values()] == [False]
    assert "the desk is closed" in model.seen()


@pytest.mark.parametrize("gate", [True, False])
async def test_a_failure_inside_a_command_is_recorded_as_failed(gate: bool) -> None:
    inject: Any = lc_tools.InjectedToolCallId
    old = core.ToolMessage("an older failure", tool_call_id="before", status="error")

    async def pay(ok: bool, tool_call_id: Any) -> Any:
        """Pay."""
        own = core.ToolMessage("paid" if ok else "payment refused", tool_call_id=tool_call_id, status="success" if ok else "error")
        return lg_types.Command(update={"messages": [old, own]})
    pay.__annotations__["tool_call_id"] = Annotated[str, inject]
    tool, model = lc_tools.tool(pay), scripted(Call("pay", ok=False), Call("pay", ok=True), "Done.")
    ctx, ledger, _ = over_the_real_gateway()
    graph = make_agent(model, [tool]) if gate else make_graph(model, [tool], saver=memory.InMemorySaver())
    assert (await answer_of(graph, ctx)).text == "Done."
    assert recorded(ledger) == [("pay", "failed"), ("pay", "ok")]
    assert "payment refused" in str(ledger.get("t1").actions[0].result)


@pytest.mark.parametrize("repeatable", [True, False])
async def test_a_repeated_handoff_hands_over_or_says_that_it_did_not(repeatable: bool) -> None:
    def handoff(target: str) -> Any:
        async def go(tool_call_id: Any) -> Any:
            """Hand over."""
            done = core.ToolMessage(f"transferred to {target}", tool_call_id=tool_call_id)
            return lg_types.Command(goto=target, graph=lg_types.Command.PARENT, update={"messages": [done]})
        go.__annotations__["tool_call_id"] = Annotated[str, lc_tools.InjectedToolCallId]
        return lc_tools.tool(f"to_{target}")(go)
    desk, billing = scripted(Call("to_billing"), Call("to_billing"), "No transfer."), scripted(Call("to_desk"), "Refunded.")
    graph = lg.StateGraph(lg.MessagesState)
    for name, model, target in (("desk", desk, "billing"), ("billing", billing, "desk")):
        graph.add_node(name, langchain.create_agent(model, tools=[handoff(target)], middleware=[EasyV2VGate()], name=name),
                       destinations=(target,))
    graph.add_edge(lg.START, "desk")
    ctx, *_ = over_the_real_gateway(rules={"to_billing": ToolRule(repeatable=repeatable)})
    answer = await answer_of(graph.compile(checkpointer=memory.InMemorySaver()), ctx)
    assert answer.text == ("Refunded." if repeatable else "No transfer.")
    assert repeatable or "nothing was handed over" in desk.seen()[-1]


async def test_a_run_timeout_is_told_to_the_model() -> None:
    class Late(FakeToolGateway):
        async def run(self, call_id: str, invoke: Callable[[], Awaitable[Any]]) -> Any:
            raise TimeoutError("book did not finish in time")
    model = scripted(Call("book", day="Friday"), "Sorry.")
    await answer_of(make_agent(model, [lc_tool(Desk().tools[0])]), FakeBrainContext(tools=Late()))
    assert "book did not finish in time" in model.seen()


async def test_the_gate_does_nothing_outside_easyv2v() -> None:
    desk = Desk()
    agent = make_agent(scripted(Call("book", day="Friday"), "Done."), [lc_tool(desk.tools[0])])
    result = await agent.ainvoke({"messages": [("user", "book")]}, {"configurable": {"thread_id": "x"}})
    assert (result["messages"][-1].text, desk.booked) == ("Done.", ["Friday"])


async def test_langgraph_tripwire_blocks_sync_tool() -> None:
    ran: list[str] = []

    def book(day: str) -> str:
        """Book a day."""
        ran.append(day)
        return f"booked {day}"

    def direct(state: Any) -> Any:                         # a synchronous node runs in a worker thread
        return {"messages": [core.AIMessage(content=tool.invoke({"day": "Friday"}))]}
    tool = lc_tools.tool(book)
    graph = lg.StateGraph(lg.MessagesState)
    graph.add_node("direct", direct)
    graph.add_edge(lg.START, "direct")
    in_a_node = graph.compile(checkpointer=memory.InMemorySaver())

    def tool_node() -> Any:
        return make_graph(scripted(Call("book", day="Friday"), "Done."), [tool], saver=memory.InMemorySaver())
    makes: list[Callable[[], Any]] = [lambda: in_a_node, tool_node]
    for make in makes:
        ran.clear()
        ctx = FakeBrainContext(tools=FakeToolGateway(not_now={"book": "book is not available in stage 'verify'."}))
        answer = await answer_of(make(), ctx)
        assert (ran, answer.status, answer.text) == ([], "failed", "book is not available in stage 'verify'.")
        ctx = FakeBrainContext()
        assert (await answer_of(make(), ctx)).status == "done"
        assert ran == ["Friday"]
        assert [(ok, result) for ok, result in ctx.tools.outcomes.values()] == [(True, "booked Friday")]


async def test_the_tripwire_refuses_what_it_cannot_do() -> None:
    class Slow(FakeToolGateway):
        async def admit(self, *args: Any) -> Any:
            await asyncio.sleep(0)                         # confirm=True: the gate has to ask the caller first
            return await super().admit(*args)
    for gateway, told in ((Slow(), "has to wait"), (FakeToolGateway(rulings={"book": Allow({"day": "Monday"})}), "other arg")):
        desk = Desk()
        graph = make_graph(scripted(Call("book", day="Friday"), "Done."), [lc_tool(desk.tools[0])], saver=memory.InMemorySaver())
        answer = await answer_of(graph, FakeBrainContext(tools=gateway))
        assert (answer.status, desk.started) == ("failed", [])
        assert told in answer.text


async def test_a_replayed_call_ends_a_tripwire_run_with_what_was_recorded() -> None:
    for stored, told in (("booked Friday", "booked Friday"), (None, "book has already been done.")):
        desk = Desk()
        graph = make_graph(scripted(Call("book", day="Friday"), "Done."), [lc_tool(desk.tools[0])], saver=memory.InMemorySaver())
        answer = await answer_of(graph, context(desk, rulings={"book": Replayed(stored)}))
        assert (answer.text, answer.status, desk.started) == (told, "done", [])


async def test_a_refusal_ends_a_graph_that_handles_tool_errors() -> None:
    desk, model = Desk(), scripted(Call("book", day="Friday"), Call("look_up", day="Friday"), "Booked!")
    node = prebuilt.ToolNode([lc_tool(spec) for spec in desk.tools], handle_tool_errors=True)

    async def think(state: Any) -> Any:
        return {"messages": [await model.ainvoke(state["messages"])]}
    graph = lg.StateGraph(lg.MessagesState)
    graph.add_node("think", think)
    graph.add_node("act", node)
    graph.add_edge(lg.START, "think")
    graph.add_conditional_edges("think", prebuilt.tools_condition, {"tools": "act", lg.END: lg.END})
    graph.add_edge("act", "think")
    answer = await answer_of(graph.compile(checkpointer=memory.InMemorySaver()), context(desk, not_now={"book": "closed"}))
    assert (answer.status, answer.text, desk.started, desk.looked_up, len(model.requests)) == ("failed", "closed", [], 0, 1)


async def test_a_tripwire_graph_leaves_a_cancelled_write_unknown() -> None:
    desk = Desk()
    desk.hold = asyncio.Event()
    graph = make_graph(scripted(Call("book", day="Friday"), "Done."), [lc_tool(desk.tools[0])], saver=memory.InMemorySaver())
    brain, ctx = LangGraph(graph), context(desk)
    assert (brain.info.tools, brain.info.shields_writes) == (ToolControl.ABORT, False)
    running = asyncio.ensure_future(run(await brain.open("c1"), make_brain_task(), ctx))
    await desk.entered.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert list(ctx.tools.admitted) == ["call0"]
    assert (ctx.tools.outcomes, desk.booked) == ({}, [])   # admitted and never finished: the ledger calls it unknown


async def test_write_survives_cancel_on_the_real_gateway() -> None:
    desk = Desk()
    desk.hold = asyncio.Event()
    ctx, ledger, _ = over_the_real_gateway()
    agent = make_agent(scripted(Call("book", day="Friday"), "Booked."), [lc_tool(desk.tools[0])])
    running = asyncio.ensure_future(answer_of(agent, ctx))
    await desk.entered.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert (recorded(ledger), desk.booked) == ([("book", "running")], [])
    desk.hold.set()
    await ctx._runtime.settle()
    assert (recorded(ledger), desk.started, desk.booked) == ([("book", "ok")], ["Friday"], ["Friday"])


async def test_a_tripwire_graph_on_the_real_gateway_records_unknown_at_once() -> None:
    desk = Desk()
    desk.hold = asyncio.Event()
    ctx, ledger, _ = over_the_real_gateway(rules={"book": ToolRule(gate=lambda call, view: Allow())})
    graph = make_graph(scripted(Call("book", day="Friday"), "Booked."), [lc_tool(desk.tools[0])], saver=memory.InMemorySaver())
    running = asyncio.ensure_future(answer_of(graph, ctx))
    await asyncio.wait({running, entered := asyncio.ensure_future(desk.entered.wait())}, return_when="FIRST_COMPLETED")
    assert entered.done()
    assert recorded(ledger) == [("book", "running")]
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert (recorded(ledger), desk.booked) == ([("book", "unknown")], [])

    desk, (ctx, ledger, _) = Desk(), over_the_real_gateway()   # to its end: recorded through finished()
    graph = make_graph(scripted(Call("book", day="Friday"), "Booked."), [lc_tool(desk.tools[0])], saver=memory.InMemorySaver())
    assert (await answer_of(graph, ctx)).text == "Booked."
    assert (recorded(ledger), ledger.get("t1").actions[0].result) == ([("book", "ok")], "booked Friday")


async def test_a_tripwire_graph_cannot_wait_for_the_caller_to_finish() -> None:
    desk, (ctx, ledger, _) = Desk(), over_the_real_gateway(caller_quiet_s=0.1)       # the commit guard of 5.7 would wait
    graph = make_graph(scripted(Call("book", day="Friday"), "Booked."), [lc_tool(desk.tools[0])], saver=memory.InMemorySaver())
    answer = await answer_of(graph, ctx)
    assert (answer.status, desk.started, recorded(ledger)) == ("failed", [], [("book", "denied")])
    assert "cannot wait" in answer.text

    desk, (ctx, ledger, gateway) = Desk(), over_the_real_gateway(caller_quiet_s=0.1)   # with the middleware it waits
    agent = make_agent(scripted(Call("book", day="Friday"), "Booked."), [lc_tool(desk.tools[0])])
    running = asyncio.ensure_future(answer_of(agent, ctx))
    while not ctx._runtime.emitted(ToolWaiting):
        await asyncio.sleep(0)
    assert (running.done(), desk.started) == (False, [])
    gateway.on_floor(ctx._runtime.set_floor(Floor.QUIET, caller_quiet_s=0.8), ctx._runtime.now)
    assert ((await running).text, desk.booked, recorded(ledger)) == ("Booked.", ["Friday"], [("book", "ok")])


@pytest.mark.parametrize("tool_node", [False, True])
async def test_a_synchronous_gate_decides_for_a_tripwire_tool(tool_node: bool) -> None:
    ran: list[str] = []

    def book_now(day: str) -> str:
        """Book a day."""
        ran.append(day)
        return f"booked {day}"

    async def book_soon(day: str) -> str:
        return book_now(day)
    book = lc_tools.StructuredTool.from_function(book_now, book_soon, name="book")

    def direct(state: Any) -> Any:                         # in a worker thread, so outside any task
        return {"messages": [core.AIMessage(content=book.invoke({"day": "Friday"}))]}

    def make() -> Any:                                     # a ToolNode starts the tool inside a task of the loop
        saver = memory.InMemorySaver()
        return make_graph(scripted(Call("book", day="Friday"), "booked Friday"), [book], saver=saver) if tool_node else (
            one_node(direct, saver=saver))

    async def slow(call: ToolCall, view: Any) -> Allow:
        await asyncio.sleep(0)
        return Allow()
    gates: list[tuple[Any, str, str, list[str], str]] = [
        (lambda call, view: Allow(), "done", "booked Friday", ["Friday"], "ok"),
        (lambda call, view: Deny("Mondays only."), "failed", "Mondays only.", [], "denied"),
        (slow, "failed", "cannot wait", [], "denied")]
    for gate, status, told, days, outcome in gates:
        ran.clear()
        ctx, ledger, _ = over_the_real_gateway(rules={"book": ToolRule(gate=gate)})
        answer = await answer_of(make(), ctx)
        assert (answer.status, ran, recorded(ledger)) == (status, days, [("book", outcome)])
        assert told in answer.text
        assert not ctx._runtime.emitted(Problem)


# ---- pauses ----------------------------------------------------------------------------------------------
async def test_langgraph_resume_runs_gated_write_once() -> None:
    entered, desk = list[str](), Desk()
    book = lc_tool(desk.tools[0])

    async def direct(state: Any) -> Any:
        entered.append("node")
        picked = lg_types.interrupt({"pick": "a day"})
        call = {"type": "tool_call", "id": "w1", "name": "book", "args": {"day": picked}}
        return {"messages": [await book.ainvoke(call)]}
    graph = lg.StateGraph(lg.MessagesState)
    graph.add_node("direct", direct)
    graph.add_edge(lg.START, "direct")
    ctx = context(desk, replies=["Friday"])
    answer = await answer_of(graph.compile(checkpointer=memory.InMemorySaver()), ctx,
                             question=lambda payload: f"Which day? {payload['pick']}", resume=lambda reply: reply.text)
    assert (entered, desk.booked, answer.text) == (["node", "node"], ["Friday"], "booked Friday")

    entered.clear()
    wrote: list[str] = []

    async def ask_first(day: str) -> str:
        """Ask, then write."""
        entered.append("tool")
        if not lg_types.interrupt({"sure": day}):
            return "not booked"
        wrote.append(day)
        return "booked"
    for agent in (make_agent(scripted(Call("ask_first", day="Friday"), "Done."), [ask_first]),
                  make_graph(scripted(Call("ask_first", day="Friday"), "Done."), [ask_first], saver=memory.InMemorySaver())):
        entered.clear()
        wrote.clear()
        ctx = FakeBrainContext(replies=["yes"])
        await answer_of(agent, ctx, question=lambda payload: "Sure?", resume=lambda reply: reply.approved)
        assert (entered, wrote) == (["tool", "tool"], ["Friday"])
        assert (ctx.tools.parked_calls, ctx.tools.outcomes) == (["call0"], {"call0": (True, "booked")})


async def test_langgraph_hitl_payload_and_custom_question_resume() -> None:
    for mode in ("batched", "per_call"):
        for reply, booked, told in (("yes", ["Friday"], "booked Friday"), ("not that one", [], "not that one")):
            desk, model = Desk(), scripted(Call("book", day="Friday"), "Done.")
            agent = make_agent(model, [lc_tool(desk.tools[0])], approvals(["book"], mode))
            assert LangGraph(agent).info.needs_approval == {"book"}
            ctx = context(desk, replies=[reply])
            assert (await answer_of(agent, ctx)).text == "Done."
            (question, tool, arguments, _), = ctx.asked
            assert (question.kind, tool, arguments, desk.booked) == ("yes_no", "book", {"day": "Friday"}, booked)
            assert any(told in text for text in model.seen())

    async def pick(state: Any) -> Any:
        return {"messages": [core.AIMessage(content=f"You said {lg_types.interrupt({'ask': 'Which size?'})}.")]}
    graph = lg.StateGraph(lg.MessagesState)
    graph.add_node("pick", pick)
    graph.add_edge(lg.START, "pick")
    questions: list[Callable[[Any], Any]] = [
        lambda payload: payload["ask"], lambda payload: Question(payload["ask"], kind="open")]
    for put in questions:
        ctx = FakeBrainContext(replies=["large"])
        answer = await answer_of(graph.compile(checkpointer=memory.InMemorySaver()), ctx, question=put,
                                 resume=lambda reply: reply.text)
        assert (ctx.asked[0][0].text, answer.text) == ("Which size?", "You said large.")


@pytest.mark.parametrize("middleware_gate", [True, False])
async def test_a_cancel_during_the_question_leaves_no_parked_interrupt(middleware_gate: bool) -> None:
    desk, saver = Desk(), memory.InMemorySaver()
    model = scripted("Noted.", Call("book", day="Friday"), "Second.")
    tools = [lc_tool(desk.tools[0])]
    graph = (make_agent(model, tools, approvals(["book"]), saver=saver) if middleware_gate
             else make_graph(model, tools, saver=saver, needs_approval=["book"]))
    thread, config = await LangGraph(graph).open("c1"), {"configurable": {"thread_id": "c1"}}
    await run(thread, make_brain_task("request-one"), FakeBrainContext())
    before = await graph.aget_state(config)
    ctx = Waiting()
    running = asyncio.ensure_future(run(thread, make_brain_task("request-two", first=False), ctx))
    await ctx.waiting.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    after = await graph.aget_state(config)
    assert (after.values["messages"], after.next, after.interrupts) == (before.values["messages"], (), ())
    assert (await run(thread, make_brain_task("request-three", first=False), FakeBrainContext())).text == "Second."
    assert [any(name in text for text in model.seen()) for name in ("request-one", "request-two")] == [True, False]
    assert desk.started == []


async def test_two_approvals_of_one_turn_are_asked_one_after_the_other() -> None:
    desk = Desk()
    both = core.AIMessage(content="", tool_calls=[{"name": "book", "args": {"day": day}, "id": day} for day in ("Friday", "Monday")])
    model = FakeChat(messages=iter([both, core.AIMessage(content="Done.")]), requests=[])
    ctx = context(desk, replies=["no", "yes"])
    await answer_of(make_agent(model, [lc_tool(desk.tools[0])], approvals(["book"])), ctx)
    assert ([asked[2] for asked in ctx.asked], desk.booked) == ([{"day": "Friday"}, {"day": "Monday"}], ["Monday"])


async def test_a_tool_that_is_a_question_gets_the_answer_as_its_result() -> None:
    async def ask_caller(text: str) -> str:
        """Ask."""
        raise AssertionError("never runs")
    for mode in ("batched", "per_call"):
        model = scripted(Call("ask_caller", text="Which size?"), "Large it is.")
        waits = middleware.HumanInTheLoopMiddleware({"ask_caller": {
            "allowed_decisions": ["respond"], "description": lambda call, state, runtime: call["args"]["text"]}},
            interrupt_mode=mode)
        ctx = FakeBrainContext(replies=["large please"])
        await answer_of(make_agent(model, [ask_caller], waits), ctx)
        assert [(asked[0].text, asked[0].kind) for asked in ctx.asked] == [("Which size?", "open")]
        assert "large please" in model.seen()


async def test_an_approval_that_cannot_be_rejected_fails_e114() -> None:
    for mode in ("batched", "per_call"):
        desk = Desk()
        waits = middleware.HumanInTheLoopMiddleware({"book": {"allowed_decisions": ["approve", "edit"]}}, interrupt_mode=mode)
        agent = make_agent(scripted(Call("book", day="Friday"), "Done."), [lc_tool(desk.tools[0])], waits)
        with pytest.raises(EasyV2VError) as raised:        # a caller who says no cannot be given an edit to make
            await answer_of(agent, context(desk, replies=["no"]))
        assert (code_of(raised), desk.started) == ("E114", [])


async def test_langgraph_unmapped_interrupt_fails_e114() -> None:
    async def pick(state: Any) -> Any:
        lg_types.interrupt({"ask": "Which size?"})
    graph = lg.StateGraph(lg.MessagesState)
    graph.add_node("pick", pick)
    graph.add_edge(lg.START, "pick")
    saver = memory.InMemorySaver()
    broken: dict[str, Any] = {"question": lambda payload: payload["nothing"], "resume": lambda reply: reply.text}
    silent: dict[str, Any] = {"question": lambda payload: None, "resume": lambda reply: reply.text}
    for compiled, options in ((graph.compile(checkpointer=saver), {}), (graph.compile(checkpointer=saver), broken),
                              (graph.compile(checkpointer=saver), silent),
                              (graph.compile(checkpointer=saver, interrupt_before=["pick"]), {})):
        ctx = FakeBrainContext()
        with pytest.raises(EasyV2VError) as raised:
            await answer_of(compiled, ctx, **options)
        assert (code_of(raised), ctx.asked) == ("E114", [])

    async def looks_known(state: Any) -> Any:
        lg_types.interrupt({"action_requests": ["book"], "review_configs": None})
    ctx = FakeBrainContext(replies=["yes"])
    with pytest.raises(EasyV2VError) as raised:            # not the payload of LangChain's middleware after all
        await answer_of(one_node(looks_known, saver=saver), ctx)
    assert (code_of(raised), ctx.asked) == ("E114", [])
    with pytest.raises(EasyV2VError) as raised:
        LangGraph(graph.compile(checkpointer=saver), question=lambda payload: "What?")
    assert code_of(raised) == "E101"


async def test_a_run_that_fails_with_e114_is_rolled_back() -> None:
    saver, calls = memory.InMemorySaver(), list[int]()

    async def pick(state: Any) -> Any:
        calls.append(len(calls))
        if len(calls) == 1:
            lg_types.interrupt({"ask": "Which size?"})
        return {"messages": [core.AIMessage(content="Fine.")]}
    graph = one_node(pick, saver=saver)
    thread, config = await LangGraph(graph).open("c1"), {"configurable": {"thread_id": "c1"}}
    with pytest.raises(EasyV2VError):
        await run(thread, make_brain_task("request-one"), FakeBrainContext())
    assert not saver.storage["c1"]
    assert (await run(thread, make_brain_task("request-two"), FakeBrainContext())).text == "Fine."
    assert len((await graph.aget_state(config)).values["messages"]) == 2


# ---- memory ----------------------------------------------------------------------------------------------
async def test_langgraph_thread_id_is_conversation_id() -> None:
    saver, model = memory.InMemorySaver(), scripted("Noted.", "Maria.")
    brain = LangGraph(make_agent(model, [], saver=saver), config={"configurable": {"thread_id": "shared", "tenant": "t9"}})
    for conversation, request in (("c1", "I am Maria"), ("c2", "who am I")):
        await run(await brain.open(conversation), make_brain_task(request), FakeBrainContext())
    assert set(saver.storage) == {"c1", "c2"}
    assert not any("Maria" in text for text in model.seen())


async def test_langgraph_cancel_forks_from_pre_run_checkpoint() -> None:
    desk, saver = Desk(), memory.InMemorySaver()
    model = scripted("Noted.", Call("book", day="Friday"), Call("book", day="Friday"), "Thursday.", "Bye.")
    graph = make_agent(model, [lc_tool(desk.tools[0])], saver=saver)
    thread, ctx = await LangGraph(graph).open("c1"), context(desk)
    config = {"configurable": {"thread_id": "c1"}}
    await run(thread, make_brain_task("request-one"), ctx)
    before = await graph.aget_state(config)
    for name in ("request-two", "request-three"):          # two in a row
        desk.hold, desk.entered = asyncio.Event(), asyncio.Event()
        running = asyncio.ensure_future(run(thread, make_brain_task(name, first=False), ctx))
        await desk.entered.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        desk.hold.set()
        await ctx.tools.drain()
        after = await graph.aget_state(config)
        assert (after.values["messages"], after.next) == (before.values["messages"], ())
    assert (await run(thread, make_brain_task("request-four", first=False), ctx)).text == "Thursday."
    assert [any(name in text for text in model.seen()) for name in (
        "request-one", "request-two", "request-three", "request-four")] == [True, False, False, True]
    ctx.is_current = False                                 # superseded while it ran: its answer is never spoken
    kept = (await graph.aget_state(config)).values["messages"]
    await run(thread, make_brain_task("request-five", first=False), ctx)
    assert (await graph.aget_state(config)).values["messages"] == kept


class Picky(FakeChat):
    """Refuses a tool call without a result, as every provider does."""
    async def _agenerate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        asked = {call["id"] for message in messages for call in getattr(message, "tool_calls", None) or ()}
        assert asked <= {getattr(message, "tool_call_id", None) for message in messages}, "400: a tool call without a result"
        return self._generate(messages, *args, **kwargs)


@pytest.mark.parametrize("runs_before", [0, 1])
async def test_a_cancel_rolls_back_a_subgraph_with_its_own_memory(runs_before: int) -> None:
    desk, saver = Desk(), memory.InMemorySaver()
    calls = [core.AIMessage("", tool_calls=[{"name": "book", "args": {"day": "Friday"}, "id": f"call{index}"}]) for index in range(2)]
    model = Picky(messages=iter([core.AIMessage(f"Noted {index}.") for index in range(runs_before)]
                                + [*calls, core.AIMessage("Thursday."), core.AIMessage("Bye.")]), requests=[])
    inner = langchain.create_agent(model, tools=[lc_tool(desk.tools[0])], name="desk", middleware=[EasyV2VGate()], checkpointer=True)
    use_desk = [runs_before == 1]                          # else the subgraph is first used in the run that is cancelled
    graph = lg.StateGraph(lg.MessagesState)
    graph.add_node("desk", inner)
    graph.add_node("hello", lambda state: {"messages": [core.AIMessage("Hello.")]})
    graph.add_conditional_edges(lg.START, lambda state: "desk" if use_desk[0] else "hello", ["desk", "hello"])
    thread, ctx = await LangGraph(graph.compile(checkpointer=saver)).open("c1"), context(desk)
    await run(thread, make_brain_task("request-one"), ctx)
    use_desk[0] = True
    for name in ("request-two", "request-three"):          # two in a row
        desk.hold, desk.entered = asyncio.Event(), asyncio.Event()
        running = asyncio.ensure_future(run(thread, make_brain_task(name, first=False), ctx))
        await desk.entered.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        desk.hold.set()
        await ctx.tools.drain()
    for name, answer in (("request-four", "Thursday."), ("request-five", "Bye.")):
        assert (await run(thread, make_brain_task(name, first=False), ctx)).text == answer
    seen = [any(f"request-{number}" in text for text in model.seen()) for number in ("one", "two", "three", "four", "five")]
    assert seen == [True, False, False, True, True]
    assert sum(text.startswith("Noted") for text in model.seen()) == runs_before


class SyncOnly(memory.InMemorySaver):  # type: ignore[misc,name-defined]
    """As langgraph's SqliteSaver."""
    async def aget_tuple(self, config: Any) -> Any:
        raise NotImplementedError("The saver does not support async methods.")


def test_a_saver_without_async_methods_is_refused_at_startup() -> None:
    base = pytest.importorskip("langgraph.checkpoint.base")
    inherits = type("PostgresSaver", (memory.InMemorySaver,), {"aget_tuple": base.BaseCheckpointSaver.aget_tuple})
    for saver in (SyncOnly(), inherits()):
        with pytest.raises(EasyV2VError) as raised:
            LangGraph(make_agent(scripted(), [], saver=saver))
        assert code_of(raised) == "E104" and "async" in str(raised.value)


async def test_langgraph_no_checkpointer_window_mode_and_w105() -> None:
    model = scripted("One.", "Two.")
    graph = make_graph(model, [])
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # a note for the session to show; the adapter prints nothing
        brain = LangGraph(graph, window=1)
    assert (brain.info.memory, brain.info.asks) == ("window", False)
    assert brain.info.notes == (f"W105: {error('W105').message}",)
    assert LangGraph(make_graph(model, [], saver=memory.InMemorySaver())).info.notes == ()
    thread = await brain.open("c1")
    for _ in range(2):
        await run(thread, make_brain_task(transcript=(caller("alpha"), assistant("bravo"))), FakeBrainContext())
        text, = model.seen()
        assert ("alpha" in text, "bravo" in text) == (False, True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chosen = LangGraph(graph, memory="window")         # so there is nothing to warn about
    assert chosen.info.notes == ()

    async def pick(state: Any) -> Any:
        lg_types.interrupt({"ask": "Which size?"})
    for options in ({}, {"question": lambda payload: payload["ask"], "resume": lambda reply: reply.text}):
        ctx = FakeBrainContext(replies=["large"])
        with pytest.raises(EasyV2VError) as raised:        # it can pause, and nobody could make it go on
            await answer_of(one_node(pick), ctx, memory="window", **options)
        assert (code_of(raised), ctx.asked) == ("E114", [])


class Keeps(memory.InMemorySaver):  # type: ignore[misc,name-defined]
    """A saver that cannot delete a thread, as the base class of every saver."""
    async def adelete_thread(self, thread_id: str) -> None:
        raise NotImplementedError


async def test_a_saver_that_cannot_forget_a_thread_does_not_end_the_conversation() -> None:
    desk, model = Desk(), scripted(Call("book", day="Friday"), "Second.", "Third.")
    desk.hold = asyncio.Event()
    thread, ctx = await LangGraph(make_agent(model, [lc_tool(desk.tools[0])], saver=Keeps())).open("c1"), context(desk)
    running = asyncio.ensure_future(run(thread, make_brain_task("request-one"), ctx))
    await desk.entered.wait()
    running.cancel()                                       # the first run of the thread: there is nothing to go back to
    with pytest.raises(asyncio.CancelledError):
        await running
    desk.hold.set()
    await ctx.tools.drain()
    assert (await run(thread, make_brain_task("request-two", first=False), ctx)).text == "Second."
    assert not any("request-one" in text for text in model.seen())
    assert (await run(thread, make_brain_task("request-three", first=False), ctx)).text == "Third."
    assert [sum(name in text for text in model.seen()) for name in ("request-one", "request-two")] == [0, 1]

    model = scripted("One.", "Two.")
    thread = await LangGraph(make_agent(model, [], saver=Keeps()), memory="window").open("c1")
    for expected in ("One.", "Two."):                      # the same task and revision twice
        assert (await run(thread, make_brain_task("request-one"), FakeBrainContext())).text == expected
        assert sum("request-one" in text for text in model.seen()) == 1


async def test_langchain_runnable_window_memory() -> None:
    model = scripted("Hello.", "Hello again.")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        brain = LangGraph(model, window=1)
    assert (brain.info.memory, brain.info.notes) == ("window", ())
    thread = await brain.open("c1")
    for expected in ("Hello.", "Hello again."):
        answer = await run(thread, make_brain_task(transcript=(caller("alpha"), assistant("bravo"))), FakeBrainContext())
        text, = model.seen()
        assert (answer.text, "alpha" in text, "bravo" in text) == (expected, False, True)
    shaped = LangGraph(lc_tools_echo(), input=lambda text: {"question": text})
    assert (await run(await shaped.open("c1"), make_brain_task("what now"), FakeBrainContext())).data["question"]


def lc_tools_echo() -> Any:
    from langchain_core.runnables import RunnableLambda

    return RunnableLambda(lambda given: given)


async def test_memory_window_option_on_every_adapter() -> None:
    desk, saver = Desk(), memory.InMemorySaver()
    model = scripted(Call("book", day="Friday"), "One.", "Two.")
    brain = LangGraph(make_agent(model, [lc_tool(desk.tools[0])], approvals(["book"]), saver=saver), memory="window", window=2)
    assert (brain.info.memory, brain.info.asks) == ("window", True)
    thread, ctx = await brain.open("c1"), context(desk, replies=["yes"])
    turns = (caller("alpha"), assistant("bravo"), caller("charlie"))
    await run(thread, make_brain_task(transcript=turns), ctx)
    assert desk.booked == ["Friday"]                       # it can still pause
    await run(thread, make_brain_task(id="t2", transcript=turns, first=False), ctx)
    text, = model.seen()
    assert ("alpha" in text, "bravo" in text, "charlie" in text) == (False, True, True)
    assert not any(saver.storage.values())                 # and leaves nothing behind
    windowed: Any = LangGraph(make_agent(model, []))
    assert windowed._windowed(3).info.memory == "window"


# ---- what the framework gets, and what it says about itself ------------------------------------------------
async def test_per_call_deps_reach_framework_context() -> None:
    from langchain_core.runnables import RunnableConfig

    got: list[Any] = []

    async def who(config: RunnableConfig) -> str:
        """Who."""
        got.append(config["configurable"])
        return "ok"
    who.__annotations__["config"] = RunnableConfig
    own = {"configurable": {"easyv2v_deps": "mine", "tenant": "t9"}}
    for config, deps, tenant in ((None, "deps", None), (own, "mine", "t9"), (lambda call: {
            "configurable": {"tenant": call.deps}}, "deps", "deps")):
        agent = make_agent(scripted(Call("who"), "Done."), [who])
        await answer_of(agent, FakeBrainContext(deps="deps"), config=config)
        seen = got.pop()
        assert (seen["easyv2v_deps"], seen.get("tenant"), seen["thread_id"]) == (deps, tenant, "c1")


async def test_current_call_visible_in_sync_tools() -> None:
    got: list[Any] = []
    ctx = FakeBrainContext(deps="deps")

    def who() -> str:
        """Who."""
        got.append(current_call().deps)
        return "ok"
    for graph in (make_agent(scripted(Call("who"), "Done."), [who]),
                  make_graph(scripted(Call("who"), "Done."), [who], saver=memory.InMemorySaver())):
        token = bind_call(ctx.call)                        # as the bridge does around a run
        try:
            await answer_of(graph, ctx)
        finally:
            unbind_call(token)
        assert got.pop() == "deps"


async def test_structured_output_is_kept_as_data() -> None:
    from langchain.agents.structured_output import ToolStrategy
    from pydantic import BaseModel

    class Slot(BaseModel):
        day: str
    agent = langchain.create_agent(scripted(Call("Slot", day="Friday")), tools=[], response_format=ToolStrategy(Slot),
                                   checkpointer=memory.InMemorySaver())
    answer = await answer_of(agent)
    assert (answer.text, answer.data) == ('{"day": "Friday"}', Slot(day="Friday"))


async def test_a_graph_that_adds_nothing_does_not_answer_with_the_request() -> None:
    async def nothing(state: Any) -> Any:
        return {}

    async def as_a_dict(state: Any) -> Any:
        return {"messages": [{"role": "assistant", "content": "Friday is free."}]}
    answer = await answer_of(one_node(nothing, saver=memory.InMemorySaver()), FakeBrainContext())
    assert (answer.status, "book a table" in answer.text) == ("failed", False)
    plain = lg.StateGraph(dict[str, Any])                  # a state without message objects
    plain.add_node("only", as_a_dict)
    plain.add_edge(lg.START, "only")
    assert (await answer_of(plain.compile(), FakeBrainContext(), input=lambda text: {"messages": []},
                            memory="window")).text == "Friday is free."


async def test_a_question_that_is_not_a_yes_rejects() -> None:
    for reply in (Reply("superseded"), Reply("closed"), Reply("timeout")):
        desk, model = Desk(), scripted(Call("book", day="Friday"), "Fine.")
        await answer_of(make_agent(model, [lc_tool(desk.tools[0])], approvals(["book"])), context(desk, replies=[reply]))
        assert desk.booked == []
        assert any("has NOT happened" in text for text in model.seen())


def test_info_tells_what_the_gate_covers() -> None:
    tools, saver = [lc_tool(spec) for spec in Desk().tools], memory.InMemorySaver()
    gated, bare = make_agent(scripted(), tools), make_agent(scripted(), tools, gate=False)
    whole = LangGraph(gated).info
    assert (whole.name, whole.tools, whole.shields_writes, whole.ungated) == (
        "support (LangGraph)", ToolControl.INTERCEPT, True, ())
    assert LangGraph(bare).info.tools is ToolControl.ABORT
    assert LangGraph(make_graph(scripted(), tools, saver=saver)).info.ungated
    parent = lg.StateGraph(lg.MessagesState)               # one gated agent does not vouch for the other
    parent.add_node("one", gated)
    parent.add_node("two", bare)
    parent.add_edge(lg.START, "one")
    parent.add_edge("one", "two")
    mixed = LangGraph(parent.compile(checkpointer=saver)).info
    assert (mixed.tools, mixed.tool_list) == (ToolControl.ABORT, None)


def test_only_fake_models_need_no_key() -> None:
    fakes: Any = LangGraph(make_agent(scripted(), []))
    closure: Any = LangGraph(make_graph(scripted(), [], saver=memory.InMemorySaver()))
    unknown: Any = LangGraph(lc_tools_echo())
    assert (fakes.needs_live_model, closure.needs_live_model, unknown.needs_live_model) == (False, False, True)


def test_looking_at_a_graph_builds_no_model() -> None:
    class Configurable(runnables.RunnableLambda):  # type: ignore[misc,name-defined]
        """As init_chat_model(configurable_fields=...): to look for a name it lacks, it builds the real client."""
        def __getattr__(self, name: str) -> Any:
            if not name.startswith("__"):
                built.append(name)
                raise ImportError("the package of the real model is missing")
            raise AttributeError(name)
    built: list[str] = []
    model = Configurable(lambda messages: core.AIMessage(content="Hello."))
    built.clear()

    async def think(state: Any) -> Any:
        return {"messages": [await model.ainvoke(state["messages"])]}
    makes: list[Any] = [one_node(think, saver=memory.InMemorySaver()), model, model.bind(stop=["x"])]
    for made in makes:
        brain: Any = LangGraph(made)
        assert (brain.needs_live_model, built) == (True, [])


def test_a_wrapped_graph_keeps_its_checkpointer() -> None:
    graph = make_graph(scripted(), [], saver=memory.InMemorySaver())
    assert LangGraph(graph.bind(debug=True)).info.memory == "thread"


def test_a_closure_may_hold_an_object_that_cannot_be_looked_at() -> None:
    class Proxy:
        def __getattribute__(self, name: str) -> Any:
            raise RuntimeError("used outside of its context")
    proxy, model = Proxy(), scripted()

    async def think(state: Any) -> Any:
        return {"messages": [await model.ainvoke(state["messages"])], "seen": proxy}
    brain: Any = LangGraph(one_node(think, saver=memory.InMemorySaver()))
    assert (brain.needs_live_model, brain.info.needs_approval) == (False, frozenset())


def test_what_is_no_graph_is_refused() -> None:
    class State(dict[str, Any]):
        pass
    other = lg.StateGraph(State)
    other.add_node("x", lambda state: state)
    other.add_edge(lg.START, "x")
    compiled = other.compile(checkpointer=memory.InMemorySaver())
    for wrong in (object(), lg.StateGraph(lg.MessagesState), compiled):
        with pytest.raises(EasyV2VError) as raised:
            LangGraph(wrong)
        assert code_of(raised) == "E104"
    LangGraph(compiled, input=lambda text: {"question": text})
