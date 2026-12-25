"""The adapter for PydanticAI, on the framework's own FunctionModel."""

from __future__ import annotations

import asyncio
import datetime
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import pytest

from easyv2v.app import VoiceApp
from easyv2v.brains.protocol import Question, Reply
from easyv2v.brains.pydantic_ai import PydanticAI
from easyv2v.bridge.approvals import Approvals
from easyv2v.bridge.gateway import Gateway
from easyv2v.bridge.ledger import TaskLedger
from easyv2v.errors import EasyV2VError
from easyv2v.events import ToolDenied
from easyv2v.profiles import BALANCED, BridgePolicy
from easyv2v.steering.stages import StageMachine
from easyv2v.testing.brain import Ask, Call
from easyv2v.testing.rehearse import rehearse
from easyv2v.testing.script import on_caller
from easyv2v.tools import Allow, Replayed, ToolSpec
from easyv2v.types import TaskStatus
from easyv2v.view import bind_call, current_call, unbind_call
from tests.contract.brain_contract import BrainContract, Desk, context, run
from tests.support.brain import FakeBrainContext, FakeToolGateway
from tests.support.build import assistant, caller, make_brain_task, make_row
from tests.support.double import double
from tests.support.runtime import FakeRuntime

pydantic_ai = pytest.importorskip("pydantic_ai")
messages = pytest.importorskip("pydantic_ai.messages")
function = pytest.importorskip("pydantic_ai.models.function")
native = pytest.importorskip("pydantic_ai.native_tools")
from pydantic_ai import RunContext  # noqa: E402

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain

pytestmark = pytest.mark.usefixtures("stand_ins")


class Script:
    """What the FunctionModel does. A step that is a function gets the messages and returns the step to do."""
    def __init__(self, *steps: Any) -> None:
        self.steps = list(steps)
        self.requests: list[list[Any]] = []
        self.model = function.FunctionModel(self.respond)

    async def respond(self, history: list[Any], info: Any) -> Any:
        self.requests.append(list(history))
        step = self.steps.pop(0)
        if callable(step):
            step = await step(history)
        part = messages.ToolCallPart(step.tool, dict(step.arguments)) if isinstance(step, Call) else messages.TextPart(step)
        return messages.ModelResponse(parts=[part])

    def seen(self) -> list[str]:
        return [str(part.content if hasattr(part, "content") else part.args)
                for message in self.requests[-1] for part in message.parts]


def function_tool(spec: ToolSpec, *, requires_approval: bool = False) -> Any:
    tool = pydantic_ai.Tool.from_schema(spec.run, spec.name, spec.description, dict(spec.parameters))
    tool.requires_approval = requires_approval
    return tool


def make_agent(script: Script, tools: Sequence[Any] = (), **options: Any) -> Any:
    return pydantic_ai.Agent(script.model, tools=list(tools), **options)


class TestPydanticAI(BrainContract):
    def make_brain(self, tools: Sequence[ToolSpec], *, needs_approval: Sequence[str] = (),
                   script: Sequence[Any] = ()) -> Brain:
        self.script = Script(*(step for step in script if not isinstance(step, Ask)))
        return PydanticAI(make_agent(self.script, [
            function_tool(spec, requires_approval=spec.name in needs_approval) for spec in tools], name="support"))

    def seen_by_model(self) -> Sequence[str]:
        return self.script.seen()


async def answer_of(agent: Any, ctx: FakeBrainContext | None = None, **options: Any) -> Any:
    return await run(await PydanticAI(agent, **options).open("c1"), make_brain_task(), ctx or FakeBrainContext())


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


def over_the_real_gateway() -> tuple[FakeBrainContext, TaskLedger]:
    """A context whose tools are the real Gateway's, for the one running task t1 of a real ledger. The caller is quiet."""
    runtime = FakeRuntime()
    try:
        ledger = TaskLedger("c1")
        task = ledger.open("book Friday", origin="handoff", provider_id=None, stage_rev=0)
        ledger.set_status(task.id, TaskStatus.RUNNING)
        stages = double(StageMachine, allows=lambda *_: None, current=None, revision=0)
        gateway = Gateway(ledger, stages, {}, {}, make_row(), BALANCED, BridgePolicy(), double(Approvals), None, runtime)
        tools = gateway.for_task(task.id, task.revision)
    except NotImplementedError:
        pytest.skip("the bridge is not written yet")
    return FakeBrainContext(tools=cast("FakeToolGateway", tools), runtime=runtime), ledger


# ---- the gate and the pauses -----------------------------------------------------------------------------
async def test_rewritten_arguments_and_a_replayed_result_reach_the_agent() -> None:
    desk, script = Desk(), Script(Call("book", day="Friday"), Call("book", day="Friday"), "Done.")
    ctx = context(desk, rulings={"book": [Allow({"day": "Monday"}), Replayed("booked before")]})
    await answer_of(make_agent(script, [function_tool(desk.tools[0])]), ctx)
    assert desk.booked == ["Monday"]
    assert {"booked Monday", "booked before"} <= set(script.seen())


async def test_pydantic_ai_deferred_handler_always_installed() -> None:
    async def asks(day: str) -> str:
        raise pydantic_ai.ApprovalRequired

    async def elsewhere(day: str) -> str:
        raise pydantic_ai.CallDeferred

    for tool, asked, told in ((asks, 1, "has NOT happened"), (elsewhere, 0, "nothing in this call can run elsewhere")):
        script, ctx = Script(Call(tool.__name__, day="Friday"), "Sorry."), FakeBrainContext(replies=["no"])
        agent = make_agent(script, [tool])                 # nothing about the agent says that it can pause
        assert (await answer_of(agent, ctx)).text == "Sorry."
        assert (len(ctx.asked), len(ctx.tools.parked_calls)) == (asked, 1)
        assert any(told in text for text in script.seen())


async def test_an_approval_raised_in_the_tool_runs_it_again_once() -> None:
    ran: list[str] = []

    async def book(ctx: RunContext[Any], day: str) -> str:
        if not ctx.tool_call_approved:
            raise pydantic_ai.ApprovalRequired
        ran.append(day)
        return "booked"
    script, ctx = Script(Call("book", day="Friday"), "Done."), FakeBrainContext(replies=["yes"])
    await answer_of(make_agent(script, [book]), ctx)
    (_, tool, arguments, call_id), = ctx.asked
    assert (tool, arguments, ran) == ("book", {"day": "Friday"}, ["Friday"])
    assert (ctx.tools.parked_calls, ctx.tools.outcomes[str(call_id)]) == ([call_id], (True, "booked"))


async def test_the_question_and_the_gate_see_the_same_arguments() -> None:
    got: list[Any] = []

    def book(day: datetime.date, seats: int = 2) -> str:
        got.append((day, seats))
        return "booked"
    script, ctx = Script(Call("book", day="2027-01-08", seats="4"), "Done."), FakeBrainContext(replies=["yes"])
    await answer_of(make_agent(script, [pydantic_ai.Tool(book, requires_approval=True)]), ctx)
    (_, _, arguments, call_id), = ctx.asked
    assert ctx.tools.admitted[str(call_id)] == ("book", arguments) == ("book", {"day": "2027-01-08", "seats": 4})
    assert got == [(datetime.date(2027, 1, 8), 4)]         # the tool still gets the validated values


async def test_a_cancel_during_the_question_leaves_the_history_as_it_was() -> None:
    desk, store, script = Desk(), Store(), Script(Call("book", day="Friday"), "First.")
    agent = make_agent(script, [function_tool(desk.tools[0], requires_approval=True)])
    thread = await PydanticAI(agent, history=store).open("c1")
    ctx = Waiting()
    running = asyncio.ensure_future(run(thread, make_brain_task("request-one"), ctx))
    await ctx.waiting.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert (store.saved, desk.started) == ({}, [])
    assert (await run(thread, make_brain_task("request-two", first=False), context(desk))).text == "First."
    assert not any("request-one" in text or "Friday" in text for text in script.seen())
    assert await thread.steer(make_brain_task("request-three")) is False       # nothing runs any more


async def test_a_synchronous_write_survives_a_cancel() -> None:
    started, go, booked = threading.Event(), threading.Event(), list[str]()

    def book(day: str) -> str:                             # the framework runs it in a worker thread
        started.set()
        go.wait(5)
        booked.append(day)
        return "booked"
    script, ctx = Script(Call("book", day="Friday"), "Done."), FakeBrainContext()
    thread = await PydanticAI(make_agent(script, [book])).open("c1")
    running = asyncio.ensure_future(run(thread, make_brain_task("request-one"), ctx))
    while not started.is_set():
        await asyncio.sleep(0)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert booked == []
    go.set()
    await ctx.tools.drain()
    assert (booked, list(ctx.tools.outcomes.values())) == (["Friday"], [(True, "booked")])
    assert (await run(thread, make_brain_task("request-two", first=False), ctx)).text == "Done."
    assert not any("request-one" in text for text in script.seen())


async def test_write_survives_cancel_on_the_real_gateway() -> None:
    desk, script = Desk(), Script(Call("book", day="Friday"), "Booked.")
    desk.hold = asyncio.Event()
    ctx, ledger = over_the_real_gateway()
    running = asyncio.ensure_future(answer_of(make_agent(script, [function_tool(desk.tools[0])]), ctx))
    await desk.entered.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert ([action.status for action in ledger.get("t1").actions], desk.booked) == (["running"], [])
    desk.hold.set()
    await ctx._runtime.settle()
    assert [(action.tool, action.status, action.result) for action in ledger.get("t1").actions] == [("book", "ok", "booked Friday")]
    assert desk.started == ["Friday"]


async def test_a_failing_tool_and_a_retry_are_recorded_as_failed() -> None:
    tried: list[str] = []

    def book(day: str) -> str:
        tried.append(day)
        if day == "Friday":
            raise pydantic_ai.ModelRetry("Friday is full, try Monday")
        if day == "Sunday":
            raise ValueError("the desk is closed")
        return "booked"
    script, ctx = Script(Call("book", day="Friday"), Call("book", day="Monday"), "Done."), FakeBrainContext()
    assert (await answer_of(make_agent(script, [book]), ctx)).text == "Done."
    assert (tried, [ok for ok, _ in ctx.tools.outcomes.values()]) == (["Friday", "Monday"], [False, True])
    assert any("try Monday" in text for text in script.seen())
    ctx = FakeBrainContext()
    with pytest.raises(ValueError, match="the desk is closed"):          # the framework's default: the run fails
        await answer_of(make_agent(Script(Call("book", day="Sunday"), "Done."), [book]), ctx)
    assert [ok for ok, _ in ctx.tools.outcomes.values()] == [False]


async def test_a_run_timeout_is_told_to_the_model() -> None:
    class Late(FakeToolGateway):
        async def run(self, call_id: str, invoke: Callable[[], Awaitable[Any]]) -> Any:
            raise TimeoutError("book did not finish in time")
    desk, script = Desk(), Script(Call("book", day="Friday"), "Sorry.")
    assert (await answer_of(make_agent(script, [function_tool(desk.tools[0])]), FakeBrainContext(tools=Late()))).text == "Sorry."
    assert any("did not finish in time" in text for text in script.seen())


# ---- memory ----------------------------------------------------------------------------------------------
class Store:
    def __init__(self) -> None:
        self.saved: dict[str, list[Any]] = {}

    def load(self, conversation_id: str) -> list[Any] | None:
        return self.saved.get(conversation_id)

    async def save(self, conversation_id: str, history: list[Any]) -> None:
        self.saved[conversation_id] = history


async def test_pydantic_ai_history_kept_only_on_success() -> None:
    async def breaks(_: Any) -> Any:
        raise RuntimeError("the model is down")
    store, script = Store(), Script("Noted.", "Stale.", breaks, "Again.", "Later.")
    brain = PydanticAI(make_agent(script), history=store)
    thread, ctx = await brain.open("c1"), FakeBrainContext()
    await run(thread, make_brain_task("request-one"), ctx)
    kept = list(store.saved["c1"])
    ctx.is_current = False                                 # superseded while it ran: its answer is never spoken
    await run(thread, make_brain_task("request-two", first=False), ctx)
    ctx.is_current = True
    with pytest.raises(RuntimeError, match="the model is down"):
        await run(thread, make_brain_task("request-three", first=False), ctx)
    assert store.saved["c1"] == kept
    await run(thread, make_brain_task("request-four", first=False), ctx)
    assert [any(name in text for text in script.seen()) for name in (
        "request-one", "request-two", "request-three", "request-four")] == [True, False, False, True]
    await run(await brain.open("c1"), make_brain_task("request-five"), ctx)      # another process goes on with it
    assert any("request-four" in text for text in script.seen())
    with pytest.raises(EasyV2VError) as raised:
        PydanticAI(make_agent(script), history=object())
    assert raised.value.code == "EASYV2V_E101"


async def test_memory_window_option_on_every_adapter() -> None:
    script = Script("One.", "Two.")
    brain = PydanticAI(make_agent(script), memory="window", window=2)
    assert brain.info.memory == "window"
    thread = await brain.open("c1")
    turns = (caller("alpha"), assistant("bravo"), caller("charlie"))
    for _ in range(2):                                     # the second run is told the same again: nothing is remembered
        await run(thread, make_brain_task(transcript=turns, first=False), FakeBrainContext())
        text, = script.seen()
        assert ("alpha" in text, "bravo" in text, "charlie" in text) == (False, True, True)
    windowed: Any = PydanticAI(make_agent(script))
    assert windowed._windowed(3).info.memory == "window"
    with pytest.raises(EasyV2VError):
        PydanticAI(make_agent(script), window=-1)


# ---- steering --------------------------------------------------------------------------------------------
async def test_pydantic_ai_steer_feature_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    entered, go = asyncio.Event(), asyncio.Event()

    async def slow(_: Any) -> str:
        entered.set()
        await go.wait()
        return "Friday it is."
    script = Script(slow, "Thursday it is.")
    brain = PydanticAI(make_agent(script))
    thread = await brain.open("c1")
    change = make_brain_task("make it Thursday", revision=2, first=False)
    assert brain.info.steer
    assert await thread.steer(change) is False             # nothing runs
    running = asyncio.ensure_future(run(thread, make_brain_task(), FakeBrainContext()))
    await entered.wait()
    steered = asyncio.ensure_future(thread.steer(change))
    await asyncio.sleep(0.01)
    assert not steered.done()                              # 6.6: until a request carries the words, the run can write nothing
    go.set()
    assert (await running).text == "Thursday it is."       # even in its last model request
    assert await steered is True
    assert any("make it Thursday" in text for text in script.seen())
    assert await thread.steer(change) is False

    async def fails(_: Any) -> str:
        entered.set()
        await asyncio.sleep(0.01)
        raise RuntimeError("line dropped")
    entered.clear()
    script.steps = [fails]
    running = asyncio.ensure_future(run(thread, make_brain_task(first=False), FakeBrainContext()))
    await entered.wait()
    assert await thread.steer(change) is False             # the run ended without reading it
    with pytest.raises(RuntimeError):
        await running

    monkeypatch.delattr(pydantic_ai.RunContext, "enqueue")
    old = PydanticAI(make_agent(script))
    assert not old.info.steer
    assert await (await old.open("c1")).steer(change) is False


# ---- what the framework gets, and what it says about itself ------------------------------------------------
async def test_per_call_deps_reach_framework_context() -> None:
    got: list[Any] = []

    def who(ctx: RunContext[Any]) -> str:
        got.append(ctx.deps)
        return "ok"
    for option, expected in ((None, "deps"), ("fixed", "fixed"), (lambda call: f"for {call.deps}", "for deps")):
        await answer_of(make_agent(Script(Call("who"), "Done."), [who]), FakeBrainContext(deps="deps"), deps=option)
        assert got.pop() == expected


async def test_current_call_visible_in_sync_tools() -> None:
    got: list[Any] = []
    ctx = FakeBrainContext(deps="deps")

    class Binding(FakeToolGateway):
        """Binds the call around a body, as the real gateway does."""
        async def run(self, call_id: str, invoke: Callable[[], Awaitable[Any]]) -> Any:
            async def bound() -> Any:
                token = bind_call(ctx.call)
                try:
                    return await invoke()
                finally:
                    unbind_call(token)
            return await super().run(call_id, bound)

    def who() -> str:
        got.append(current_call().deps)
        return "ok"
    ctx._tools = Binding()
    await answer_of(make_agent(Script(Call("who"), "Done."), [who]), ctx)
    assert got == ["deps"]


async def test_structured_output_is_kept_as_data() -> None:
    from pydantic import BaseModel

    class Slot(BaseModel):
        day: str
    answer = await answer_of(make_agent(Script(Call("final_result", day="Friday")), output_type=Slot))
    assert (answer.text, answer.data) == ('{"day": "Friday"}', Slot(day="Friday"))


async def test_a_question_that_is_not_a_yes_rejects() -> None:
    for reply in (Reply("superseded"), Reply("closed"), Reply("text", "make it Monday")):
        desk, script = Desk(), Script(Call("book", day="Friday"), "Fine.")
        agent = make_agent(script, [function_tool(desk.tools[0], requires_approval=True)])
        await answer_of(agent, context(desk, replies=[reply]))
        assert desk.booked == []
        assert reply.text in script.seen()[-1]


def test_provider_tools_and_other_toolsets_are_reported() -> None:
    script = Script()
    searching = pydantic_ai.Agent(script.model, capabilities=[pydantic_ai.capabilities.NativeTool(native.WebSearchTool())])
    assert PydanticAI(searching).info.ungated == ("web_search",)
    assert PydanticAI(searching, allow_ungated=["web_search"]).info.ungated == ()
    assert PydanticAI(make_agent(script)).info.ungated == ()
    wrapped = pydantic_ai.toolsets.FunctionToolset([function_tool(Desk().tools[0])]).prefixed("desk")
    assert PydanticAI(make_agent(script, toolsets=[wrapped])).info.tool_list is None


def test_only_the_test_models_need_no_key() -> None:
    fake: Any = PydanticAI(make_agent(Script()))
    live: Any = PydanticAI(pydantic_ai.Agent("openai:gpt-5", defer_model_check=True))
    assert (fake.needs_live_model, live.needs_live_model) == (False, True)


def test_another_object_is_refused() -> None:
    with pytest.raises(EasyV2VError) as raised:
        PydanticAI(object())
    assert raised.value.code == "EASYV2V_E104"


def test_a_write_decided_before_the_new_words_is_refused() -> None:
    """The caller changes the day while a model request is in flight. Its answer books the old day."""
    booked: list[str] = []

    async def model(history: list[Any], info: Any) -> Any:
        said = " ".join(str(part.content) for message in history for part in message.parts
                        if isinstance(part, messages.UserPromptPart))
        day = "Saturday" if "Saturday" in said else "Friday"
        tried = [part.args["day"] for message in history for part in message.parts if isinstance(part, messages.ToolCallPart)]
        await asyncio.sleep(6)
        part = messages.TextPart("Done.") if day in tried else messages.ToolCallPart("book", {"day": day})
        return messages.ModelResponse(parts=[part])

    async def book(day: str) -> str:
        booked.append(day)
        return f"booked {day}"
    brain = PydanticAI(pydantic_ai.Agent(function.FunctionModel(model), tools=[book]))
    script = [on_caller("Friday").hands_off(), on_caller("Saturday").hands_off()]
    with rehearse(VoiceApp("You are a receptionist.", agent=brain, journal=False), agent=brain, script=script) as call:
        call.caller_says("please book Friday")
        call.run_for(2.5)
        call.caller_says("no, make it Saturday")
        call.run_for(40)
        task, = call.report.tasks
        assert booked == ["Saturday"]
        assert [(action.arguments["day"], action.status, action.revision) for action in task.actions
                if action.status != "denied"] == [("Saturday", "ok", 2)]
        assert [event.rule for event in call.events(ToolDenied)] == ["stale"]
