"""The adapter for the OpenAI Agents SDK, on the SDK's own ScriptedModel."""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import json
import subprocess
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, cast

import pytest

from easyv2v.brains.openai_agents import OpenAIAgents
from easyv2v.brains.protocol import Question, Reply
from easyv2v.bridge.approvals import Approvals
from easyv2v.bridge.gateway import Gateway
from easyv2v.bridge.ledger import TaskLedger
from easyv2v.errors import EasyV2VError
from easyv2v.profiles import BALANCED, BridgePolicy
from easyv2v.steering.stages import StageMachine
from easyv2v.testing.brain import Ask, Call
from easyv2v.tools import Allow, Replayed, ToolSpec
from easyv2v.types import TaskStatus
from easyv2v.view import bind_call, current_call, unbind_call
from tests.contract.brain_contract import BrainContract, Desk, context, run
from tests.support.brain import FakeBrainContext, FakeToolGateway
from tests.support.build import assistant, caller, make_brain_task, make_row
from tests.support.double import double
from tests.support.runtime import FakeRuntime

agents = pytest.importorskip("agents")
testing = pytest.importorskip("agents.testing")
from agents import RunContextWrapper, function_tool  # noqa: E402

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain

pytestmark = pytest.mark.usefixtures("stand_ins")


@pytest.fixture(autouse=True)
def _no_tracing() -> None:
    agents.set_tracing_disabled(True)


_ids = itertools.count()                                   # the SDK refuses a call id that it has seen in the same run


def scripted(*script: Any) -> Any:
    """The SDK's test model. A handoff is Call("transfer_to_<agent>")."""
    steps = [testing.function_call(step.tool, step.arguments, call_id=f"call{next(_ids)}") if isinstance(step, Call)
             else testing.assistant_message(step) for step in script]
    return testing.ScriptedModel([[step] for step in steps])


def spec_tool(spec: ToolSpec, **options: Any) -> Any:
    async def invoke(_: Any, arguments: str) -> Any:
        return await spec.run(**json.loads(arguments))
    return agents.FunctionTool(name=spec.name, description=spec.description, params_json_schema=dict(spec.parameters),
                               on_invoke_tool=invoke, strict_json_schema=False, **options)


def make_agent(*script: Any, tools: Sequence[Any] = (), **options: Any) -> Any:
    return agents.Agent(**{"name": "support", "tools": list(tools), "model": scripted(*script), **options})


def seen(model: Any, call: int = -1) -> list[str]:
    """Every item of one request to the model, as text."""
    items = model.calls[call].input
    return [items] if isinstance(items, str) else [json.dumps(item, default=str) for item in items]


class TestOpenAIAgents(BrainContract):
    def make_brain(self, tools: Sequence[ToolSpec], *, needs_approval: Sequence[str] = (),
                   script: Sequence[Any] = ()) -> Brain:
        if any(isinstance(step, Ask) for step in script):
            script = ("",)                                 # the contract only reads info of this subject
        self.model = scripted(*script)
        return OpenAIAgents(agents.Agent(name="support", model=self.model, tools=[
            spec_tool(spec, needs_approval=spec.name in needs_approval) for spec in tools]))

    def seen_by_model(self) -> Sequence[str]:
        return seen(self.model)


class TestOpenAIAgentsWindow(TestOpenAIAgents):
    def make_brain(self, tools: Sequence[ToolSpec], **options: Any) -> Brain:
        super().make_brain(tools, **options)
        return OpenAIAgents(agents.Agent(name="support", model=self.model, tools=[
            spec_tool(spec, needs_approval=spec.name in options.get("needs_approval", ())) for spec in tools]),
            memory="window")

    def seen_by_model(self) -> None:  # type: ignore[override]
        return None                                        # its memory is the transcript, which the contract does not send


async def answer_of(agent: Any, ctx: FakeBrainContext | None = None, **options: Any) -> Any:
    return await run(await OpenAIAgents(agent, **options).open("c1"), make_brain_task(), ctx or FakeBrainContext())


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


# ---- the gate --------------------------------------------------------------------------------------------
async def test_openai_agents_gate_across_handoff() -> None:
    desk = Desk()
    booking = make_agent(Call("book", day="Friday"), "Not yet.", name="booking", tools=[spec_tool(desk.tools[0])])
    for target in (booking, agents.handoff(booking)):
        booking.model = scripted(Call("book", day="Friday"), "Not yet.")
        front = make_agent(Call("transfer_to_booking"), name="front", handoffs=[target])
        booking.handoffs = [front]                         # a cycle
        ctx = context(desk, not_now={"book": "book is not available in stage 'verify'."})
        brain = OpenAIAgents(front)
        assert brain.info.tool_list == (("book", "Book a day."),)
        assert (await run(await brain.open("c1"), make_brain_task(), ctx)).text == "Not yet."
        assert (desk.started, ctx.tools.log) == ([], [("admit", "book")])
        assert any("not available in stage" in item for item in seen(booking.model))
    assert front.handoffs == [target]                      # the developer's own agent is as it was
    assert booking.tools[0].timeout_seconds is None


async def test_a_handoff_function_that_builds_its_agent_is_gated_too() -> None:
    desk = Desk()
    booking = make_agent(Call("book", day="Friday"), "Not yet.", name="booking", tools=[spec_tool(desk.tools[0])])

    async def choose(ctx: Any, arguments: str) -> Any:
        return booking
    handoff = agents.Handoff(tool_name="transfer_to_booking", tool_description="", input_json_schema={},
                             on_invoke_handoff=choose, agent_name="booking")
    front = make_agent(Call("transfer_to_booking"), name="front", handoffs=[handoff])
    assert OpenAIAgents(front).info.tool_list is None      # nobody can know before the call
    await answer_of(front, context(desk, not_now={"book": "closed"}))
    assert desk.started == []


async def test_rewritten_arguments_and_a_replayed_result_reach_the_agent() -> None:
    desk = Desk()
    agent = make_agent(Call("book", day="Friday"), Call("book", day="Friday"), "Done.",
                       tools=[spec_tool(desk.tools[0])])
    ctx = context(desk, rulings={"book": [Allow({"day": "Monday"}), Replayed("booked before")]})
    await answer_of(agent, ctx)
    assert desk.booked == ["Monday"]
    assert any("booked Monday" in item for item in seen(agent.model))
    assert any("booked before" in item for item in seen(agent.model))


async def test_a_tool_error_is_recorded_as_failed_and_told_to_the_model() -> None:
    @function_tool
    async def breaks() -> str:
        raise ValueError("the desk is closed")

    @function_tool(timeout=0.01)
    async def slow() -> str:
        await asyncio.sleep(5)
        return "too late"

    @function_tool(timeout=0.01, timeout_behavior="raise_exception")
    async def strict() -> str:
        await asyncio.sleep(5)
        return "too late"

    @function_tool(failure_error_function=None)
    async def raises() -> str:
        raise ValueError("the desk is closed")

    for tool, told in ((breaks, "An error occurred"), (slow, "timed out")):
        agent = make_agent(Call(tool.name), "Sorry.", tools=[tool])
        ctx = FakeBrainContext()
        assert (await answer_of(agent, ctx)).text == "Sorry."
        assert [ok for ok, _ in ctx.tools.outcomes.values()] == [False]
        assert told in seen(agent.model)[-1]
    with pytest.raises(Exception, match="the desk is closed"):
        await answer_of(make_agent(Call("raises"), "Sorry.", tools=[raises]))
    with pytest.raises(agents.ToolTimeoutError):
        await answer_of(make_agent(Call("strict"), "Sorry.", tools=[strict]))


async def test_arguments_that_are_no_object_never_reach_the_tool() -> None:
    desk = Desk()
    model = testing.ScriptedModel([[testing.function_call("book", "[1]", call_id="c")], [testing.assistant_message("Hm.")]])
    ctx = context(desk)
    await answer_of(make_agent(model=model, tools=[spec_tool(desk.tools[0])]), ctx)
    assert (desk.started, ctx.tools.log) == ([], [])


async def test_openai_agents_interruptions_approve_and_reject() -> None:
    for reply, booked, told in (("yes", ["Friday"], "booked Friday"), ("no", [], "has NOT happened")):
        desk = Desk()
        agent = make_agent(Call("book", day="Friday"), "Done.", tools=[spec_tool(desk.tools[0], needs_approval=True)])
        ctx = context(desk, replies=[reply])
        assert (await answer_of(agent, ctx)).text == "Done."
        (question, tool, arguments, call_id), = ctx.asked
        assert (question.kind, tool, arguments) == ("yes_no", "book", {"day": "Friday"})
        assert any(f'"{call_id}"' in item for item in seen(agent.model))
        assert "Friday" in str(question.text)
        assert desk.booked == booked
        assert any(told in item for item in seen(agent.model))


async def test_two_approvals_of_one_turn_are_asked_one_after_the_other() -> None:
    desk = Desk()
    both = [testing.function_call("book", {"day": day}, call_id=day) for day in ("Friday", "Monday")]
    model = testing.ScriptedModel([both, [testing.assistant_message("Done.")]])
    ctx = context(desk, replies=["no", "yes"])
    await answer_of(make_agent(model=model, tools=[spec_tool(desk.tools[0], needs_approval=True)]), ctx)
    assert ([asked[2] for asked in ctx.asked], desk.booked) == ([{"day": "Friday"}, {"day": "Monday"}], ["Monday"])


async def test_the_question_reads_values_not_brackets() -> None:
    async def never(_: Any, arguments: str) -> str:
        raise AssertionError("it was not approved")
    send = agents.FunctionTool(name="send_mail", description="", params_json_schema={"type": "object"}, on_invoke_tool=never,
                               strict_json_schema=False, needs_approval=True)
    ctx = FakeBrainContext(replies=["no"])
    await answer_of(make_agent(Call("send_mail", to=["Ann", "Bo"], note={"text": "see you"}, cc=None), "Fine.", tools=[send]), ctx)
    assert ctx.asked[0][0].text == "Shall I go ahead with send mail: to Ann Bo, note see you, cc none?"


async def test_a_cancel_during_the_question_leaves_the_session_as_it_was() -> None:
    desk, book = Desk(), Notebook()
    agent = make_agent(Call("book", day="Friday"), "First.", tools=[spec_tool(desk.tools[0], needs_approval=True)])
    thread = await OpenAIAgents(agent, session_factory=lambda _: book).open("c1")
    ctx = Waiting()
    running = asyncio.ensure_future(run(thread, make_brain_task("request-one"), ctx))
    await ctx.waiting.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert (book.items, desk.started) == ([], [])
    assert (await run(thread, make_brain_task("request-two", first=False), context(desk))).text == "First."
    assert not any("request-one" in item or "function_call" in item for item in seen(agent.model))


async def test_writes_of_one_turn_all_survive_a_cancel() -> None:
    desk = Desk()
    desk.hold = asyncio.Event()
    both = [testing.function_call("book", {"day": day}, call_id=day) for day in ("Friday", "Monday")]
    agent = make_agent(model=testing.ScriptedModel([both, [testing.assistant_message("Done.")]]), tools=[spec_tool(desk.tools[0])])
    ctx = context(desk)
    running = asyncio.ensure_future(answer_of(agent, ctx))
    while len(desk.started) < 2:
        await asyncio.sleep(0)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    desk.hold.set()
    await ctx.tools.drain()
    assert (sorted(desk.booked), [ok for ok, _ in ctx.tools.outcomes.values()]) == (["Friday", "Monday"], [True, True])


async def test_write_survives_cancel_on_the_real_gateway() -> None:
    desk = Desk()
    desk.hold = asyncio.Event()
    ctx, ledger = over_the_real_gateway()
    agent = make_agent(Call("book", day="Friday"), "Booked.", tools=[spec_tool(desk.tools[0])])
    running = asyncio.ensure_future(answer_of(agent, ctx))
    await desk.entered.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert ([action.status for action in ledger.get("t1").actions], desk.booked) == (["running"], [])
    desk.hold.set()
    await ctx._runtime.settle()
    assert [(action.tool, action.status, action.result) for action in ledger.get("t1").actions] == [("book", "ok", "booked Friday")]
    assert desk.started == ["Friday"]


async def test_an_approval_rule_of_the_developer_still_decides() -> None:
    desk = Desk()

    async def only_friday(_: Any, arguments: dict[str, Any], call_id: str) -> bool:
        return bool(arguments["day"] == "Friday")
    agent = make_agent(Call("book", day="Monday"), Call("book", day="Friday"), "Done.",
                       tools=[spec_tool(desk.tools[0], needs_approval=only_friday)])
    ctx = context(desk, replies=["yes"])
    await answer_of(agent, ctx)
    assert ([asked[2] for asked in ctx.asked], desk.booked) == ([{"day": "Friday"}], ["Monday", "Friday"])


async def test_an_agent_used_as_a_tool_may_pause_for_an_approval() -> None:
    desk = Desk()
    inner = make_agent(Call("book", day="Friday"), "Booked it.", name="inner",
                       tools=[spec_tool(desk.tools[0], needs_approval=True)])
    agent = make_agent(Call("ask_inner", input="book Friday"), "Done.", tools=[inner.as_tool("ask_inner", "Asks.")])
    ctx = context(desk, replies=["yes"])
    assert "book" in OpenAIAgents(agent).info.needs_approval
    assert (await answer_of(agent, ctx)).text == "Done."
    assert ([asked[1:3] for asked in ctx.asked], desk.booked) == ([("book", {"day": "Friday"})], ["Friday"])
    assert len(ctx.tools.parked_calls) == 1                # the first half of ask_inner is not an outcome
    assert any("Booked it." in item for item in seen(agent.model))


def test_openai_agents_hosted_tools_reported_ungated() -> None:
    inner = make_agent(tools=[spec_tool(Desk().tools[0])], name="inner")
    agent = make_agent(tools=[agents.WebSearchTool(), spec_tool(Desk().tools[1]),
                              inner.as_tool("ask_inner", "Asks the inner agent.")])
    info = OpenAIAgents(agent).info
    assert info.ungated == ("web_search", "book (inside ask_inner)")
    assert info.tool_list == (("look_up", "The tool look_up."), ("ask_inner", "Asks the inner agent."))
    assert OpenAIAgents(agent, allow_ungated=["web_search", "book"]).info.ungated == ()


# ---- memory ----------------------------------------------------------------------------------------------
class Notebook:
    """A session of the developer's."""
    def __init__(self) -> None:
        self.session_id = "real"
        self.items: list[Any] = []

    async def get_items(self, limit: int | None = None) -> list[Any]:
        return self.items[:] if limit is None else self.items[max(0, len(self.items) - limit):]

    async def add_items(self, items: list[Any]) -> None:
        self.items += items

    async def pop_item(self) -> Any:
        return self.items.pop() if self.items else None

    async def clear_session(self) -> None:
        self.items.clear()


async def test_openai_agents_staged_session_commits_only_on_success() -> None:
    desk, book, opened = Desk(), Notebook(), list[str]()

    def factory(conversation_id: str) -> Notebook:
        opened.append(conversation_id)
        return book
    agent = make_agent("Noted.", Call("book", day="Friday"), "Stale.", Call("nonsense"), "Again.",
                       tools=[spec_tool(desk.tools[0])])
    thread = await OpenAIAgents(agent, session_factory=factory).open("c1")
    ctx = context(desk)
    await run(thread, make_brain_task("request-one"), ctx)
    kept = list(book.items)
    assert (opened, len(kept)) == (["c1"], 2)

    ctx.is_current = False                                 # superseded while it ran: its answer is never spoken
    await run(thread, make_brain_task("request-two", first=False), ctx)
    assert book.items == kept
    ctx.is_current = True
    with pytest.raises(agents.ModelBehaviorError):         # it calls a tool that does not exist
        await run(thread, make_brain_task("request-three", first=False), ctx)
    assert book.items == kept
    await run(thread, make_brain_task("request-four", first=False), ctx)
    assert len(book.items) == 4
    assert not any("request-two" in item or "request-three" in item for item in seen(agent.model))


async def test_the_staged_session_reads_pops_and_clears_like_the_real_one() -> None:
    from easyv2v.brains.openai_agents import _StagedSession

    book = Notebook()
    book.items = [1, 2, 3]
    staged = _StagedSession(book, "c1")
    await staged.add_items([4, 5])
    assert (await staged.get_items(), await staged.get_items(3), await staged.get_items(1)) == ([1, 2, 3, 4, 5], [3, 4, 5], [5])
    assert [await staged.pop_item() for _ in range(3)] == [5, 4, 3]
    assert (await staged.get_items(), await staged.get_items(1), book.items) == ([1, 2], [2], [1, 2, 3])
    await staged.add_items([6])
    await staged.commit()
    assert book.items == [1, 2, 6]
    again = _StagedSession(book, "c1")
    await again.clear_session()
    assert (await again.get_items(), await again.pop_item(), book.items) == ([], None, [1, 2, 6])
    await again.commit()
    assert book.items == []


async def test_a_compaction_session_learns_the_last_response() -> None:
    """compaction_mode="previous_response_id" cannot work without it."""
    class Compacting(Notebook):
        told: ClassVar[list[Any]] = []

        async def run_compaction(self, args: Any = None) -> None:
            self.told.append((args, len(self.items)))
    responses = []

    class Numbered(testing.ScriptedModel):  # type: ignore[misc]
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            responses.append(dataclasses.replace(await super().get_response(*args, **kwargs), response_id=f"resp_{len(responses)}"))
            return responses[-1]
    for store in (None, False):
        responses.clear()
        agent = make_agent(model=Numbered([[testing.function_call("look", {}, call_id="c1")], [testing.assistant_message("Nine.")]]),
                           tools=[function_tool(lambda: "nine", name_override="look")],
                           model_settings=agents.ModelSettings(store=store))
        book = Compacting()
        await run(await OpenAIAgents(agent, session_factory=lambda _, book=book: book).open("c1"), make_brain_task(),
                  FakeBrainContext())
        expected = {"response_id": "resp_1"} | ({} if store is None else {"store": store})
        assert book.told.pop() == (expected, 4)


def test_a_live_session_is_refused() -> None:
    with pytest.raises(EasyV2VError) as raised:
        OpenAIAgents(make_agent(), session_factory=Notebook())  # type: ignore[arg-type]
    assert raised.value.code == "EASYV2V_E112"


async def test_memory_window_option_on_every_adapter() -> None:
    agent = make_agent("One.", "Two.", "Three.")
    brain = OpenAIAgents(agent, memory="window", window=2)
    assert brain.info.memory == "window"
    thread = await brain.open("c1")
    turns = (caller("alpha"), assistant("bravo"), caller("charlie"))
    for _ in range(2):                                     # the second run is told the same again: nothing is remembered
        await run(thread, make_brain_task(transcript=turns, first=False), FakeBrainContext())
        text, = seen(agent.model)
        assert ("alpha" in text, "bravo" in text, "charlie" in text) == (False, True, True)
    windowed: Any = OpenAIAgents(agent)
    assert windowed._windowed(3).info.memory == "window"
    for wrong in ({"memory": "disk"}, {"window": -1}):
        with pytest.raises(EasyV2VError) as raised:
            OpenAIAgents(agent, **wrong)
        assert raised.value.code == "EASYV2V_E101"


# ---- what the framework gets ------------------------------------------------------------------------------
async def test_per_call_deps_reach_framework_context() -> None:
    got: list[Any] = []

    @function_tool
    def who(ctx: RunContextWrapper[Any]) -> str:
        got.append(ctx.context)
        return "ok"

    async def by_call(call: Any) -> str:
        return f"for {call.deps}"
    for option, expected in ((None, "deps"), ("fixed", "fixed"), (by_call, "for deps")):
        await answer_of(make_agent(Call("who"), "Done.", tools=[who]), FakeBrainContext(deps="deps"), context=option)
        assert got.pop() == expected


async def test_current_call_visible_in_sync_tools() -> None:
    got: list[Any] = []

    @function_tool
    def who() -> str:
        got.append(current_call().deps)
        return "ok"
    await answer_of(make_agent(Call("who"), "Done.", tools=[who]), Binding(deps="deps"))
    assert got == ["deps"]


class Binding(FakeBrainContext):
    """Its gateway binds the call around a body, as the real one does."""
    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self._tools = BindingGateway(self)


class BindingGateway(FakeToolGateway):
    def __init__(self, ctx: FakeBrainContext) -> None:
        super().__init__()
        self._ctx = ctx

    async def run(self, call_id: str, invoke: Callable[[], Awaitable[Any]]) -> Any:
        async def bound() -> Any:
            token = bind_call(self._ctx.call)
            try:
                return await invoke()
            finally:
                unbind_call(token)
        return await super().run(call_id, bound)


async def test_structured_output_is_kept_as_data() -> None:
    from pydantic import BaseModel

    class Slot(BaseModel):
        day: str
    answer = await answer_of(make_agent('{"day": "Friday"}', output_type=Slot))
    assert (json.loads(answer.text), answer.data) == ({"day": "Friday"}, Slot(day="Friday"))


async def test_a_question_that_is_not_a_yes_rejects() -> None:
    for reply in (Reply("superseded"), Reply("closed"), Reply("text", "make it Monday")):
        desk = Desk()
        agent = make_agent(Call("book", day="Friday"), "Fine.", tools=[spec_tool(desk.tools[0], needs_approval=True)])
        await answer_of(agent, context(desk, replies=[reply]))
        assert desk.booked == []
        assert reply.text in seen(agent.model)[-1]


def test_only_the_test_model_needs_no_key() -> None:
    live: Any = OpenAIAgents(agents.Agent(name="a", model="gpt-5"))
    fake: Any = OpenAIAgents(make_agent("Hi."))
    mixed: Any = OpenAIAgents(make_agent("Hi.", handoffs=[agents.Agent(name="b")]))
    assert (live.needs_live_model, fake.needs_live_model, mixed.needs_live_model) == (True, False, True)


def test_another_object_is_refused() -> None:
    with pytest.raises(EasyV2VError) as raised:
        OpenAIAgents(object())
    assert raised.value.code == "EASYV2V_E104"


def test_adapters_import_nothing_until_used() -> None:
    code = ("import sys\n"
            "import easyv2v.brains.openai_agents, easyv2v.brains.pydantic_ai, easyv2v.brains.langgraph\n"
            "loaded = {name.split('.')[0] for name in sys.modules}\n"
            "print(sorted(loaded & {'agents', 'openai', 'pydantic_ai', 'pydantic', 'langchain', 'langchain_core', "
            "'langgraph'}))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


def test_shared_helpers_import_without_any_framework() -> None:
    code = ("import sys\n"
            "blocked = ('agents', 'pydantic_ai', 'langgraph', 'langchain', 'langchain_core')\n"
            "sys.modules.update(dict.fromkeys(blocked))\n"          # None: importing it raises ImportError
            "import easyv2v.brains._shared\n"
            "print(sorted(name for name in sys.modules if name.startswith('easyv2v.brains.')))")
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert "easyv2v.brains._shared" in loaded
    assert not any(name in loaded for name in ("openai_agents", "pydantic_ai", "langgraph"))
