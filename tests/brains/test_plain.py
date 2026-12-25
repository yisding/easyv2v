"""Callables as agents, the tool loop and ScriptedBrain."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Sequence
from typing import TYPE_CHECKING, Any

import pytest

from easyv2v.brains.detect import detect, stateless
from easyv2v.brains.plain import ChatReply, ChatToolCall, PlainBrain, text_answer, tool_loop
from easyv2v.brains.protocol import Answer, BrainContext, BrainTask, Progress, Question
from easyv2v.errors import EasyV2VError
from easyv2v.testing.brain import Ask, Call, ScriptedBrain, Wait
from easyv2v.tools import Allow, Deny, ToolRefused, ToolSpec, tool
from tests.contract.brain_contract import BrainContract, Desk, context, run
from tests.support.brain import FakeBrainContext
from tests.support.build import assistant, caller, make_brain_task

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain

pytestmark = pytest.mark.usefixtures("stand_ins")


# ---- the contract ----------------------------------------------------------------------------------------
class Parts:
    """A script used by an agent that is a function: one part per run, the last one again and again."""
    def __init__(self, script: Sequence[Any]) -> None:
        self.parts: list[list[Any]] = [[]]
        for step in script:
            self.parts[-1].append(step)
            if isinstance(step, str):
                self.parts.append([])

    def next(self) -> list[Any]:
        return self.parts.pop(0)


async def act(step: Any, ctx: BrainContext, tools: Sequence[ToolSpec]) -> str | None:
    """One step as a hand-written agent would do it. Returns the text that ends the run."""
    if isinstance(step, Call):
        try:
            await ctx.tools.call(next(spec for spec in tools if spec.name == step.tool), **step.arguments)
        except ToolRefused:
            return None
    elif isinstance(step, Ask):
        return None if (await ctx.ask(step.question)).approved else "Then I will not."
    return step if isinstance(step, str) else None


class TestAsyncFunction(BrainContract):
    def make_brain(self, tools: Sequence[ToolSpec], *, needs_approval: Sequence[str] = (),
                   script: Sequence[Any] = ()) -> Brain:
        parts = Parts(script)

        async def agent(task: BrainTask, ctx: BrainContext) -> str:
            for step in parts.next():
                if (said := await act(step, ctx, tools)) is not None:
                    return said
            return ""
        return detect(agent)


class TestAsyncGenerator(BrainContract):
    def make_brain(self, tools: Sequence[ToolSpec], *, needs_approval: Sequence[str] = (),
                   script: Sequence[Any] = ()) -> Brain:
        parts = Parts(script)

        async def agent(task: BrainTask, ctx: BrainContext) -> AsyncIterator[Any]:
            for step in parts.next():
                yield Progress("working")
                if (said := await act(step, ctx, tools)) is not None:
                    yield said
                    return
        return detect(agent)


class TestSyncFunction(BrainContract):
    def make_brain(self, tools: Sequence[ToolSpec], *, needs_approval: Sequence[str] = (),
                   script: Sequence[Any] = ()) -> Brain:
        parts = Parts(script)

        def agent(task: BrainTask, ctx: BrainContext) -> str:
            loop = loops[0]                                # a worker thread reaches the gateway through the loop
            for step in parts.next():
                said = asyncio.run_coroutine_threadsafe(act(step, ctx, tools), loop).result()
                if said is not None:
                    return said
            return ""
        loops = [asyncio.get_running_loop()]
        return detect(agent)


class TestToolLoop(BrainContract):
    def make_brain(self, tools: Sequence[ToolSpec], *, needs_approval: Sequence[str] = (),
                   script: Sequence[Any] = ()) -> Brain:
        if any(isinstance(step, Ask) for step in script):
            pytest.skip("a chat function has no way to ask the caller; confirm= does it")
        steps = iter(script)
        self.requests: list[list[dict[str, Any]]] = []

        async def chat(messages: list[dict[str, Any]], schemas: list[dict[str, Any]]) -> ChatReply:
            assert {schema["name"] for schema in schemas} == {spec.name for spec in tools}
            self.requests.append(messages)
            step = next(steps)
            if isinstance(step, Call):
                return ChatReply(calls=[ChatToolCall(f"call{len(self.requests)}", step.tool, step.arguments)])
            return ChatReply(step)
        return tool_loop(chat, tools=tools)

    def seen_by_model(self) -> Sequence[str]:
        return [message["content"] for message in self.requests[-1]]


class TestScriptedBrain(BrainContract):
    def make_brain(self, tools: Sequence[ToolSpec], *, needs_approval: Sequence[str] = (),
                   script: Sequence[Any] = ()) -> Brain:
        return ScriptedBrain(*script)


# ---- callables -------------------------------------------------------------------------------------------
async def answer_of(agent: Any, task: BrainTask | None = None, ctx: FakeBrainContext | None = None) -> Answer:
    return await run(await detect(agent).open("c1"), task or make_brain_task(), ctx or FakeBrainContext())


async def test_a_plain_first_parameter_gets_the_rendered_text() -> None:
    seen: list[object] = []
    task = make_brain_task("find my order")

    async def one(request: str) -> str:
        seen.append(request)
        return "Found."

    def two(request: str, ctx: BrainContext) -> str:
        seen.extend([request, ctx, threading.current_thread() is threading.main_thread()])
        return "Found."
    ctx = FakeBrainContext()
    assert (await answer_of(one, task, ctx)).text == "Found."
    assert (await answer_of(two, task, ctx)).text == "Found."
    assert seen == [task.render(), task.render(), ctx, False]


async def test_a_task_without_its_annotation_is_pointed_out() -> None:
    async def desk(task, ctx):  # type: ignore[no-untyped-def]
        return Answer(task.request)

    async def fine(request, ctx):  # type: ignore[no-untyped-def]
        return request.nonsense
    brain = detect(desk)
    note, = brain.info.notes
    assert note.startswith("W112: ")                       # a code of the registry, so check() shows it too
    thread = await brain.open("c1")
    with pytest.raises(TypeError, match="no attribute 'request'. desk gets the request as text: annotate"):
        await run(thread, make_brain_task(), FakeBrainContext())

    assert detect(fine).info.notes == ()
    with pytest.raises(AttributeError, match="nonsense"):
        await run(await detect(fine).open("c1"), make_brain_task(), FakeBrainContext())


async def test_an_optional_second_parameter_is_left_alone() -> None:
    seen: list[object] = []

    async def agent(request: str, temperature: float = 0.2) -> str:
        seen.append(temperature)
        return "ok"
    await answer_of(agent)
    assert seen == [0.2]


async def test_methods_and_callable_objects_are_agents() -> None:
    class Bot:
        async def reply(self, task: BrainTask) -> str:
            return f"method {task.id}"

        async def __call__(self, request: BrainTask, ctx: BrainContext) -> str:
            return f"object {request.id}"
    assert (await answer_of(Bot().reply)).text == "method t1"
    assert (await answer_of(Bot())).text == "object t1"


async def test_uncaught_tool_refused_becomes_failed_answer() -> None:
    desk = Desk()

    async def function(task: BrainTask, ctx: BrainContext) -> str:
        await ctx.tools.call(desk.tools[0], day="Friday")
        return "Booked."

    async def generator(task: BrainTask, ctx: BrainContext) -> AsyncIterator[Any]:
        yield Progress("booking")
        await ctx.tools.call(desk.tools[0], day="Friday")
        yield "Booked."
    for agent in (function, generator):
        answer = await answer_of(agent, ctx=context(desk, rulings={"book": Deny("DENIED: ask first.")}))
        assert (answer.text, answer.status) == ("DENIED: ask first.", "failed")
    assert desk.started == []


async def test_other_failures_reach_the_bridge() -> None:
    async def agent(request: str) -> str:
        raise ValueError("database down")
    with pytest.raises(ValueError, match="database down"):
        await answer_of(agent)


async def test_a_generator_ends_at_its_first_answer_and_is_closed() -> None:
    log: list[str] = []

    async def agent(request: str) -> AsyncIterator[Any]:
        try:
            yield Answer("first")
            log.append("went on")
        finally:
            log.append("closed")
    assert (await answer_of(agent)).text == "first"
    assert log == ["closed"]


async def test_text_in_pieces_is_one_answer() -> None:
    async def agent(request: str) -> AsyncIterator[Any]:
        for piece in ("Friday ", "is ", "free."):
            yield piece
    assert (await answer_of(agent)).text == "Friday is free."


def test_text_answer_statuses() -> None:
    kept = Answer("x", silent=True)
    assert text_answer(kept) is kept
    assert text_answer("NOTHING_TO_DO") == Answer("", status="nothing_to_do")
    assert text_answer("Booked.") == Answer("Booked.")
    assert text_answer(None).status == text_answer("  ").status == "failed"


async def test_a_windowed_callable_gets_the_last_turns_each_time() -> None:
    seen: list[BrainTask] = []

    async def agent(task: BrainTask) -> str:
        seen.append(task)
        return "ok"
    turns = (caller("one"), assistant("two"), caller("three"))
    task = make_brain_task(transcript=turns, new_turns=turns[2:], first=False)
    await run(await detect(agent).open("c1"), task, FakeBrainContext())
    await run(await stateless(agent, turns=2).open("c1"), task, FakeBrainContext())
    assert [item.new_turns for item in seen] == [turns[2:], turns[1:]]
    assert seen[1].first                                   # an agent without memory is told every time how to answer


# ---- tool_loop -------------------------------------------------------------------------------------------
async def test_tool_loop_feeds_results_refusals_and_errors_back() -> None:
    async def broken(day: str) -> str:
        """Always fails."""
        raise RuntimeError("no line")
    desk, requests = Desk(), list[list[dict[str, Any]]]()

    async def chat(messages: list[dict[str, Any]], schemas: list[dict[str, Any]]) -> ChatReply:
        requests.append(messages)
        if len(requests) > 1:
            return ChatReply("Sorry.")
        return ChatReply(calls=[ChatToolCall("a", "look_up", {"day": "Friday"}), ChatToolCall("b", "book", {"day": "Friday"}),
                                ChatToolCall("c", "broken", {"day": "x"}), ChatToolCall("d", "nothing", {})])
    brain = tool_loop(chat, tools=[*desk.tools, broken], instructions="Be brief.")
    answer = await run(await brain.open("c1"), make_brain_task(),
                       context(desk, rulings={"book": Deny("DENIED: not now."), "look_up": Allow()}))
    assert answer.text == "Sorry."
    assert requests[0][0] == {"role": "system", "content": "Be brief."}
    results = {item["tool_call_id"]: item["content"] for item in requests[1] if item["role"] == "tool"}
    assert results["a"] == "Friday is free"
    assert results["b"] == "DENIED: not now."
    assert "no line" in results["c"]
    assert "book, look_up, broken" in results["d"]


async def test_tool_loop_gives_up_after_max_steps_and_forgets_the_run() -> None:
    desk, asked = Desk(), list[int]()

    async def chat(messages: list[dict[str, Any]], schemas: list[dict[str, Any]]) -> ChatReply:
        asked.append(len(messages))
        return ChatReply(calls=[ChatToolCall(f"c{len(asked)}", "look_up", {"day": "Friday"})])
    ctx = context(desk)
    answer = await run(await tool_loop(chat, tools=desk.tools, max_steps=3).open("c1"), make_brain_task(), ctx)
    assert (answer.status, len(asked), ctx.memory) == ("failed", 3, {})
    with pytest.raises(EasyV2VError):
        tool_loop(chat, tools=[], max_steps=0)


async def test_tool_loop_window_is_bounded_and_a_stale_run_is_not_kept() -> None:
    sizes: list[int] = []

    async def chat(messages: list[dict[str, Any]], schemas: list[dict[str, Any]]) -> ChatReply:
        sizes.append(len(messages))
        return ChatReply("ok")
    ctx = FakeBrainContext()
    thread = await tool_loop(chat, tools=[]).open("c1")
    for number in range(20):
        await run(thread, make_brain_task(id=f"t{number}"), ctx)
    assert sizes[-1] == sizes[-2] == 12 * 2 + 1
    ctx.is_current = False
    before = ctx.memory["easyv2v.tool_loop"]
    await run(thread, make_brain_task(id="late"), ctx)
    assert ctx.memory["easyv2v.tool_loop"] == before


# ---- ScriptedBrain ---------------------------------------------------------------------------------------
async def test_scripted_parts_belong_to_tasks() -> None:
    brain = ScriptedBrain(Progress("looking"), "First.", "Second.")
    thread, ctx = await brain.open("c1"), FakeBrainContext()
    said = [(await run(thread, make_brain_task(id=id, revision=revision), ctx)).text
            for id, revision in (("t1", 1), ("t1", 2), ("t2", 1), ("t3", 1))]
    assert said == ["First.", "First.", "Second.", "Second."]
    assert [(task.id, task.revision) for task in brain.tasks] == [("t1", 1), ("t1", 2), ("t2", 1), ("t3", 1)]


async def test_scripted_refusal_is_the_answer_when_nothing_follows() -> None:
    desk = Desk()
    ctx = context(desk, rulings={"book": Deny("DENIED: no.")})
    thread = await ScriptedBrain(Call("book", day="Friday")).open("c1")
    assert await run(thread, make_brain_task(), ctx) == Answer("DENIED: no.", status="failed")


async def test_scripted_open_question_and_steer() -> None:
    brain = ScriptedBrain(Ask(Question("Which day?", kind="open")), "Noted.", steer=True)
    thread, ctx = await brain.open("c1"), FakeBrainContext(replies=["Friday"])
    assert (await run(thread, make_brain_task(), ctx)).text == "Noted."
    assert brain.info.steer
    assert await thread.steer(make_brain_task(revision=2))
    assert brain.tasks[-1].revision == 2


@pytest.mark.virtual_time
async def test_scripted_wait_and_slow_cancel() -> None:
    loop = asyncio.get_running_loop()
    thread = await ScriptedBrain(Wait(10.0), "Late.", cancel_ms=400).open("c1")
    working = asyncio.ensure_future(run(thread, make_brain_task(), FakeBrainContext()))
    await asyncio.sleep(1.0)
    began = loop.time()
    working.cancel()
    with pytest.raises(asyncio.CancelledError):
        await working
    assert loop.time() - began == pytest.approx(0.4)


def test_plain_brain_describes_itself() -> None:
    async def receptionist(request: str) -> str:
        return ""
    info = PlainBrain(receptionist).info
    assert (info.name, info.memory, info.steer, info.asks) == ("receptionist", "none", False, False)
    assert info.ungated and info.tool_list is None


def test_tool_loop_shows_its_specs() -> None:
    @tool(effect="read", when="they ask for a time")
    async def look_up(day: str) -> str:
        return day

    async def chat(messages: list[dict[str, Any]], schemas: list[dict[str, Any]]) -> ChatReply:
        return ChatReply("ok")
    for brain in (tool_loop(chat, tools=[look_up]), stateless(tool_loop(chat, tools=[look_up]))):
        (spec,) = getattr(brain, "tool_specs", ())
        assert (spec.name, spec.rule.effect, spec.rule.when) == ("look_up", "read", "they ask for a time")

    async def receptionist(request: str) -> str:
        return ""
    assert not hasattr(PlainBrain(receptionist), "tool_specs")
