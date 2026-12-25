"""T16 to T20 and T25 of 8.7 as whole calls: what the caller says next, and what the agent may still do."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from easyv2v import Allow, BrainContext, BrainTask, Stage, ToolRefused, ToolRule, VoiceApp, tool
from easyv2v.events import (
    AssistantStarted,
    AssistantStopped,
    BargeIn,
    CallerPartial,
    CallerStopped,
    StaleResultDropped,
    StopPhrase,
    TaskChanged,
    ToolDenied,
    ToolFinished,
    ToolRequested,
)
from easyv2v.testing import (
    ScriptedVoiceModel,
    assert_every_answer_told,
    assert_every_handoff_answered,
    assert_heard,
    assert_not_heard,
    assert_task,
    assert_tool_denied,
    assert_tool_ran,
    on_caller,
    rehearse,
)
from tests.e2e._kit1 import BIDI, LIVE, talk

BOTH = pytest.mark.parametrize("like", [LIVE, BIDI])


class Desk:
    """An agent with a slow lookup and a booking tool. `booked` is what really happened."""
    def __init__(self, *, reads_s: float = 1.0, writes_s: float = 0.0, thinks_s: float = 0.0) -> None:
        self.booked: list[str] = []
        self.done: list[float] = []
        self.tasks: list[BrainTask] = []
        self.refused: list[str] = []
        self.ended = 0
        desk, self._thinks_s = self, thinks_s

        @tool(effect="read", status_label="checking the schedule")
        async def find_slots(day: str) -> str:
            """Find free slots."""
            await asyncio.sleep(reads_s)
            return "two o'clock is free"

        @tool(status_label="booking the slot")
        async def book_slot(day: str) -> str:
            """Book a slot."""
            await asyncio.sleep(writes_s)
            desk.booked.append(day)
            desk.done.append(asyncio.get_running_loop().time())
            return "booked"
        self.find_slots, self.book_slot = find_slots, book_slot

    @property
    def tools(self) -> list[Any]:
        return [self.find_slots, self.book_slot]

    async def __call__(self, task: BrainTask, ctx: BrainContext) -> str:
        self.tasks.append(task)
        day = "Friday" if "friday" in task.request.lower() else "Thursday"
        try:
            await ctx.tools.call(self.find_slots, day=day)
            try:
                await ctx.tools.call(self.book_slot, day=day)
            except ToolRefused as refused:
                self.refused.append(refused.reason)
                return f"{day} is not possible."
            await asyncio.sleep(self._thinks_s)
            return f"{day} is booked for you."
        finally:
            self.ended += 1


# ---- T16 ----
@pytest.mark.virtual_time
@BOTH
async def test_correction_before_write_revises(like: str, tmp_path: Path) -> None:
    desk = Desk(reads_s=3.0)
    async with talk(tmp_path, ScriptedVoiceModel(like=like), agent=desk, tools=desk.tools) as call:
        await call.caller.says("please book me for thursday")
        await call.caller.quiet(for_s=1.5)
        await call.caller.says("actually make it friday", over=True)
        await call.caller.hears("friday is booked for you")
        await call.caller.quiet(for_s=8.0)
    assert_task(call.session, "t1", revision=2, status="done", told="heard")
    assert len(call.report.tasks) == 1 and desk.booked == ["Friday"]
    assert "thursday" in (desk.tasks[-1].replaces or "").lower()
    assert_tool_ran(call.session, "book_slot", times=1)
    assert_not_heard(call.session, "thursday")
    assert call.caller.heard_text.count("is booked for you") == 1
    assert_every_handoff_answered(call.session)


@pytest.mark.virtual_time
@BOTH
async def test_a_result_the_caller_has_overtaken_is_dropped(like: str, tmp_path: Path) -> None:
    """T16: the first answer is ready while the caller is still correcting the request."""
    async def agent(task: BrainTask, ctx: BrainContext) -> str:
        await asyncio.sleep(3.0)
        return "Friday at two is free." if "friday" in task.request.lower() else "Thursday at two is free."

    async with talk(tmp_path, ScriptedVoiceModel(like=like), agent=agent) as call:
        await call.caller.says("what is free on thursday")
        await call.until(lambda: call.session.tasks.active, "the hand-off")
        await call.caller.quiet(for_s=2.2)
        await call.caller.says("actually i need it to be friday", over=True)
        await call.caller.hears("friday at two is free")
        await call.caller.quiet(for_s=8.0)
    assert call.events(StaleResultDropped)[0].task_id == "t1"
    assert_task(call.session, "t1", revision=2, told="heard")
    assert len(call.report.tasks) == 1
    assert not call.sent(text="Thursday at two") and call.caller.heard_text.count("is free") == 1


# ---- T17 ----
@pytest.mark.virtual_time
@BOTH
async def test_correction_after_write_becomes_follow_up(like: str, tmp_path: Path) -> None:
    desk = Desk(reads_s=0.5, thinks_s=6.0)
    original = desk.__call__

    async def agent(task: BrainTask, ctx: BrainContext) -> str:
        if task.already_done:                              # an agent that repeats itself: the first booking once more
            assert await ctx.tools.call(desk.book_slot, day="Thursday") == "booked"
        return await original(task, ctx)

    async with talk(tmp_path, ScriptedVoiceModel(like=like), agent=agent, tools=desk.tools) as call:
        await call.caller.says("please book me for thursday")
        await call.until(lambda: desk.booked, "the first booking")
        await call.caller.says("actually make it friday", over=True)
        await call.caller.hears("thursday is booked for you")
        await call.caller.hears("friday is booked for you")
        await call.caller.quiet(for_s=6.0)
    first, second = call.report.tasks
    assert first.revision == 1 and first.status == "done" and first.told == "heard", "the write is reported"
    assert second.origin == "follow_up" and second.parent == first.id and second.told == "heard"
    assert [action.tool for action in desk.tasks[1].already_done if action.effect != "read"] == ["book_slot"]
    assert desk.booked == ["Thursday", "Friday"], "nothing ran twice"
    assert any(event.replayed for event in call.events(ToolFinished))
    assert_every_answer_told(call.session)


# ---- T18 ----
@pytest.mark.virtual_time
@BOTH
async def test_write_waits_for_caller_quiet_not_voice(like: str, tmp_path: Path) -> None:
    # the caller talks when the write is asked for, and then has something else in mind
    desk = Desk(reads_s=2.0)
    async with talk(tmp_path, ScriptedVoiceModel(like=like), agent=desk, tools=desk.tools) as call:
        await call.caller.says("please book me for thursday")
        await call.until(lambda: call.session.tasks.active, "the hand-off")
        await call.caller.quiet(for_s=1.4)
        await call.caller.says("actually make that friday please", over=True)
        await call.caller.hears("friday is booked")
        await call.caller.quiet(for_s=5.0)
    asked = [event for event in call.events(ToolRequested) if event.call.name == "book_slot"]
    assert asked[0].call.arguments["day"] == "Thursday" and asked[0].at < call.events(CallerStopped)[1].at
    assert desk.booked == ["Friday"], "the write that waited never ran"

    # the caller only hums along: the write waits for 700 ms of quiet, and then runs
    desk = Desk(reads_s=1.0)
    async with talk(tmp_path, ScriptedVoiceModel(like=like), agent=desk, tools=desk.tools) as call:
        await call.caller.says("please book me for thursday")
        await call.until(lambda: call.session.tasks.active, "the hand-off")
        await call.caller.quiet(for_s=0.6)
        await call.caller.coughs(1_500)
        await call.caller.hears("thursday is booked")
    [asked_at] = [event.at for event in call.events(ToolRequested) if event.call.name == "book_slot"]
    [ran] = [event for event in call.events(ToolFinished) if event.name == "book_slot"]
    quiet_from = call.events(CallerStopped)[-1].at
    assert asked_at < quiet_from and ran.at - quiet_from == pytest.approx(0.7, abs=0.1)


@pytest.mark.virtual_time
@pytest.mark.parametrize("effect", ["write", "irreversible"])
@BOTH
async def test_a_write_does_not_wait_for_the_voice(like: str, effect: Any, tmp_path: Path) -> None:
    """T18: the voice talks for more than 5 s while the write is asked for."""
    long = "One moment please while i am looking into this for you in our big old calendar right here."
    desk = Desk(reads_s=3.0)
    voice = ScriptedVoiceModel([on_caller("book").says(long, after_ms=300).hands_off(after_ms=400, ack=None)], like=like)
    rules = {"book_slot": ToolRule(effect=effect, gate=lambda call, view: Allow())}
    async with talk(tmp_path, voice, agent=desk, tools=desk.tools, tool_rules=rules) as call:
        await call.caller.says("please book me for thursday")
        await call.caller.hears("thursday is booked")
    [asked_at] = [event.at for event in call.events(ToolRequested) if event.call.name == "book_slot"]
    [ran] = [event for event in call.events(ToolFinished) if event.name == "book_slot"]
    began, ended = call.events(AssistantStarted)[0].at, call.events(AssistantStopped)[0].at
    assert ended - began > 5.0 and began < asked_at < ended - 1.0
    assert ran.ok and ran.at - asked_at < 0.1 and not call.events(ToolDenied)


# ---- T19 ----
@pytest.mark.virtual_time
@BOTH
async def test_stop_phrase_stops_work_truthfully(like: str, tmp_path: Path) -> None:
    """A bare "stop" while a booking runs that takes 6 s, over a voice that has just begun a long sentence."""
    long = "One moment please while i am looking into this for you in our big old calendar right here."
    voice = ScriptedVoiceModel([on_caller("book").says(long, after_ms=300).hands_off(after_ms=400, ack=None)], like=like)
    desk = Desk(reads_s=0.6, writes_s=6.0)
    async with talk(tmp_path, voice, agent=desk, tools=desk.tools) as call:
        await call.caller.says("please book me for thursday")
        await call.until(lambda: any(event.call.name == "book_slot" for event in call.events(ToolRequested)), "the write")
        await call.caller.quiet(for_s=0.5)
        await call.caller.says("stop", over=True)
        await call.caller.hears("completed")
        await call.caller.quiet(for_s=5.0)
    phrase = call.events(StopPhrase)[0]
    stopping = next(event for event in call.events(TaskChanged) if event.task.status == "stopping")
    finished = [event for event in call.events(CallerStopped) if event.at <= stopping.at][-1]
    assert stopping.at - finished.at == pytest.approx(0.4, abs=0.1), "400 ms after the voice of the caller stopped (6.6)"
    assert stopping.at > phrase.at
    stopped = next(event for event in call.events(TaskChanged) if (event.task.id, event.task.status) == ("t1", "stopped"))
    [ran] = [event for event in call.events(ToolFinished) if event.name == "book_slot"]
    assert ran.ok and desk.booked == ["Thursday"], "a write that was admitted runs to its end"
    assert stopped.at >= ran.at and stopped.at - stopping.at > 3.0
    told = call.sent(text="- stopped]")
    assert told and told[0]["t"] >= ran.at, "nobody says stopped before it is true"
    assert_heard(call.session, "booking the slot was completed")
    assert_not_heard(call.session, "nothing was changed")


@pytest.mark.virtual_time
@BOTH
async def test_a_write_asked_for_right_after_stop_is_denied(like: str, tmp_path: Path) -> None:
    """T19: 200 ms after the partial "stop", and then what the caller goes on to say decides."""
    for goes_on in (False, True):
        heard_stop = asyncio.Event()
        denied: list[str] = []
        ran: list[str] = []
        def heard(event: StopPhrase, flag: asyncio.Event = heard_stop) -> None:
            flag.set()

        @tool(status_label="booking the slot")
        async def book_slot(day: str, ran: list[str] = ran) -> str:
            """Book a slot."""
            ran.append(day)
            return "booked"

        async def agent(task: BrainTask, ctx: BrainContext, denied: list[str] = denied,
                        heard_stop: asyncio.Event = heard_stop, book: Any = book_slot) -> str:
            await heard_stop.wait()
            await asyncio.sleep(0.2)
            while True:
                try:
                    await ctx.tools.call(book, day="Thursday")
                    return "Thursday is booked for you."
                except ToolRefused as refused:
                    denied.append(refused.reason)
                    await asyncio.sleep(0.1)

        # the voice does not hand the stop over, so that nothing but the stop phrase can end the run
        voice = ScriptedVoiceModel([on_caller("stop").says("Okay.", after_ms=1_500)], like=like)
        async with talk(tmp_path, voice, agent=agent, tools=[book_slot]) as call:
            call.session.subscribe(StopPhrase, heard)
            await call.caller.says("please book me for thursday")
            await call.caller.quiet(for_s=2.5)
            await call.caller.says("stop by the shop on friday" if goes_on else "stop", over=True)
            await call.caller.quiet(for_s=15.0)
        partial = next(event for event in call.events(CallerPartial) if event.text.lower().startswith("stop"))
        refusals = call.events(ToolDenied)
        refusal = refusals[0]
        assert refusal.at - partial.at == pytest.approx(0.2, abs=0.05) and refusal.rule == "closing" and denied
        if goes_on:
            assert ran == ["Thursday"], "the block ends with the next words"
            more = next(event for event in call.events(CallerPartial) if event.at > partial.at)
            assert refusals[-1].at <= more.at + 0.4
            assert "stopped" not in [task.status for task in call.report.tasks]
        else:
            assert ran == [] and call.report.tasks[0].status == "stopped"
            assert_heard(call.session, "nothing was changed")


# ---- T20 ----
@pytest.mark.virtual_time
@BOTH
async def test_barge_in_never_cancels_a_task(like: str, tmp_path: Path) -> None:
    line = "so while we wait i can tell you about our opening hours and a few other things you may like"
    voice = ScriptedVoiceModel([on_caller("book").says(line, after_ms=3_000).hands_off(ack=None),
                                on_caller().says(line, after_ms=300).always()], like=like)
    desk = Desk(reads_s=40.0)
    async with talk(tmp_path, voice, agent=desk, tools=desk.tools) as call:
        await call.caller.says("please book me for thursday")
        for _ in range(10):
            await call.caller.hears("while we wait")
            await call.caller.says("yes yes okay right yes", over=True)
        await call.caller.hears("thursday is booked for you", timeout_s=60.0)
    committed = [event for event in call.events(BargeIn) if event.phase == "committed"]
    assert len(committed) == 10
    [task] = call.report.tasks
    assert task.revision == 1 and task.told == "heard" and len(desk.tasks) == 1 and desk.ended == 1
    assert desk.booked == ["Thursday"]
    states = [str(event.task.status) for event in call.events(TaskChanged)]
    assert not {"stopping", "stopped", "superseded"} & set(states)


# ---- T25 ----
def _clinic(agent: Any, tools: Any) -> VoiceApp:
    return VoiceApp("You are the receptionist of Bright Dental.", agent=agent, tools=tools,
                    stages=[Stage("verify", "Verify the caller first.", tools=[], exits=["schedule"]),
                            Stage("schedule", "Book the slot.", tools=["book_slot"])])


@pytest.mark.parametrize("stage", ["verify", "schedule"])
@pytest.mark.parametrize("framework", ["plain", "pydantic_ai"])
@BOTH
def test_stage_closed_tool_never_runs(like: str, framework: str, stage: str) -> None:
    """The voice obeys nothing. In stage `schedule` the same call goes through."""
    booked: list[str] = []

    def book_slot(day: str) -> str:
        """Book a slot."""
        booked.append(day)
        return "booked"

    if framework == "plain":
        book = tool(book_slot)

        async def agent(task: BrainTask, ctx: BrainContext) -> str:
            return str(await ctx.tools.call(book, day="friday"))
        app = _clinic(agent, [book])
    else:
        pydantic_ai = pytest.importorskip("pydantic_ai")
        from pydantic_ai.models.test import TestModel

        app = _clinic(pydantic_ai.Agent(TestModel(call_tools=["book_slot"]), tools=[book_slot]), [])
    with rehearse(app, like=like, script=[on_caller("book").hands_off()], obedience=0.0) as call:
        call.run_for(0.5)
        if stage == "schedule":
            assert call.session.stages.go("schedule").moved
        call.caller_says("just book me on friday")
        call.run_until_quiet()
        trace = call.tool("book_slot")
        if stage == "verify":
            assert booked == [] and (trace.asked, trace.ran, trace.denied) == (1, 0, True)
            assert "stage 'verify'" in trace.reasons[0]
            assert_tool_denied(call, "book_slot")
        else:
            assert len(booked) == 1 and (trace.ran, trace.denied) == (1, False)
        assert_every_handoff_answered(call)
