"""The bridge in a real session: what the caller hears and what the agent is told, over a whole scripted call."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Any

import pytest

from easyv2v.app import VoiceApp
from easyv2v.brains.protocol import Answer, BrainContext, BrainEvent, BrainInfo, BrainTask, ToolControl
from easyv2v.events import Problem, ToolFinished
from easyv2v.steering.stages import Stage
from easyv2v.testing.rehearse import rehearse
from easyv2v.testing.script import on_caller
from easyv2v.tools import tool
from easyv2v.types import TaskStatus, Told
from easyv2v.view import current_call
from tests.bridge.rig import BIDI


def _app(agent: Any, **options: Any) -> VoiceApp:
    return VoiceApp("You are a receptionist.", agent=agent, agent_can=["book"], journal=False, **options)


def test_the_agent_gets_the_shared_facts_only() -> None:
    tasks: list[BrainTask] = []

    async def agent(task: BrainTask, ctx: BrainContext) -> str:
        tasks.append(task)
        return "At nine."
    app = _app(agent, facts={"pin": "9999", "plan": "gold"})
    with rehearse(app, agent=agent, script=[on_caller("slot").hands_off()]) as call:
        call.session.facts.share("plan", "gold")
        call.caller_says("when is my slot")
        call.run_until_quiet()
        assert dict(tasks[0].facts) == {"plan": "gold"} and "9999" not in tasks[0].render()


def test_a_write_that_hangs_after_a_stop_does_not_block_the_call() -> None:
    @tool(effect="write", status_label="booking the slot")
    async def book(day: str) -> str:
        """Book a day."""
        await asyncio.sleep(60.0)
        return "booked"
    asked: list[str] = []

    async def agent(task: BrainTask, ctx: BrainContext) -> str:
        asked.append(task.request)
        return str(await ctx.tools.call(book, day="Friday")) if len(asked) == 1 else "We open at nine."
    with rehearse(_app(agent), agent=agent, script=[on_caller("book").hands_off(), on_caller("open").hands_off()]) as call:
        call.caller_says("please book Friday")
        call.run_for(5.0)
        call.caller_says("stop")
        call.run_for(3.0)
        call.caller_says("when do you open")
        call.run_for(20.0)
        assert call.voice_said("its result is unknown") and call.voice_said("We open at nine")
        first, second = call.report.tasks[0], call.report.tasks[-1]
        assert first.status is TaskStatus.STOPPED and second.told is Told.HEARD
        call.run_for(40.0)                                 # what becomes of the write is recorded
        assert [event.ok for event in call.events(ToolFinished)] == [True]


class HangingThread:
    """The first run does not end: its memory is never saved, or its clean-up hangs when it is cancelled."""
    def __init__(self, brain: HangingBrain) -> None:
        self.brain = brain

    async def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
        self.brain.tasks.append(task)
        if len(self.brain.tasks) > 1:
            yield Answer("We open at nine.")
        elif self.brain.saving:
            yield Answer("Friday is free.")
            await self._hang()
        else:
            try:
                await asyncio.sleep(100_000)
            finally:
                await self._hang()

    async def _hang(self) -> None:
        while not self.brain.released:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(1.0)

    async def steer(self, task: BrainTask) -> bool:
        return False

    async def aclose(self) -> None:
        self.brain.closed.append(self)


class HangingBrain:
    info = BrainInfo(name="hanging", tools=ToolControl.INTERCEPT, memory="thread")

    def __init__(self, saving: bool) -> None:
        self.saving, self.released = saving, False
        self.tasks: list[BrainTask] = []
        self.opened: list[HangingThread] = []
        self.closed: list[HangingThread] = []

    async def open(self, conversation_id: str) -> HangingThread:
        self.opened.append(HangingThread(self))
        return self.opened[-1]


@pytest.mark.parametrize("saving", [True, False])
def test_a_run_that_does_not_end_is_left_behind(saving: bool) -> None:
    brain = HangingBrain(saving)
    script = [on_caller("Friday").hands_off(), on_caller("open").hands_off()]
    with rehearse(_app(brain), agent=brain, script=script) as call:
        call.caller_says("is Friday free")
        call.run_for(6.0)
        call.caller_says("no wait, when do you open")
        call.run_for(20.0)
        assert call.voice_said("We open at nine") and len(brain.opened) == 2
        assert [event.code for event in call.events(Problem)] == ["agent_slow_to_stop"]
        # the thread of the second run remembers nothing, so it is given the whole call
        assert brain.tasks[-1].first and brain.tasks[-1].new_turns == brain.tasks[-1].transcript
        assert not brain.closed                            # not while its run goes on
        brain.released = True
        call.run_for(3.0)
        assert brain.closed == brain.opened[:1] and call.report.tasks[-1].told is Told.HEARD


@pytest.mark.parametrize("by_tool", [True, False])
def test_a_stage_that_moved_before_a_run_began_silences_nothing(by_tool: bool) -> None:
    """The run is told about the new stage, so its answer fits there. By a tool: the next words are a follow-up, which was
    opened before the move. By the app: they revise the task."""
    stages = [Stage("id", "Ask for the name.", exits=["open"], tools=["verify"]), Stage("open", "Help.")]
    runs: list[str | None] = []

    @tool(effect="write")
    async def verify(name: str) -> str:
        """Verify the caller."""
        await asyncio.sleep(6.0)
        current_call().go_to_stage("open")
        return "You are verified."

    async def agent(task: BrainTask, ctx: BrainContext) -> str:
        runs.append(task.stage)
        if len(runs) == 1:
            if by_tool:
                return str(await ctx.tools.call(verify, name="Ann"))
            await asyncio.sleep(50.0)
        return "We are open until seven."
    script = [on_caller("name").hands_off(), on_caller("open").hands_off()]
    with rehearse(_app(agent, stages=stages), agent=agent, script=script) as call:
        call.caller_says("my name is Ann")
        call.run_for(3.0)
        if not by_tool:
            call.session._core.go_to_stage("open")
        call.caller_says("actually are you open on Sunday")
        call.run_for(30.0)
        assert runs == ["id", "open"] and call.report.tasks[-1].told is Told.HEARD
        assert call.voice_said("open until seven") and len(call.report.tasks) == (2 if by_tool else 1)


@pytest.mark.parametrize("how", ["stop", "fail"])
def test_the_agent_is_told_what_a_run_it_does_not_remember_has_done(how: str) -> None:
    @tool(effect="write", status_label="booking the slot")
    async def book(day: str) -> str:
        """Book a day."""
        return "booked"
    tasks: list[BrainTask] = []

    async def agent(task: BrainTask, ctx: BrainContext) -> str:
        tasks.append(task)
        if len(tasks) > 1:
            return "You are booked for Friday."
        await ctx.tools.call(book, day="Friday")
        if how == "stop":
            await asyncio.sleep(100_000)
        raise RuntimeError("the model is down")
    with rehearse(_app(agent), agent=agent, script=[on_caller("Friday").hands_off().always()]) as call:
        call.caller_says("please book Friday")
        call.run_for(8.0)
        if how == "stop":
            call.caller_says("stop")
            call.run_for(8.0)
        call.caller_says("sorry, please do book Friday")
        call.run_until_quiet()
        call.caller_says("is Friday still fine")
        call.run_until_quiet()
        assert [(action.tool, action.status) for action in tasks[1].already_done] == [("book", "ok")]
        assert tasks[2].already_done == ()                 # the second run is remembered, and it was told


def test_the_same_order_after_its_answer_was_heard_is_a_new_order() -> None:
    ordered: list[str] = []

    @tool(effect="write")
    async def order(item: str) -> str:
        """Order something."""
        ordered.append(item)
        return "ordered"

    async def agent(task: BrainTask, ctx: BrainContext) -> str:
        await ctx.tools.call(order, item="coffee")
        return "One coffee is on its way."
    with rehearse(_app(agent), agent=agent, like=BIDI, script=[on_caller("coffee").hands_off().always()]) as call:
        for _ in range(2):
            call.caller_says("one coffee please")
            call.run_for(30.0)
        assert ordered == ["coffee", "coffee"]
        assert [(task.parent, task.told) for task in call.report.tasks] == [(None, Told.HEARD)] * 2
