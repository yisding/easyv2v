"""What every agent adapter must do, run against a FakeBrainContext.

`script` is what the subject's test model does, as steps of easyv2v.testing.brain: `Call` = the model asks for that tool,
a str = its final text, `Ask` = the agent asks the caller itself, `Wait` = it takes that long. One item ends each run (a
str). A subject may use the items up over several runs, or start a task's part again when the task runs again: no test
depends on which. After a refusal or an error of a tool, the model goes on with the next step.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import pytest

from easyv2v.brains.protocol import Answer, Progress, Question, Reply, ToolControl
from easyv2v.testing.brain import Ask, Call
from easyv2v.tools import Allow, Deny, Replayed
from tests.contract import base
from tests.support.brain import FakeBrainContext, FakeToolGateway
from tests.support.build import make_brain_task, make_tool

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain, BrainTask, BrainThread
    from easyv2v.tools import ToolSpec

TEXT = {"type": "string"}


class Desk:
    """Two tools with countable side effects. `hold` makes book() wait in the middle of its body."""
    def __init__(self) -> None:
        self.started: list[str] = []
        self.booked: list[str] = []
        self.looked_up = 0
        self.hold: asyncio.Event | None = None
        self.entered = asyncio.Event()
        self.tools = [make_tool("book", self._book, properties={"day": TEXT}, description="Book a day."),
                      make_tool("look_up", self._look_up, properties={"day": TEXT}, effect="read")]

    async def _book(self, day: str) -> str:
        self.started.append(day)
        self.entered.set()
        if self.hold is not None:
            await self.hold.wait()
        self.booked.append(day)
        return f"booked {day}"

    async def _look_up(self, day: str) -> str:
        self.looked_up += 1
        return f"{day} is free"


async def run(thread: BrainThread, task: BrainTask, ctx: FakeBrainContext) -> Answer:
    """One run to its end. Checks what holds for every run: Progress, then exactly one Answer, last."""
    events = [event async for event in thread.run(task, ctx)]
    assert [type(event) for event in events[:-1]] == [Progress] * (len(events) - 1)
    assert isinstance(events[-1], Answer)
    return events[-1]


def context(desk: Desk, *, replies: Sequence[Reply | str] = (), **gateway: Any) -> FakeBrainContext:
    return FakeBrainContext(replies=replies, tools=FakeToolGateway(
        tools=desk.tools, effects={"look_up": "read"}, **gateway))


@pytest.mark.usefixtures("stand_ins")
class BrainContract(base.BrainContract):
    def seen_by_model(self) -> Sequence[str] | None:
        """The text of every message in the newest request to the subject's test model. None: it cannot be read."""
        return None

    async def start(self, desk: Desk, *script: Any, needs_approval: Sequence[str] = ()) -> tuple[Brain, BrainThread]:
        tools: list[ToolSpec] = desk.tools
        brain = self.make_brain(tools, needs_approval=needs_approval, script=script)
        return brain, await brain.open("c1")

    async def test_exactly_one_answer(self) -> None:
        desk = Desk()
        _, thread = await self.start(desk, Call("look_up", day="Friday"), "Friday is free.")
        answer = await run(thread, make_brain_task(), context(desk))
        assert (answer.text, answer.status, desk.looked_up) == ("Friday is free.", "done", 1)
        await thread.aclose()

    async def test_stage_closed_tool_never_runs(self) -> None:
        desk = Desk()
        brain, thread = await self.start(desk, Call("book", day="Friday"), "Not yet.")
        ctx = context(desk, not_now={"book": "book is not available in stage 'verify'."})
        answer = await run(thread, make_brain_task(), ctx)
        assert desk.started == []
        assert ctx.tools.admitted == {}
        if brain.info.tools is ToolControl.INTERCEPT:      # the agent sees the refusal and can explain it
            assert answer.text == "Not yet."

    async def test_stage_closed_tool_with_framework_approval_not_asked(self) -> None:
        desk = Desk()
        _, thread = await self.start(desk, Call("book", day="Friday"), "Not yet.", needs_approval=["book"])
        ctx = context(desk, replies=["yes", "yes"], not_now={"book": "book is not available in stage 'verify'."})
        await run(thread, make_brain_task(), ctx)
        assert (ctx.asked, desk.started) == ([], [])

    async def test_replayed_key_runs_once(self) -> None:
        desk = Desk()
        _, thread = await self.start(desk, Call("book", day="Friday"), Call("book", day="Friday"), "Booked.")
        ctx = context(desk, rulings={"book": [Allow(), Replayed("booked Friday")]})
        answer = await run(thread, make_brain_task(), ctx)
        assert (desk.booked, answer.status) == (["Friday"], "done")

    async def test_memory_across_tasks(self) -> None:
        desk = Desk()
        brain, thread = await self.start(desk, "Your name is noted.", "It is Maria.")
        ctx = context(desk)
        await run(thread, make_brain_task("remember that I am Maria"), ctx)
        answer = await run(thread, make_brain_task("what is my name", id="t2", first=False), ctx)
        assert answer.text == "It is Maria."
        if brain.info.memory == "none":
            pytest.skip("this agent says that it keeps no memory")
        seen = self.seen_by_model()
        if seen is None:
            pytest.skip("this subject cannot show what its model was sent")
        for said in ("remember that I am Maria", "Your name is noted.", "what is my name"):
            assert sum(said in message for message in seen) == 1

    async def test_cancel_mid_tool_then_run_again_every_adapter(self) -> None:
        desk = Desk()
        desk.hold = asyncio.Event()
        _, thread = await self.start(desk, Call("book", day="Friday"), "First.", "Second.")
        ctx = context(desk)
        first = asyncio.ensure_future(run(thread, make_brain_task("book Friday"), ctx))
        await desk.entered.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert ctx.memory == {}
        desk.hold.set()
        await ctx.tools.drain()
        answer = await run(thread, make_brain_task("book Thursday", revision=2, first=False), ctx)
        assert answer.status == "done"
        seen = self.seen_by_model()
        if seen is not None:                               # neither an orphan message nor a call without a result
            assert not any("book Friday" in message for message in seen)
            assert sum("book Thursday" in message for message in seen) == 1

    async def test_write_survives_cancel_of_its_run(self) -> None:
        desk = Desk()
        desk.hold = asyncio.Event()
        brain, thread = await self.start(desk, Call("book", day="Friday"), "Booked.")
        if brain.info.tools is not ToolControl.INTERCEPT:
            assert not brain.info.shields_writes
            pytest.skip("this adapter says that it cannot shield writes")
        assert brain.info.shields_writes
        ctx = context(desk)
        working = asyncio.ensure_future(run(thread, make_brain_task(), ctx))
        await desk.entered.wait()
        working.cancel()
        with pytest.raises(asyncio.CancelledError):
            await working
        assert desk.booked == []                           # the run has ended, the write has not
        desk.hold.set()
        await ctx.tools.drain()
        assert (desk.started, desk.booked) == (["Friday"], ["Friday"])
        assert [ok for ok, _ in ctx.tools.outcomes.values()] == [True]

    async def test_ask_yes_no_timeout_and_hang_up(self) -> None:
        for reply in (Reply("yes", "yes"), Reply("no", "no"), Reply("timeout"), Reply("closed")):
            desk = Desk()
            brain, thread = await self.start(desk, Ask(Question("Shall I book Friday?")), Call("book", day="Friday"), "Done.")
            if brain.info.asks:                            # its framework asks, see the next test
                desk = Desk()
                brain, thread = await self.start(desk, Call("book", day="Friday"), "Done.", needs_approval=["book"])
            ctx = context(desk, replies=[reply])
            await run(thread, make_brain_task(), ctx)
            assert len(ctx.asked) == 1, reply
            assert desk.booked == (["Friday"] if reply.approved else []), reply

    async def test_native_approval_names_the_tool_and_is_gated_again(self) -> None:
        desk = Desk()
        brain, thread = await self.start(desk, Call("book", day="Friday"), "Done.", needs_approval=["book"])
        if not brain.info.asks:
            pytest.skip("this agent has no approval pauses of its own")
        assert "book" in brain.info.needs_approval
        ctx = context(desk, replies=["yes"], rulings={"book": Deny("the stage moved while the caller was asked.")})
        await run(thread, make_brain_task(), ctx)
        (_, tool, arguments, _), = ctx.asked
        assert (tool, arguments) == ("book", {"day": "Friday"})
        assert ("admit", "book") in ctx.tools.log          # the approval does not replace the gate
        assert desk.started == []

    async def test_plain_string_question_arms_recovery(self) -> None:
        desk = Desk()
        _, thread = await self.start(desk, "Friday is free. Shall I book it?")
        answer = await run(thread, make_brain_task(), context(desk))
        assert (answer.status, answer.next) == ("needs_input", "Shall I book it?")
        assert answer.text == "Friday is free. Shall I book it?"

    async def test_info_equals_observed_behaviour(self) -> None:
        desk = Desk()
        brain, thread = await self.start(desk, Call("book", day="Friday"), "I could not book it.")
        info = brain.info
        assert info.name
        assert info.tools is not ToolControl.NONE
        if info.tool_list is not None:
            assert {name for name, _ in info.tool_list} == {"book", "look_up"}
        if not info.steer:
            assert await thread.steer(make_brain_task(revision=2)) is False
        ctx = context(desk, rulings={"book": Deny("DENIED: no.")})
        answer = await run(thread, make_brain_task(), ctx)
        assert desk.started == []
        assert (answer.text == "I could not book it.") is (info.tools is ToolControl.INTERCEPT)
