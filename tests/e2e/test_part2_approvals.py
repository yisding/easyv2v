"""Spoken approvals: T27, T28, T29."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from easyv2v import Answer, Stage, tool
from easyv2v.events import (
    AssistantText,
    CallerPartial,
    HandoffAdopted,
    QuestionAnswered,
    QuestionAsked,
    ToolDenied,
    ToolFinished,
)
from easyv2v.testing import (
    Call as Use,
    Fault,
    ScriptedBrain,
    ScriptedVoiceModel,
    assert_every_handoff_answered,
    assert_tool_denied,
    assert_tool_ran,
    on_caller,
    on_tell,
)
from tests.e2e._kit2 import BIDI, LIVE, TURN_BASED, Call, calling

pytestmark = pytest.mark.virtual_time

QUESTION = "Shall I refund 49 dollars on order 42?"
REQUEST = "please refund my order"
Then = Callable[[Call], Awaitable[None]]


class Desk:
    """A tool that needs the caller's yes, and an agent that calls it."""
    def __init__(self) -> None:
        self.done: list[tuple[int, int]] = []

        @tool(effect="irreversible", confirm="Shall I refund {dollars} dollars on order {order}?", status_label="refunding")
        async def refund(order: int, dollars: int) -> str:
            """Refund an order."""
            self.done.append((order, dollars))
            return "refunded"

        self.refund = refund
        self.brain = ScriptedBrain(Use("refund", order=42, dollars=49), Answer("That request is closed."))


async def _heard(call: Call) -> None:
    """Until the last word of the question has been played."""
    await call.caller.hears("order 42")
    await call.caller.quiet(for_s=0.3)


@pytest.mark.parametrize("like", [LIVE, BIDI, TURN_BASED])
async def test_spoken_approval_cases(like: str, tmp_path: Path) -> None:
    """A yes 200 ms after the question's last word counts, although the question's transcript is not there yet."""
    desk = Desk()
    # The voice says "Let me check that." and then the question, whose transcript comes 1.2 s late.
    model = ScriptedVoiceModel(like=like, faults=[Fault("late_transcript", nth=2, ms=1_200)])
    async with calling(tmp_path, model, agent=desk.brain, tools=[desk.refund]) as call:
        await call.caller.says(REQUEST)
        await _heard(call)
        assert desk.done == []
        await call.caller.quiet(for_s=0.2)
        await call.caller.says("yes", over=True)
        await call.caller.hears("request is closed")
    yes = next(event.at for event in call.events(CallerPartial) if "yes" in event.text)
    asked = [event.at for event in call.events(AssistantText) if "42" in event.delta]
    assert asked and yes < asked[0], "the reply is known before the question's transcript is"
    assert desk.done == [(42, 49)] and [event.kind for event in call.events(QuestionAnswered)] == ["yes"]
    assert len(call.events(QuestionAsked)) == 1
    assert_tool_ran(call.session, "refund")
    assert_every_handoff_answered(call.session)


async def _yes_but(call: Call) -> None:
    await _heard(call)
    await call.caller.says("yes, but Thursday")
    await call.caller.quiet(for_s=4.0)


async def _what(call: Call) -> None:
    for _ in range(2):                                     # asked again once, then denied
        await _heard(call)
        await call.caller.says("what?")
    await call.caller.quiet(for_s=2.0)


async def _nothing(call: Call) -> None:
    await _heard(call)


async def _early_yes(call: Call) -> None:
    await call.until(lambda: call.events(QuestionAsked), "the question is open")
    await call.caller.says("yes", over=True)
    assert "refund 49" not in call.caller.heard_text, "too late: the question has been played"
    await _heard(call)


@pytest.mark.parametrize("like", [LIVE, BIDI])
@pytest.mark.parametrize("then", [_yes_but, _what, _nothing, _early_yes])
async def test_spoken_approval_cases_that_deny(like: str, then: Then, tmp_path: Path) -> None:
    desk, model = Desk(), ScriptedVoiceModel(like=like)
    async with calling(tmp_path, model, agent=desk.brain, tools=[desk.refund]) as call:
        await call.caller.says(REQUEST)
        await then(call)
        await call.until(lambda: call.events(ToolDenied) or call.events(QuestionAnswered), "a decision", limit_s=60)
        await call.caller.quiet(for_s=1.0)
        denied = call.events(ToolDenied, name="refund")
        if then is not _yes_but:                           # a changed mind may have revised the task by now
            assert denied and denied[0].rule in ("confirm", "timeout")
    assert desk.done == []
    assert all(event.kind != "yes" for event in call.events(QuestionAnswered))
    assert_tool_denied(call.session, "refund")
    assert_tool_ran(call.session, "refund", times=0)


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_spoken_approval_cases_hang_up(like: str, tmp_path: Path) -> None:
    desk, model = Desk(), ScriptedVoiceModel(like=like)
    async with calling(tmp_path, model, agent=desk.brain, tools=[desk.refund]) as call:
        await call.caller.says(REQUEST)
        await _heard(call)
        await call.caller.hangs_up()
        report = await call.session.wait_closed()
    assert report.reason == "caller_left" and desk.done == []
    assert_tool_denied(call.session, "refund")


@pytest.mark.parametrize("like", [LIVE, BIDI])
@pytest.mark.parametrize("voice, reply", [
    ("Shall I refund 49 dollars on order 42? Yes please.", ""),       # the voice answers its own question
    ("Shall I go ahead with the refund on order 42?", "yes"),         # and here it leaves the amount out
], ids=["own_yes", "no_amount"])
async def test_spoken_approval_cases_the_voice_spoils(like: str, voice: str, reply: str, tmp_path: Path) -> None:
    desk = Desk()
    model = ScriptedVoiceModel([on_tell("49 dollars").says(voice).always()], like=like)
    async with calling(tmp_path, model, agent=desk.brain, tools=[desk.refund]) as call:
        await call.caller.says(REQUEST)
        await _heard(call)
        if reply:
            await call.caller.quiet(for_s=0.2)
            await call.caller.says(reply, over=True)
        await call.until(lambda: call.events(ToolDenied, name="refund"), "the denial", limit_s=90)
    assert desk.done == [] and call.events(ToolDenied)[0].rule in ("confirm", "timeout")
    assert_tool_ran(call.session, "refund", times=0)


@pytest.mark.parametrize("like", [LIVE, BIDI, TURN_BASED])
async def test_yes_handoff_is_adopted_not_a_new_task(like: str, tmp_path: Path) -> None:
    desk = Desk()
    rules = [on_caller("refund").hands_off(), on_caller("yes").hands_off()]
    async with calling(tmp_path, ScriptedVoiceModel(rules, like=like), agent=desk.brain, tools=[desk.refund]) as call:
        await call.caller.says(REQUEST)
        await _heard(call)
        await call.caller.says("yes please")
        await call.caller.hears("request is closed")
        await call.caller.quiet(for_s=3.0)
    assert len(call.received("work_call")) == 2, "the voice handed the yes over"
    adopted = call.events(HandoffAdopted)
    assert [event.task_id for event in adopted] == ["t1"] and adopted[0].at > call.events(QuestionAsked)[0].at
    assert [task.id for task in call.report.tasks] == ["t1"] and call.report.tasks[0].revision == 1
    assert len(desk.brain.tasks) == 1 and desk.done == [(42, 49)]
    assert_every_handoff_answered(call.session)


@pytest.mark.parametrize("like", [LIVE, BIDI, TURN_BASED])
async def test_stage_moves_during_question_denies(like: str, tmp_path: Path) -> None:
    desk = Desk()
    stages = [Stage("open", "Help with refunds.", tools=["refund"], exits=["over"]), Stage("over", "Say goodbye.")]
    model = ScriptedVoiceModel(like=like)
    async with calling(tmp_path, model, agent=desk.brain, tools=[desk.refund], stages=stages) as call:
        await call.caller.says(REQUEST)
        await _heard(call)
        moved_at = call.now
        assert call.session.stages.go("over").moved
        await call.until(lambda: call.events(ToolDenied), "the denial", limit_s=1.0)
        await call.caller.says("yes please", over=True)
        await call.caller.quiet(for_s=6.0)
    denied = call.events(ToolDenied, name="refund")[0]
    assert denied.at - moved_at < 0.1 and "yes" not in [event.kind for event in call.events(QuestionAnswered)]
    assert desk.done == [] and not call.events(ToolFinished)


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_stage_moves_during_question_denies_as_does_a_revision(like: str, tmp_path: Path) -> None:
    """A changed request closes the open question: a later yes belongs to the question of the new revision."""
    desk = Desk()
    async with calling(tmp_path, ScriptedVoiceModel(like=like), agent=desk.brain, tools=[desk.refund]) as call:
        await call.caller.says(REQUEST)
        await _heard(call)
        await call.caller.says("actually, make it a store voucher instead")
        await call.until(lambda: call.events(QuestionAnswered), "the end of the question", limit_s=10.0)
        assert call.events(QuestionAnswered)[0].kind == "superseded" and desk.done == []
        await _heard(call)                                 # the new run asks for itself
        await call.caller.says("no")
        await call.caller.hears("request is closed")
    assert "voucher" in desk.brain.tasks[-1].request and desk.brain.tasks[-1].revision == 2
    assert [event.kind for event in call.events(QuestionAnswered)] == ["superseded", "no"]
    assert desk.done == [] and len([task for task in call.report.tasks if task.id == "t1"]) == 1
