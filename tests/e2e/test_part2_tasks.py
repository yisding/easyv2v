"""Work that the voice hands over: T42, T56, T57, T59, T60."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from easyv2v import Answer, BrainTask, ConversationView, Guide, ReceiptState, tool
from easyv2v.events import (
    AnswerTold,
    AssistantStopped,
    CallerStopped,
    ClaimUnbacked,
    DirectorActed,
    HandoffAdopted,
    StaleResultDropped,
    StatusAsked,
    ToolDenied,
)
from easyv2v.testing import (
    Call as Use,
    Fault,
    ScriptedBrain,
    ScriptedVoiceModel,
    Wait,
    assert_every_handoff_answered,
    assert_heard,
    assert_not_heard,
    assert_task,
    assert_tool_denied,
    assert_tool_ran,
    on_caller,
)
from tests.e2e._kit2 import BIDI, DUPLEX, LIVE, TURN_BASED, Call, calling, story

pytestmark = pytest.mark.virtual_time

QUIRKS = ("note_at_turn_end_suppresses_handoff", "quiet_line_note_is_spoken", "unprompted_commentary_is_silent",
          "answer_while_caller_talks_is_lost", "rule_cuts_speech", "append_cancels_auto_ack", "yields_slowly")


@pytest.mark.parametrize("allowed", [False, True])
async def test_duplex_runs_agent_from_transcript_no_writes(allowed: bool, tmp_path: Path) -> None:
    """The voice says "I've updated that for you" and calls nothing. The agent is asked all the same."""
    done: list[str] = []

    @tool(status_label="cancelling the order")
    async def cancel_order(order: str) -> str:
        """Cancel an order."""
        done.append(order)
        return "cancelled"

    brain, model = ScriptedBrain(Use("cancel_order", order="42"), Answer("A person has to do that.")), ScriptedVoiceModel(like=DUPLEX)
    async with calling(tmp_path, model, agent=brain, tools=[cancel_order],
                       behaviour={"allow_writes": True} if allowed else None) as call:
        await call.caller.says("please cancel order 42")
        await call.caller.hears("updated that for you")
        refused = [verb("The three o'clock slot is free.") for verb in (
            call.session.steer.tell, call.session.steer.note, call.session.steer.guide)]
        await call.caller.quiet(for_s=8.0)
    assert call.received("work_call") == [], "no call ever came"
    assert "cancel order 42" in brain.tasks[0].request and brain.tasks[0].origin == "transcript" and brain.tasks[0].optional
    assert_task(call.session, origin="transcript", status="done")
    assert all(receipt.state is ReceiptState.REFUSED and "E403" in str(receipt.plan.refusal) for receipt in refused)
    assert "three o'clock" not in str(call.sent())
    assert done == (["42"] if allowed else [])
    if not allowed:
        assert_tool_denied(call.session, "cancel_order")
        assert call.events(ToolDenied)[0].rule == "model"
        assert call.events(ClaimUnbacked), "the claim is reported"


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_director_reviews_while_voice_replies(like: str, tmp_path: Path) -> None:
    seen: list[ConversationView] = []

    async def director(view: ConversationView) -> Guide | None:
        seen.append(view)
        await asyncio.sleep(0.5)
        return Guide("Be brief.", key="pace") if len(seen) == 1 else None

    model = ScriptedVoiceModel([on_caller("tell me").says(story(20))], like=like)
    async with calling(tmp_path, model, directors=[director]) as call:
        await call.caller.says("tell me everything")
        await call.until(lambda: seen, "the review")
        started_at = call.now
        await call.caller.hears("nineteen")
        await call.caller.quiet(for_s=5.0)
    settled = started_at - call.events(CallerStopped)[0].at
    assert 0.6 <= settled <= 0.66, "0.6 s after the caller stops"
    assert seen[0].last_caller == "tell me everything"
    acted, ended = call.events(DirectorActed)[0].at, call.events(AssistantStopped)[0].at
    assert started_at < acted < ended - 3.0, "the voice is still replying"
    assert call.caller.heard_text == story(20), "and the reply is not disturbed"
    guide = next(receipt for receipt in call.report.receipts if receipt.verb == "guide")
    assert guide.state is ReceiptState.DELIVERED and not guide.forced
    assert call.sent(text="Be brief.")[0]["t"] >= ended - 0.5


async def _thursday_then_friday(like: str, tmp_path: Path) -> Call:
    """The Thursday answer is ready 100 ms after "actually, Friday". Nobody may hear it."""
    ready = asyncio.Event()

    async def agent(task: BrainTask) -> str:
        if "friday" in task.request.lower():
            return "Friday at three is free."
        await ready.wait()
        return "Thursday at nine is free."

    async with calling(tmp_path, ScriptedVoiceModel(like=like), agent=agent) as call:
        await call.caller.says("please book me for thursday")
        await call.caller.hears("check that")
        await call.caller.quiet(for_s=0.6)
        await call.caller.says("actually friday")
        await call.caller.quiet(for_s=0.1)
        ready.set()
        await call.caller.hears("friday at three")
        await call.caller.quiet(for_s=8.0)
    assert_not_heard(call.session, "thursday at nine")
    assert not call.sent(text="Thursday at nine"), "it never left"
    assert call.caller.heard_text.lower().count("friday at three is free") == 1
    assert_every_handoff_answered(call.session)
    return call


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_answer_held_for_fresh_caller_words(like: str, tmp_path: Path) -> None:
    call = await _thursday_then_friday(like, tmp_path)
    assert len(call.report.tasks) == 1
    assert_task(call.session, "t1", revision=2, status="done", told="heard")
    assert [event.revision for event in call.events(StaleResultDropped)] == [1], "it was ready, held and dropped"


async def test_answer_held_for_fresh_caller_words_when_the_voice_speaks_before_it_calls(tmp_path: Path) -> None:
    """Here "let me check that" comes before the call that revises the task."""
    await _thursday_then_friday(TURN_BASED, tmp_path)


@pytest.mark.parametrize("like", [LIVE, BIDI, TURN_BASED])
@pytest.mark.parametrize("write_s", [0.1, 4.0], ids=["after_the_write", "before_the_write"])
async def test_duplicate_handoff_is_adopted(like: str, write_s: float, tmp_path: Path) -> None:
    done: list[str] = []

    @tool(status_label="booking")
    async def book(day: str) -> str:
        """Book a day."""
        done.append(day)
        return "booked"

    brain = ScriptedBrain(Wait(write_s), Use("book", day="Friday"), Wait(4.0), Answer("You have Friday at three."))
    model = ScriptedVoiceModel(like=like, faults=[Fault("second_handoff_same_words", ms=2_500)])
    async with calling(tmp_path, model, agent=brain, tools=[book]) as call:
        await call.caller.says("please book me for friday")
        await call.until(lambda: call.events(HandoffAdopted), "the second hand-off", limit_s=10.0)
        assert done == (["Friday"] if write_s < 1 else [])
        await call.caller.hears("friday at three")
        await call.caller.quiet(for_s=8.0)
    assert len(call.received("work_call")) == 2
    assert len(brain.tasks) == 1 and done == ["Friday"]
    assert_tool_ran(call.session, "book")
    assert [(task.id, task.revision, len(task.provider_ids)) for task in call.report.tasks] == [("t1", 1, 2)]
    assert [(event.told, event.offers) for event in call.events(AnswerTold)] == [("heard", 1)]


@pytest.mark.parametrize("like", [LIVE, BIDI, TURN_BASED])
async def test_status_question_does_not_restart_run(like: str, tmp_path: Path) -> None:
    @tool(effect="read", status_label="checking the schedule")
    async def look() -> str:
        """Look at the schedule."""
        await asyncio.sleep(10.0)
        return "free"

    quirks = (*(QUIRKS if like == LIVE else ()), "delegates_every_turn")
    brain, model = ScriptedBrain(Use("look"), Answer("Friday at three is free.")), ScriptedVoiceModel(like=like, quirks=quirks)  # type: ignore[arg-type]
    async with calling(tmp_path, model, agent=brain, tools=[look]) as call:
        await call.caller.says("please book me for friday")
        await call.caller.hears("check that")
        await call.caller.quiet(for_s=2.0)
        await call.caller.says("is it done yet")
        asked_at = call.now
        await call.caller.hears("checking the schedule")
        assert call.now - asked_at <= 5.0, "a line from the ledger, not the next regular update"
        assert call.session.tasks.active is not None
        await call.caller.hears("friday at three")
        await call.caller.quiet(for_s=6.0)
    assert len(call.received("work_call")) == 2 and [event.task_id for event in call.events(StatusAsked)] == ["t1"]
    assert len(brain.tasks) == 1 and len(call.report.tasks) == 1
    assert_task(call.session, "t1", revision=1, status="done", told="heard")
    assert_heard(call.session, "Friday at three is free")
    assert_tool_ran(call.session, "look")

