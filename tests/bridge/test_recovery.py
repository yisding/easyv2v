"""Hand-offs that never came."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any, cast

import pytest

from easyv2v.app import VoiceApp
from easyv2v.brains.protocol import Answer, Question
from easyv2v.events import (
    ClaimUnbacked,
    HandoffAdopted,
    HandoffRecovered,
    Problem,
    PromiseUnbacked,
    QuestionAnswered,
    QuestionAsked,
)
from easyv2v.profiles import BALANCED, STRICT
from easyv2v.steering.directives import Correct, QuestionLine
from easyv2v.steering.receipts import ReceiptState
from easyv2v.testing.brain import Ask, ScriptedBrain, Wait
from easyv2v.testing.rehearse import rehearse
from easyv2v.testing.script import on_caller
from easyv2v.types import Floor, TaskStatus, Told
from tests.bridge.rig import BIDI, DUPLEX, Rig
from tests.support import assistant, caller, make_row, make_tool


def _rules(rig: Rig) -> list[str]:
    return [event.rule for event in rig.runtime.emitted(HandoffRecovered)]


async def _told(rig: Rig, answer: Answer | str) -> None:
    """One request, answered, and the answer heard."""
    run = await rig.running()
    run.answer(answer)
    await rig.turn()
    rig.move(rig.answers[-1], ReceiptState.SENT, ReceiptState.OBSERVED, effect=rig.now)
    assert rig.task().told is Told.HEARD
    await rig.advance(1.0)


async def test_recovery_rules_at_caller_settled_and_exchange_settled() -> None:
    # 1: nothing to hand over
    for text in ("mm-hm", "Thank you.", "Hello!"):
        rig = Rig(triage=lambda view: True)
        rig.say(text)
        rig.caller_settled()
        rig.voice("I will book that for you.")
        rig.exchange_settled()
        assert not rig.ledger.all, text

    # 2: the reply to the agent's own question, as soon as the caller has settled
    rig = Rig()
    await _told(rig, Answer("Two are free.", status="needs_input", next="Nine or ten?"))
    rig.say("Nine.")
    rig.caller_settled()
    await rig.turn()
    assert _rules(rig) == ["reply"] and rig.agent.runs[1].task.request == "Nine."
    assert rig.task("t2").origin == "recovered"

    # 3: the voice promised or claimed, and nobody handed over. Only once the exchange has settled
    for said in ("I will book that for you.", "I have booked it for you."):
        rig = Rig()
        rig.say("Book me in on Thursday.")
        rig.caller_settled()
        rig.voice(said)
        assert not rig.ledger.all
        rig.exchange_settled()
        await rig.turn()
        assert _rules(rig) == ["promise"] and rig.agent.runs[0].task.request == "Book me in on Thursday."
        assert len(rig.runtime.emitted(PromiseUnbacked)) == 1

    # 4: a correction of the open task
    rig = Rig()
    first = await rig.running("Book me in on Thursday.")
    rig.say("No, on Friday instead.")
    rig.caller_settled()
    await rig.advance(0.4)
    assert _rules(rig) == ["correction"] and first.cancelled and rig.agent.runs[1].task.revision == 2
    rig.exchange_settled()
    assert len(rig.agent.runs) == 2

    # 5: the application decides, and the agent may find that there is nothing to do
    async def later(_: Any) -> bool:
        return True
    verdicts: list[Callable[[Any], bool | Awaitable[bool]]] = [lambda view: True, later]
    for triage in verdicts:
        rig = Rig(triage=triage)
        rig.say("My knee hurts again.")
        rig.caller_settled()
        rig.voice("I am sorry to hear that.")
        rig.exchange_settled()
        await rig.turn()
        assert _rules(rig) == ["triage"] and rig.agent.runs[0].task.optional

    # 6: the voice answered by itself
    for refuse in (None, lambda view: False):
        rig = Rig(triage=refuse)
        rig.say("What can you do?")
        rig.caller_settled()
        rig.voice("I can help you with bookings.")
        rig.exchange_settled()
        await rig.turn()
        assert not rig.ledger.all


async def test_words_a_handoff_took_are_never_recovered() -> None:
    rig = Rig(triage=lambda view: True)
    await rig.running("Book me in on Thursday.")
    rig.caller_settled()
    rig.voice("I will book that for you.")
    rig.exchange_settled()
    await rig.advance(1.0)
    assert len(rig.agent.runs) == 1 and not _rules(rig) and not rig.runtime.emitted(PromiseUnbacked)


async def test_plain_string_question_arms_recovery() -> None:
    rig = Rig()
    await _told(rig, "Nine and ten are free on Thursday. Which one suits you?")
    rig.voice("Nine and ten are free on Thursday. Which one suits you?")
    await rig.advance(1.0)
    rig.say("The later one.")
    rig.caller_settled()
    await rig.turn()
    assert _rules(rig) == ["reply"] and rig.agent.runs[1].task.request == "The later one."

    statement = Rig()
    await _told(statement, "Nine and ten are free on Thursday.")
    statement.voice("Nine and ten are free on Thursday.")
    await statement.advance(1.0)
    statement.say("The later one.")
    statement.caller_settled()
    await statement.turn()
    assert not _rules(statement)


async def test_late_handoff_adopted_on_arrival() -> None:
    rig = Rig()
    rig.say("Book me in on Thursday.")
    rig.caller_settled()
    rig.voice("I will book that for you.")
    rig.exchange_settled()
    await rig.advance(1.0)
    rig.call("late")
    await rig.advance(1.0)
    assert len(rig.agent.runs) == 1 and rig.task().revision == 1 and len(rig.ledger.all) == 1
    assert [event.provider_id for event in rig.runtime.emitted(HandoffAdopted)] == ["late"]
    rig.agent.runs[0].answer("Booked.")
    await rig.turn()
    assert rig.answers[0].directive.work_id == "late"


async def test_covers_names_the_recovered_task_until_the_caller_speaks_again() -> None:
    from easyv2v.models.protocol import WorkCall
    rig = Rig()
    rig.say("Book me in on Thursday.")
    rig.caller_settled()
    rig.voice("I will book that for you.")
    rig.exchange_settled()
    await rig.turn()
    late = WorkCall("late", "handoff")
    assert rig.recovery.covers(late, rig.now) == "t1"
    rig.say("And a taxi.")
    assert rig.recovery.covers(late, rig.now) is None


@pytest.mark.parametrize("off", ["profile", "row"])
async def test_recovery_off_when_profile_or_row_says_so(off: str) -> None:
    rig = Rig(profile=replace(BALANCED, recover_handoffs=False)) if off == "profile" else \
        Rig(make_row("openai/gpt-live-1.2", recover_handoffs=False))
    rig.say("Book me in on Thursday.")
    rig.caller_settled()
    rig.voice("I will book that for you.")
    rig.exchange_settled()
    await rig.advance(1.0)
    assert not rig.ledger.all and not _rules(rig)
    assert len(rig.runtime.emitted(PromiseUnbacked)) == 1  # what was missed is still reported


async def test_claim_and_promise_events_have_one_owner() -> None:
    rig = Rig(profile=STRICT)
    rig.say("Book me in on Thursday.")
    rig.voice("I have booked it for you.", heard=False)
    assert not rig.runtime.emitted(ClaimUnbacked)          # only the journal knows; the caller heard nothing
    rig.voice(" I have booked it for you.")
    assert [event.text for event in rig.runtime.emitted(ClaimUnbacked)] == ["I have booked it for you."]
    assert len(rig.issued(Correct)) == 1
    rig.exchange_settled()
    rig.exchange_settled()
    assert len(rig.runtime.emitted(PromiseUnbacked)) == 1 and len(rig.runtime.emitted(ClaimUnbacked)) == 1

    backed = Rig(profile=STRICT)
    run = await backed.running()
    backed.write()
    run.answer("Booked.")
    await backed.turn()
    backed.voice("I have booked it for you.")
    assert not backed.runtime.emitted(ClaimUnbacked) and not backed.issued(Correct)

    balanced = Rig()
    await balanced.running()
    balanced.voice("I have booked it for you.")            # the task is running and has written nothing
    assert len(balanced.runtime.emitted(ClaimUnbacked)) == 1 and not balanced.issued(Correct)


async def test_the_reply_to_an_approval_is_not_a_missed_handoff() -> None:
    rig = Rig(real_gateway=True, triage=lambda view: True)
    run = await rig.running("Book me in on Thursday.")
    await rig.advance(1.0)
    rig.runtime.spawn("test:ask", run.ctx.ask(Question("Shall I book it?")))
    await rig.turn()
    assert rig.task().status is TaskStatus.ASKING
    rig.say("Yes, do that.")
    rig.caller_settled()
    rig.voice("I will book that for you.")
    rig.exchange_settled()
    await rig.advance(1.0)
    assert not _rules(rig) and len(rig.agent.runs) == 1


async def test_frequent_recovery_points_at_the_wording() -> None:
    rig = Rig(triage=lambda view: True)
    for index in range(6):
        rig.say(f"Request number {index}.")
        rig.caller_settled()
        rig.exchange_settled()
        await rig.turn()
        rig.agent.runs[-1].answer(Answer("", status="nothing_to_do"))
        await rig.advance(1.0)
    warnings = [event for event in rig.runtime.emitted(Problem) if event.code == "recovery_often"]
    assert len(warnings) == 1 and "never-handed-over" in warnings[0].message


async def test_a_handoff_that_only_came_late_is_not_a_missed_one() -> None:
    """The voice says a sentence before it calls the tool: recovery is first, and the hand-off is adopted."""
    for missed in (0, 2):
        rig = Rig(BIDI, triage=lambda view: True)
        for index in range(8):
            rig.say(f"Request number {index}.")
            rig.caller_settled()
            rig.exchange_settled()
            await rig.turn()
            if index >= missed:
                rig.call(tool="ask_agent", request=f"Request number {index}.")
            rig.agent.runs[-1].answer(Answer("", status="nothing_to_do"))
            await rig.advance(1.0)
        assert len(_rules(rig)) == 8 and len(rig.runtime.emitted(HandoffAdopted)) == 8 - missed
        warnings = [event.message for event in rig.runtime.emitted(Problem) if event.code == "recovery_often"]
        assert len(warnings) == (1 if missed else 0)
        if missed:
            assert warnings[0].startswith("2 of 5 caller turns were never handed over") and "(3 more " in warnings[0]


async def test_a_failing_triage_is_reported() -> None:
    def broken(view: Any) -> bool:
        raise KeyError("x")
    rig = Rig(triage=broken)
    rig.say("My knee hurts.")
    rig.exchange_settled()
    assert [event.code for event in rig.runtime.emitted(Problem)] == ["triage_failed"] and not rig.ledger.all


async def test_duplex_transcript_driven_tasks_and_writes_denied() -> None:
    from easyv2v.tools import ToolRefused

    async def book() -> str:
        raise AssertionError("a write ran on a model that cannot be asked")
    rig = Rig(DUPLEX, real_gateway=True, tools=[make_tool("book_slot", book)])
    rig.say("mm-hm")
    rig.caller_settled()
    assert not rig.ledger.all
    rig.say("Book me in on Thursday.")
    rig.caller_settled()
    await rig.turn()
    assert rig.task().origin == "transcript" and rig.agent.runs[0].task.optional
    with pytest.raises(ToolRefused):
        await rig.agent.runs[0].ctx.tools.call("book_slot")
    rig.say("No, on Friday.")
    rig.caller_settled()
    await rig.advance(1.0)
    assert rig.agent.runs[-1].task.revision == 2 and "Friday" in rig.agent.runs[-1].task.request
    rig.exchange_settled()
    assert not _rules(rig)


async def test_bidi_recovery_uses_the_same_rules() -> None:
    rig = Rig(BIDI)
    rig.say("Book me in on Thursday.")
    rig.caller_settled()
    rig.voice("I will book that for you.")
    rig.exchange_settled()
    await rig.turn()
    rig.agent.runs[0].answer("Booked.")
    await rig.turn()
    assert rig.answers[0].directive.work_id is None


# ---- the reply to a question is not a new request (6.8) ----
async def _asked(rig: Rig, reply: str = "Yes.") -> None:
    """The agent asks, the question is heard, the caller replies and has finished: a yes waits for that."""
    rig.say("Book me in on Thursday.")
    rig.call(tool="ask_agent", request="Book me in on Thursday.")
    await rig.silence(1.0, step=0.1)
    assert rig.approvals.open_question is not None
    line = rig.issued(QuestionLine)[-1]
    line.move(ReceiptState.SENT)
    rig.approvals.on_receipt(line.move(ReceiptState.OBSERVED), rig.now, rig.now)
    await rig.advance(1.0)
    rig.say(reply)
    await rig.silence(0.8, step=0.1)


@pytest.mark.virtual_time
@pytest.mark.parametrize("name", ["openai/gpt-live-1.2", BIDI])
@pytest.mark.parametrize("after", [0.0, 5.0])
@pytest.mark.parametrize("tail", ["", " please, go ahead"])
async def test_a_reply_handed_over_again_starts_no_second_task(name: str, after: float, tail: str) -> None:
    """The voice hands the caller's "yes" over, 800 ms later: while the task goes on, or when it has just ended. The last
    words of the reply may arrive after the question was closed on the first."""
    brain = ScriptedBrain(Ask(Question("Shall I book it?")), Wait(after), "It is booked.")
    rig = Rig(name, agent=cast(Any, brain), real_gateway=True)
    await _asked(rig)
    assert (rig.ledger.active is None) is (after == 0.0)
    if after == 0.0:                                       # the first answer has left
        rig.move(rig.answers[0], ReceiptState.SENT)
    if tail:
        rig.say(tail, grow=True)
        await rig.advance(0.3)
    rig.call(tool="ask_agent", request="yes")
    await asyncio.sleep(after)                             # the agent's own clock
    await rig.advance(7.0)
    assert [event.kind for event in rig.runtime.emitted(QuestionAnswered)] == ["yes"]
    assert len(rig.ledger.all) == len(rig.runtime.emitted(QuestionAsked)) == len(brain.tasks) == 1
    assert rig.task().revision == 1 and rig.task().status is TaskStatus.DONE
    assert [event.provider_id for event in rig.runtime.emitted(HandoffAdopted)] == ["w2"]
    for line in rig.answers:
        if line.state is ReceiptState.HELD:
            rig.move(line, ReceiptState.SENT)
    assert not rig.ledger.unanswered()


async def test_words_after_the_reply_are_a_new_request() -> None:
    for spoken in ("words", "tail", "backchannel", "sound"):
        brain = ScriptedBrain(Ask(Question("Shall I book it?")), "It is booked.", "Noted.")
        rig = Rig(BIDI, agent=cast(Any, brain), real_gateway=True)
        await _asked(rig)
        rig.move(rig.answers[0], ReceiptState.SENT)
        await rig.silence(2.0)
        if spoken == "words":
            rig.say("And a taxi please.")
        elif spoken == "tail":                             # the same turn goes on, and says something else
            rig.say(" and a taxi", grow=True)
        elif spoken == "backchannel":                      # the Core does not pass these on; the transcript has them
            view = rig.runtime.view()
            rig.runtime.set_view(turns=(*view.turns, caller("Okay.", rig.now)))
        else:                                              # heard by the VAD, never transcribed
            rig.floor(Floor.QUIET, caller_quiet_s=0.1)
        rig.call(tool="ask_agent", request="and a taxi")
        await rig.advance(1.0)
        assert len(rig.ledger.all) == 2 and brain.tasks[-1].id == "t2", spoken


async def test_a_tool_the_caller_just_confirmed_is_not_called_twice() -> None:
    ran: list[str] = []

    async def book(day: str) -> str:
        ran.append(day)
        return f"{day} is booked"
    tool = make_tool("book_slot", book, properties={"day": {"type": "string"}}, confirm="Shall I book {day}?")
    rig = Rig(BIDI, real_gateway=True, tools=[tool])
    rig.say("Book Thursday.")
    await rig.silence(3.0)
    rig.call("a", kind="tool", tool="book_slot", arguments={"day": "Thursday"})
    await rig.silence(1.0, step=0.1)
    line = rig.issued(QuestionLine)[0]
    assert [(work.work_id, work.form) for work in rig.works] == [("a", "receipt")]
    line.move(ReceiptState.SENT)
    rig.approvals.on_receipt(line.move(ReceiptState.OBSERVED), rig.now, rig.now)
    await rig.advance(1.0)
    rig.say("Yes.")
    await rig.silence(1.0, step=0.1)
    # the receipt closed the call, so the result is told unbound
    assert ran == ["Thursday"] and rig.task().status is TaskStatus.DONE
    (answer,) = rig.answers
    assert answer.directive.work_id is None and "Thursday is booked" in answer.directive.text
    assert [(work.work_id, work.form) for work in rig.works] == [("a", "receipt")]
    rig.move(answer, ReceiptState.SENT, ReceiptState.OBSERVED, effect=rig.now)
    assert rig.task().told is Told.HEARD

    rig.call("b", kind="tool", tool="book_slot", arguments={"day": "Thursday"})
    await rig.silence(1.0, step=0.1)
    assert len(rig.ledger.all) == len(rig.issued(QuestionLine)) == 1 and not rig.ledger.unanswered()
    assert [(work.work_id, work.form) for work in rig.works] == [("a", "receipt"), ("b", "silent")]
    rig.call("c", kind="tool", tool="book_slot", arguments={"day": "Friday"})      # the next step, not a repeat
    await rig.silence(1.0, step=0.1)
    assert len(rig.ledger.all) == len(rig.issued(QuestionLine)) == 2 and ran == ["Thursday"]


@pytest.mark.parametrize("like", ["openai/gpt-live-1.2", BIDI, "scripted/turn-based"])
def test_a_reply_handed_over_again_in_a_real_session(like: str) -> None:
    """The real transcript timing: "please" comes 200 ms after "yes", and the hand-off while the question is still open."""
    agent = ScriptedBrain(Ask(Question("Shall I book the three o'clock slot?")), "It is booked for Friday at three.")
    script = [on_caller("please book").hands_off(), on_caller("yes").hands_off(after_ms=300, ack=None)]
    with rehearse(VoiceApp("You are a receptionist.", agent=agent, journal=False), like=like, script=script) as call:
        call.caller_says("please book me for friday")
        call.run_until(lambda rehearsal: rehearsal.voice_said("three o'clock slot"), limit_s=30.0)
        call.caller_says("yes please")
        call.run_for(30.0)
        assert [event.kind for event in call.events(QuestionAnswered)] == ["yes"]
        assert len(call.events(QuestionAsked)) == len(call.events(HandoffAdopted)) == len(call.report.tasks) == 1
        assert call.voice_said("booked for Friday at three")


@pytest.mark.parametrize("handed_over", [False, True])
async def test_a_changed_mind_revises_the_task_that_is_asking(handed_over: bool) -> None:
    """6.8: unclear for the question, and rule 4 revises the task, which closes the question."""
    rig = Rig(real_gateway=True)
    run = await rig.running("Actually, refund order 42.")
    rig.runtime.spawn("test:ask", run.ctx.ask(Question("Shall I refund 49 dollars?")))
    await rig.turn()
    rig.caller_settled()                                   # the request itself is no change of mind
    assert rig.approvals.open_question is not None and not _rules(rig)
    await rig.advance(1.0)
    rig.say("Hm, let me think.")
    rig.caller_settled()
    assert rig.approvals.open_question is not None and not _rules(rig)
    await rig.advance(1.0)
    rig.say("Actually, make it a voucher instead.")
    if handed_over:
        rig.call()
    await rig.advance(0.6)
    rig.caller_settled()
    await rig.advance(0.4)
    assert [event.kind for event in rig.runtime.emitted(QuestionAnswered)] == ["superseded"]
    assert _rules(rig) == ["correction"] and rig.task().revision == 2 and len(rig.ledger.all) == 1
    assert "voucher" in rig.agent.runs[-1].task.request and run.cancelled


@pytest.mark.parametrize("name", ["openai/gpt-live-1.2", BIDI])
async def test_the_handoff_of_words_that_recovery_took_opens_no_second_task(name: str) -> None:
    """The voice hands over after recovery revised or started the task, and after that task has already been answered."""
    for revised in (True, False):
        rig = Rig(name)
        if revised:
            await rig.running("Book me in on Thursday.")
            rig.say("Actually, on Friday.")
            rig.caller_settled()
        else:
            rig.say("Book me in on Friday.")
            rig.voice("Let me check that.")
            rig.exchange_settled()
        assert len(_rules(rig)) == 1
        await rig.advance(0.4)
        rig.agent.runs[-1].answer("Friday is booked.")
        await rig.turn()
        rig.move(rig.answers[-1], ReceiptState.SENT)
        runs = len(rig.agent.runs)
        rig.call("late", request="on Friday")
        await rig.advance(5.0)
        assert len(rig.ledger.all) == 1 and len(rig.agent.runs) == runs and not rig.ledger.unanswered()
        await rig.silence(5.0)
        rig.floor(Floor.QUIET, caller_quiet_s=0.1)         # the caller spoke again, and no transcript of it came
        rig.call("next", request="and a taxi")
        await rig.advance(5.0)
        assert len(rig.ledger.all) == 2 and rig.agent.runs[-1].task.request == "and a taxi"


async def test_a_promise_the_caller_cut_is_not_about_their_new_words() -> None:
    rig = Rig()
    before = assistant("Let me check that.", rig.now, interrupted=True)
    await rig.advance(1.0)
    rig.runtime.set_view(turns=(before,))
    rig.say("Stop by the shop on Friday.")
    rig.recovery.on_voice_utterance("Let me check that.", True, rig.now)       # reported at the cut
    rig.exchange_settled()
    assert not rig.runtime.emitted(PromiseUnbacked) and not rig.ledger.all
