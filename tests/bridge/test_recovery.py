"""Hand-offs that never came."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

import pytest

from easyv2v.brains.protocol import Answer
from easyv2v.events import ClaimUnbacked, HandoffAdopted, HandoffRecovered, Problem, PromiseUnbacked
from easyv2v.profiles import BALANCED, STRICT
from easyv2v.steering.directives import Correct
from easyv2v.steering.receipts import ReceiptState
from easyv2v.types import TaskStatus, Told
from tests.bridge.rig import BIDI, DUPLEX, Rig
from tests.support import make_row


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
    rig.voice("I have booked it for you.")
    assert len(rig.runtime.emitted(ClaimUnbacked)) == 1 and len(rig.issued(Correct)) == 1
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
    from easyv2v.brains.protocol import Question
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


async def test_a_failing_triage_is_reported() -> None:
    def broken(view: Any) -> bool:
        raise KeyError("x")
    rig = Rig(triage=broken)
    rig.say("My knee hurts.")
    rig.exchange_settled()
    assert [event.code for event in rig.runtime.emitted(Problem)] == ["triage_failed"] and not rig.ledger.all


async def test_duplex_transcript_driven_tasks_and_writes_denied() -> None:
    from easyv2v.tools import ToolRefused
    from tests.support import make_tool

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
