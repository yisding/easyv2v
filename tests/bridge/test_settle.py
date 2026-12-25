"""Which words a hand-off is for: settling, noise, new speech, follow-ups, adoption."""

from __future__ import annotations

import pytest

from easyv2v.brains.protocol import Answer
from easyv2v.events import HandoffAdopted, HandoffIgnored, StaleResultDropped
from easyv2v.profiles import BridgePolicy
from easyv2v.prompts import text as wrap
from easyv2v.steering.receipts import ReceiptState
from easyv2v.types import Floor, TaskStatus, Told
from tests.bridge.rig import BIDI, ManualAgent, Rig


async def test_settle_with_and_without_transcript_times() -> None:
    timed = Rig()
    timed.bridge.to_loop = lambda ms: ms / 1000
    timed.runtime.advance(5)
    timed.say("Book me in on Thursday.", started_at=4.0)
    timed.call(offset_ms=4100)                             # the transcript has reached the hand-off: at once
    await timed.turn()
    assert [run.task.request for run in timed.agent.runs] == ["Book me in on Thursday."]

    behind = Rig()
    behind.bridge.to_loop = lambda ms: ms / 1000
    behind.runtime.advance(5)
    behind.say("Book me in", started_at=3.0, end=False)
    behind.call(offset_ms=4500)
    await behind.advance(0.05)
    assert not behind.agent.runs                           # a word spoken before the hand-off is still missing
    behind.say(" on Thursday.", started_at=4.4, grow=True)
    await behind.turn()
    assert behind.agent.runs[0].task.request == "Book me in on Thursday."

    untimed = Rig()
    untimed.say("Book me in", end=False)
    untimed.call()
    await untimed.advance(0.1)
    untimed.say(" on Thursday.", grow=True, end=False)
    await untimed.advance(0.1)
    assert not untimed.agent.runs                          # quiet for 100 ms of 120
    await untimed.advance(0.03)
    assert untimed.agent.runs[0].task.request == "Book me in on Thursday."


@pytest.mark.parametrize(("patience", "waits"), [("normal", 0.25), ("brisk", 0.0), ("no-such-key", 0.25)])
async def test_the_longest_wait_follows_patience(patience: str, waits: float) -> None:
    rig = Rig(BIDI)
    rig.bridge.patience = patience                         # type: ignore[assignment]
    rig.say("Book", end=False)
    rig.call()
    await rig.turn()
    for _ in range(4):                                     # words keep coming, so it is never quiet
        if waits:
            assert not rig.agent.runs
        await rig.advance(0.06)
        rig.say(" me", grow=True, end=False)
        await rig.turn()
    await rig.advance(0.02)
    assert len(rig.agent.runs) == 1


async def test_empty_handoff_is_noise() -> None:
    rig = Rig()
    rig.call()
    await rig.advance(0.9)
    assert rig.task().status is TaskStatus.SETTLING
    await rig.advance(0.2)
    assert rig.task().status is TaskStatus.NOISE
    assert not rig.agent.runs and not rig.runtime.issued
    assert [(work.work_id, work.form, work.text) for work in rig.works] == [("w1", "silent", wrap.NOTHING_ASKED)]
    assert [event.provider_id for event in rig.runtime.emitted(HandoffIgnored)] == ["w1"]
    assert not rig.ledger.unanswered()


async def test_provider_request_used_when_transcript_has_nothing_new() -> None:
    rig = Rig(BIDI)
    rig.call(tool="ask_agent", request="Book a table for two.")
    await rig.advance(0.3)
    assert [run.task.request for run in rig.agent.runs] == ["Book a table for two."]

    words = Rig(BIDI)                                      # the caller's own words win over the model's
    words.say("A table for three.")
    words.call(tool="ask_agent", request="Book a table for two.")
    await words.advance(0.3)
    assert [run.task.request for run in words.agent.runs] == ["A table for three."]


async def test_late_fragment_without_evidence_does_not_revise() -> None:
    rig = Rig()
    run = await rig.running("Book me in on Thurs")
    rig.say("day please.", voiced=False, grow=True)
    await rig.advance(0.5)
    assert rig.task().revision == run.task.revision == 1
    assert len(rig.agent.runs) == 1 and not run.cancelled
    assert rig.runtime.journaled("late_words")
    run.answer("Done.")
    await rig.turn()
    rig.move(rig.answers[0], ReceiptState.SENT, ReceiptState.OBSERVED, effect=rig.now)
    rig.say("And a taxi.")
    rig.call()
    await rig.advance(0.4)
    later = rig.agent.runs[1].task
    assert later.request == "And a taxi."                  # the fragment is context, not a part of the next request
    assert any("day please." in turn.text for turn in later.new_turns)


async def test_no_agent_handoff_answered_at_once() -> None:
    rig = Rig(no_agent=True)
    rig.call(request="Book a table")
    assert [(work.work_id, work.form, work.text) for work in rig.works] == [("w1", "spoken", wrap.NO_BACKEND)]
    assert rig.task().status is TaskStatus.FAILED and not rig.ledger.unanswered()
    assert not rig.runtime.timers


async def test_correction_before_write_revises() -> None:
    rig = Rig()
    first = await rig.running("Book me in on Thursday.")
    rig.say("No, on Friday.")
    rig.call()
    await rig.advance(0.4)
    assert first.cancelled and first.closed
    second = rig.agent.runs[1].task
    assert (second.id, second.revision) == ("t1", 2)
    assert "Friday" in second.request and "Thursday" in second.request
    assert second.replaces == "Book me in on Thursday."
    assert [task.id for task in rig.ledger.all] == ["t1"]


async def test_correction_after_write_becomes_follow_up() -> None:
    rig = Rig()
    first = await rig.running("Book me in on Thursday.")
    rig.write()
    rig.say("No, on Friday.")
    rig.call()
    await rig.advance(0.4)
    assert not first.cancelled and rig.task().revision == 1
    assert (rig.task("t2").origin, rig.task("t2").parent) == ("follow_up", "t1")
    assert len(rig.agent.runs) == 1                        # one run at a time
    first.answer("Thursday is booked.")
    await rig.turn()
    second = rig.agent.runs[1].task
    assert second.id == "t2" and second.request == "No, on Friday."
    assert not rig.agent.overlapped


async def test_the_last_words_of_a_correction_belong_to_the_follow_up() -> None:
    """The hand-off comes before the last word of its request. The first task may still be running, or have just ended."""
    for running in (True, False):
        rig = Rig()
        first = await rig.running("Book me in on Thursday.")
        rig.write()
        rig.say("Actually make it", end=False)
        rig.call()
        if not running:
            first.answer("Thursday is booked.")
            await rig.advance(0.05)
            assert rig.task().status is TaskStatus.DONE and len(rig.agent.runs) == 1
        rig.say(" Friday", voiced=False, grow=True)
        assert rig.runtime.journaled("late_words") == ([{"task_id": "t2", "text": " Friday"}] if running else [])
        await rig.advance(0.4)
        if running:
            first.answer("Thursday is booked.")
            await rig.turn()
        assert [run.task.request for run in rig.agent.runs[1:]] == ["Actually make it Friday"]
        assert rig.agent.runs[1].task.id == "t2" and len(rig.ledger.all) == 2


async def test_follow_up_lists_already_done() -> None:
    rig = Rig()
    first = await rig.running()
    rig.write(tool="book_slot")
    rig.write(tool="look_up", effect="read")
    rig.say("And cancel the old one.")
    rig.call()
    first.answer("Done.")
    await rig.advance(0.4)
    assert [action.tool for action in rig.agent.runs[1].task.already_done] == ["book_slot", "look_up"]


async def test_queue_policy_makes_every_new_request_a_follow_up() -> None:
    rig = Rig(policy=BridgePolicy(new_speech="queue"))
    run = await rig.running()
    rig.say("Also order a taxi.")
    rig.call()
    await rig.advance(0.4)
    assert not run.cancelled and rig.task("t2").origin == "follow_up"


async def test_revise_restarts_until_first_write() -> None:
    rig = Rig()
    await rig.running("Book me in on Monday.")
    for revision, day in enumerate(("Tuesday", "Wednesday", "Thursday"), start=2):
        rig.say(f"No, on {day}.")
        rig.call()
        await rig.advance(0.4)
        assert rig.task().revision == revision == rig.agent.runs[-1].task.revision
    rig.write()
    rig.say("No, on Friday.")
    rig.call()
    await rig.advance(0.4)
    assert rig.task().revision == 4 and len(rig.agent.runs) == 4
    assert rig.ledger.queued[0].id == "t2"
    assert not rig.agent.overlapped


async def test_steer_accepted_moves_lease() -> None:
    rig = Rig(agent=ManualAgent(steer=True))
    run = await rig.running("Book me in on Thursday.")
    rig.say("No, on Friday.")
    rig.call()
    assert rig.gateways[0].revision == 1 and not run.ctx.current
    await rig.advance(0.4)
    assert [task.revision for task in rig.agent.steered] == [2]
    assert rig.gateways[0].revision == 2 and run.ctx.current
    run.answer("Friday it is.")
    await rig.turn()
    assert len(rig.agent.runs) == 1 and not run.cancelled
    assert len(rig.answers) == 1 and rig.answers[0].directive.task_rev == 2


async def test_steer_refused_restarts() -> None:
    rig = Rig(agent=ManualAgent(steer=False))
    run = await rig.running("Book me in on Thursday.")
    rig.say("No, on Friday.")
    rig.call()
    await rig.advance(0.4)
    assert run.cancelled and rig.gateways[0].revision == 1
    assert [item.task.revision for item in rig.agent.runs] == [1, 2]


async def test_stale_revision_answer_dropped() -> None:
    rig = Rig()
    run = await rig.running("Book me in on Thursday.")
    run.answer("Thursday is free.")
    rig.say("No, on Friday.")
    rig.call()                                             # before the loop has delivered the answer
    await rig.advance(0.4)
    assert not rig.answers
    rig.bridge.on_brain_update("t1", 1, Answer("Thursday is free."), rig.now)
    assert not rig.answers and rig.task().answer is None
    dropped = rig.runtime.emitted(StaleResultDropped)
    assert dropped and {event.revision for event in dropped} == {1}


async def test_answer_held_for_fresh_caller_words() -> None:
    rig = Rig()
    run = await rig.running("Book me in on Thursday.")
    run.answer("Thursday is free.")
    await rig.turn()
    held = rig.answers[0]
    held.hold("fresh_words")
    rig.say("No, on Friday.")
    rig.call()
    await rig.advance(0.4)
    assert held.state in (ReceiptState.CANCELLED, ReceiptState.SUPERSEDED)
    second = rig.agent.runs[1].task
    assert (second.id, second.revision) == ("t1", 2) and "Friday" in second.request
    assert rig.task().told is Told.NOTHING


async def test_duplicate_handoff_is_adopted() -> None:
    rig = Rig()
    run = await rig.running()
    rig.call()
    await rig.advance(1.0)
    assert len(rig.agent.runs) == 1 and not run.cancelled and rig.task().revision == 1
    assert rig.task().provider_ids == ("w1", "w2")
    assert [event.provider_id for event in rig.runtime.emitted(HandoffAdopted)] == ["w2"]
    run.answer("Done.")
    await rig.turn()
    assert [line.directive.work_id for line in rig.answers] == ["w2"]
    assert [(work.work_id, work.form) for work in rig.works] == [("w1", "silent")]


async def test_the_same_call_again_after_the_end_runs_nothing() -> None:
    rig = Rig(BIDI)
    rig.say("Book Thursday.")
    rig.call(tool="ask_agent", request="Book Thursday")
    await rig.advance(0.3)
    rig.agent.runs[0].answer("Booked.")
    await rig.advance(0.3)
    rig.call(tool="ask_agent", request="Book Thursday")
    await rig.advance(0.5)
    assert len(rig.agent.runs) == 1 and len(rig.ledger.all) == 1
    assert list(rig.ledger.unanswered()) == ["w1"]         # the answer is still held, and it closes w1
    rig.move(rig.answers[0], ReceiptState.SENT, ReceiptState.OBSERVED)
    rig.call(tool="ask_agent", request="Book Thursday")    # and once more, after it was heard
    await rig.advance(0.5)
    assert len(rig.agent.runs) == 1 and not rig.ledger.unanswered()
    assert [work.work_id for work in rig.works] == ["w2", "w3"]


async def test_repeated_provider_id_is_one_call() -> None:
    rig = Rig()
    run = await rig.running()
    rig.call("w1")
    await rig.advance(1.0)
    assert rig.task().provider_ids == ("w1",) and len(rig.agent.runs) == 1
    run.answer("Done.")


async def test_status_question_does_not_restart_run() -> None:
    rig = Rig()
    run = await rig.running()
    rig.say("How is it going?")
    rig.call()
    await rig.advance(0.4)
    assert len(rig.agent.runs) == 1 and not run.cancelled and rig.task().revision == 1
    assert [line.directive.work_id for line in rig.updates] == ["w2"]


async def test_barge_in_never_cancels_a_task() -> None:
    rig = Rig()
    run = await rig.running()
    for burst in range(10):                                # the caller talks over the voice, with and without words
        rig.floor(Floor.CALLER, caller_talking=True)
        if burst % 2:
            rig.say("uh", voiced=True)
        await rig.advance(0.5)
        rig.floor(Floor.WORKING)
    assert not run.cancelled and rig.task().status is TaskStatus.RUNNING and rig.task().revision == 1
    assert len(rig.agent.runs) == 1 and len(rig.ledger.all) == 1
    run.answer("Thursday at ten is booked.")               # and its answer is still the one that is told
    await rig.turn()
    assert [(line.directive.task_rev, line.directive.work_id) for line in rig.answers] == [(1, "w1")]
    assert rig.task().status is TaskStatus.DONE


async def test_words_after_an_early_handoff_belong_to_it() -> None:
    rig = Rig()
    started = rig.now
    rig.say("Book me in", end=False)
    rig.call()
    await rig.advance(0.4)
    assert len(rig.agent.runs) == 1
    rig.say(" on Friday at nine.", voiced=True, grow=True, end=False)
    rig.end_utterance("Book me in on Friday at nine.", started)
    await rig.advance(0.4)
    assert rig.agent.runs[-1].task.revision == 2
    assert rig.agent.runs[-1].task.request == "Book me in on Friday at nine."


async def test_what_a_run_is_given() -> None:
    rig = Rig()
    run = await rig.running("Book Thursday.")
    run.ctx.memory["seen"] = 1
    assert run.ctx.current and run.ctx.tools is rig.gateways[0]
    run.ctx.progress("Looking.")
    await rig.turn()
    assert len(rig.notes) == 1
    rig.say("No, Friday.")
    rig.call()
    await rig.advance(0.4)
    assert not run.ctx.current
    again = rig.agent.runs[1]
    assert again.ctx.memory == {"seen": 1} and again.ctx.current
    run.ctx.progress("Still on Thursday.")                 # an old run has nothing to say any more
    assert len(rig.notes) == 1
