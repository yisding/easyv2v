"""Answers, their receipts, re-offers, progress and the waiting policy."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import pytest

from easyv2v.audio.formats import Clip
from easyv2v.brains.protocol import Answer
from easyv2v.events import AnswerTold, StatusAsked, TaskProgress
from easyv2v.models.protocol import AnswerWork
from easyv2v.profiles import BALANCED, BridgePolicy
from easyv2v.prompts import text as wrap
from easyv2v.steering.directives import AnswerLine, ProgressNote, ReofferLine, Say, StatusLine
from easyv2v.steering.receipts import Plan, ReceiptState, Route
from easyv2v.steering.stages import StageDecision
from easyv2v.types import Floor, LatencyClass, LatencyCost, Strength, TaskStatus, Told
from easyv2v.view import CallHandle
from tests.bridge.rig import BIDI, DUPLEX, Rig
from tests.support import assistant, double, make_clip, make_row, make_tool
from tests.support.runtime import DEFAULT_PLAN

S = ReceiptState
MAX = 400


async def _answered(rig: Rig, answer: str | Answer = "Thursday at nine is free.") -> Any:
    run = await rig.running()
    run.answer(answer)
    await rig.turn()
    return rig.answers[-1] if rig.answers else rig.runtime.issued[-1]


def _envelope(answer: str | Answer = "Thursday at nine is free.") -> str:
    return wrap.answer_envelope("t1", Answer(answer) if isinstance(answer, str) else answer, max_tokens=MAX)


# ---- 6.6 step 9 ----
async def test_answer_routes() -> None:
    # an open id: bound to it, untrusted, no retry
    bound: Any = (await _answered(Rig())).directive
    assert isinstance(bound, AnswerLine)
    assert (bound.work_id, bound.trusted, bound.retry, bound.text) == ("w1", False, 0, _envelope())
    assert (bound.task_id, bound.task_rev) == ("t1", 1) and bound.expect is not None

    # no open id: unprompted
    rig = Rig()
    run = await rig.running()
    rig.withdraw("w1")
    run.answer("Thursday.")
    await rig.turn()
    assert rig.answers[0].directive.work_id is None and rig.task().told is Told.READY

    # nothing to do: the id is closed, nobody speaks, and it was never told
    rig = Rig()
    run = await rig.running()
    run.answer(Answer("", status="nothing_to_do"))
    await rig.turn()
    assert not rig.runtime.issued and rig.task().told is Told.NOTHING
    assert [(work.work_id, work.form) for work in rig.works] == [("w1", "silent")]

    # silent: context only
    rig = Rig()
    run = await rig.running()
    silent = Answer("The file number is 12.", silent=True)
    run.answer(silent)
    await rig.turn()
    assert not rig.answers and rig.task().told is Told.SILENT
    assert [(work.form, work.text) for work in rig.works] == [("silent", _envelope(silent))]
    rig = Rig()
    run = await rig.running()
    rig.withdraw("w1")
    run.answer(silent)
    await rig.turn()
    assert [note.directive.text for note in rig.notes] == [_envelope(silent)] and not rig.works

    # exact words: our own audio, and a silent final on the id
    rig = Rig()
    run = await rig.running()
    clip = make_clip("Your reference is A B 1 2.")
    run.answer(Answer("", exact=clip))
    await rig.turn()
    said = rig.issued(Say)
    assert [line.directive.line for line in said] == [clip] and not rig.answers
    assert [(work.work_id, work.form) for work in rig.works] == [("w1", "silent")]
    rig.move(said[0], S.SENT, S.DELIVERED)
    assert rig.task().told in (Told.SENT, Told.HEARD)

    # the stage was changed by something else meanwhile: no longer worth saying
    rig = Rig()
    run = await rig.running()
    rig.runtime.set_view(stage_revision=3)
    run.answer("Thursday.")
    await rig.turn()
    assert not rig.answers and rig.task().told is Told.SILENT and rig.works[0].form == "silent"

    # ... but a task whose own tool moved it is still told
    rig = Rig()
    run = await rig.running()
    rig.write()
    rig.runtime.set_view(stage_revision=3)
    run.answer("Booked.")
    await rig.turn()
    assert len(rig.answers) == 1

    # no way in for untrusted text and no open id: speaker=, else given up
    for speaker, told in ((make_clip, Told.READY), (None, Told.GAVE_UP)):
        rig = Rig(DUPLEX, speaker=speaker)
        run = await rig.running()
        rig.withdraw("w1")
        run.answer("Thursday.")
        await rig.turn()
        assert not rig.answers and rig.task().told is told
        assert [line.directive.line for line in rig.issued(Say)] == (["Thursday."] if speaker else [])
        assert [event.told for event in rig.runtime.emitted(AnswerTold)] == ([] if speaker else ["gave_up"])


async def test_a_clip_that_cannot_be_played_is_said_in_words() -> None:
    rig = Rig()
    run = await rig.running()
    run.answer(Answer("", exact=make_clip("Your reference is A B 1 2.")))
    await rig.turn()
    rig.issued(Say)[0].move(S.REFUSED)
    assert [line.directive.work_id for line in rig.answers] == [None]


# ---- 6.6 step 10 ----
@pytest.mark.parametrize("end", [S.OBSERVED, S.CUT_OFF, S.FAILED, S.LOST, S.REFUSED, S.INCONCLUSIVE, S.CANCELLED])
@pytest.mark.parametrize("name", ["openai/gpt-live-1.2", BIDI])
async def test_receipt_outcomes(end: ReceiptState, name: str) -> None:
    rig = Rig(name)
    first = await _answered(rig)
    if end is not S.CANCELLED:
        rig.move(first, S.SENT)
        assert rig.task().told is Told.SENT and not rig.ledger.unanswered()
    rig.move(first, end, **({"effect": rig.now} if end is S.OBSERVED else {}))
    offers: list[Any] = [item for item in rig.runtime.issued if isinstance(item.directive, (AnswerLine, ReofferLine))]
    if end is S.OBSERVED:
        assert len(offers) == 1 and rig.task().told is Told.HEARD and rig.task().offers == 1
        told = rig.runtime.emitted(AnswerTold)[-1]
        assert (told.told, told.offers) == ("heard", 1) and told.answer_ms is not None
    elif end is S.INCONCLUSIVE:
        assert len(offers) == 1 and rig.task().told is Told.SENT
    elif end is S.CANCELLED:
        assert len(offers) == 1 and rig.task().told is Told.GAVE_UP
    elif end is S.REFUSED:                                 # nothing reached the model: the same line, unbound, uncounted
        assert len(offers) == 2 and rig.task().offers == 0
        assert isinstance(offers[1].directive, AnswerLine)
        assert (offers[1].directive.work_id, offers[1].directive.text) == (None, first.directive.text)
        rig.move(offers[1], S.SENT, S.OBSERVED, effect=rig.now)
        assert rig.task().told is Told.HEARD and rig.task().offers == 1
    else:                                                  # cut off, failed, and lost read as cut off: one re-offer
        assert len(offers) == 2 and offers[1].directive.work_id is None


@pytest.mark.parametrize("second", [S.CUT_OFF, S.FAILED, S.LOST, S.REFUSED, S.INCONCLUSIVE])
@pytest.mark.parametrize("name", ["openai/gpt-live-1.2", BIDI])
async def test_never_three_offers(second: ReceiptState, name: str) -> None:
    rig = Rig(name)
    rig.move(await _answered(rig), S.SENT, S.CUT_OFF)
    rig.move(rig.runtime.issued[-1], S.SENT, second)
    assert len(rig.runtime.issued) == 2 and rig.task().told is Told.GAVE_UP and rig.task().offers <= 2
    assert rig.runtime.emitted(AnswerTold)[-1].told == "gave_up"


async def test_a_requeue_after_link_loss_counts_as_an_offer() -> None:
    rig = Rig()
    line = await _answered(rig)
    rig.move(line, S.SENT)
    line.attempts = 2                                      # Delivery sent it again on the new link
    rig.move(line, S.CUT_OFF)
    assert rig.task().offers == 2 and rig.task().told is Told.GAVE_UP and len(rig.runtime.issued) == 1


@pytest.mark.parametrize("off", ["profile", "row"])
async def test_no_reoffer_where_it_is_off(off: str) -> None:
    rig = Rig(profile=replace(BALANCED, reoffer_unheard=False)) if off == "profile" else \
        Rig(make_row("openai/gpt-live-1.2", reoffer_unheard=False))
    rig.move(await _answered(rig), S.SENT, S.CUT_OFF)
    assert len(rig.runtime.issued) == 1 and rig.task().told is Told.GAVE_UP


async def test_reoffer_is_a_trusted_tell() -> None:
    rig = Rig()
    rig.move(await _answered(rig), S.SENT, S.CUT_OFF)
    again: Any = rig.runtime.issued[-1].directive
    assert isinstance(again, ReofferLine)
    assert again.trusted and again.work_id is None and again.retry == 0
    assert again.text == wrap.reoffer_answer(rig.runtime.tag, "t1")
    assert "nine" not in again.text                        # it names the answer; it does not repeat untrusted words
    rig.move(rig.runtime.issued[-1], S.SENT, S.OBSERVED, effect=rig.now)
    assert rig.task().told is Told.HEARD and rig.task().offers == 2


async def test_a_new_link_never_had_the_answer() -> None:
    rig = Rig()
    line = await _answered(rig)
    rig.move(line, S.SENT)
    rig.runtime.conn += 1
    rig.move(line, S.CUT_OFF)
    assert rig.answers[-1] is not line and rig.answers[-1].directive.text == line.directive.text


async def test_unheard_answer_expires_after_caller_turns() -> None:
    rig = Rig()
    line = await _answered(rig)
    for _ in range(3):
        assert rig.task().told is Told.READY
        rig.results.on_caller_turn(rig.now)
    assert rig.task().told is Told.GAVE_UP and line.settled


# ---- while it runs ----
async def test_progress_coalesced_and_bound() -> None:
    rig = Rig()
    run = await rig.running()
    for text in ("Looking.", "Still looking.", "Found two."):
        run.progress(text)
    await rig.turn()
    assert [event.text for event in rig.runtime.emitted(TaskProgress)] == ["Looking.", "Still looking.", "Found two."]
    assert [note.directive.text for note in rig.notes] == [wrap.progress("t1", "Looking.")]
    await rig.silence(3.0)
    assert [note.directive.text for note in rig.notes][1:] == [wrap.progress("t1", "Found two.")]
    note = rig.notes[0].directive
    assert isinstance(note, ProgressNote)
    assert (note.work_id, note.trusted, note.lifetime) == ("w1", False, "once") and note.key == rig.notes[1].directive.key
    run.progress("Found two.")
    await rig.silence(4.0)
    assert len(rig.notes) == 2                             # nothing changed
    assert rig.ledger.unanswered() == ("w1",)              # progress never closes the hand-off


async def test_progress_is_not_bound_to_a_function_call() -> None:
    rig = Rig(BIDI)
    run = await rig.running()
    run.progress("Looking.")
    await rig.turn()
    assert [note.directive.work_id for note in rig.notes] == [None] and not rig.works


async def test_a_running_tool_is_progress() -> None:
    rig = Rig()
    await rig.running()
    rig.write(status="running")
    await rig.silence(0.5)
    assert [note.directive.text for note in rig.notes] == [wrap.progress("t1", "booking the slot")]


async def test_spoken_update_at_update_after_s_reoffered_once_then_waiting_clip() -> None:
    clip = make_clip("One moment please.")
    rig = Rig(policy=BridgePolicy(waiting_clip=clip))
    await rig.running()
    await rig.silence(5.0)
    assert not rig.updates
    await rig.silence(1.5)
    (first,) = rig.updates
    line = first.directive
    assert isinstance(line, StatusLine) and line.trusted and line.text == wrap.status("t1", "")
    assert line.work_id == "w1" and rig.ledger.unanswered() == ("w1",)
    rig.move(first, S.SENT, S.FAILED)                      # accepted, and nothing was spoken
    assert len(rig.updates) == 2 and rig.updates[1].directive.work_id is None
    assert rig.runtime.journaled("status_reoffered")
    rig.move(rig.updates[1], S.SENT, S.FAILED)
    assert len(rig.updates) == 2 and not rig.runtime.clips
    await rig.silence(6.0)
    assert rig.runtime.clips == [(clip, "waiting")] and len(rig.updates) == 2


async def test_no_update_while_anyone_speaks_or_speech_is_owed() -> None:
    rig = Rig()
    await rig.running()
    await rig.silence(10.0, speech_owed=True)
    assert not rig.updates
    for _ in range(20):
        rig.runtime.advance(0.5)
        rig.floor(Floor.VOICE)
    assert not rig.updates


async def test_the_waiting_clip_is_made_by_the_speaker_ahead_of_time() -> None:
    made: list[str] = []

    async def speak(text: str) -> Clip:
        made.append(text)
        return make_clip(text)
    rig = Rig(speaker=speak)
    await rig.running()
    await rig.silence(8.0)
    assert made == [rig.policy.waiting_text] and not rig.runtime.clips
    await rig.silence(5.0)
    assert [clip.text for clip, _ in rig.runtime.clips] == made


async def test_updates_double_until_deadline() -> None:
    rig = Rig(policy=BridgePolicy(deadline_s=170))
    await rig.running()
    start, at = rig.now, []
    while rig.now - start < 169:
        before = len(rig.updates)
        await rig.silence(0.5)
        if len(rig.updates) > before:
            at.append(rig.now - start)
            rig.move(rig.updates[-1], S.SENT, S.OBSERVED, effect=rig.now)
    assert [round(value) for value in at] == [6, 26, 66, 146]
    await rig.advance(3.0)
    await rig.silence(200.0, step=5.0)
    assert len(rig.updates) == 4 and rig.task().status is TaskStatus.FAILED


async def test_max_updates_is_a_limit() -> None:
    rig = Rig(policy=BridgePolicy(max_updates=1))
    await rig.running()
    for _ in range(50):
        await rig.silence(1.0)
        if rig.updates and not rig.updates[-1].settled:
            rig.move(rig.updates[-1], S.SENT, S.OBSERVED, effect=rig.now)
    assert len(rig.updates) == 1


@pytest.mark.parametrize("name", ["openai/gpt-live-1.2", BIDI])
async def test_a_status_question_is_answered_from_the_ledger(name: str) -> None:
    rig = Rig(name)
    await rig.running()
    rig.write(status="running")
    rig.say("How is it going?")
    rig.call()
    await rig.advance(0.4)
    assert len(rig.runtime.emitted(StatusAsked)) == 1
    text = wrap.status("t1", "booking the slot")
    if name == BIDI:
        spoken = [work for work in rig.works if work.form == "spoken"]
        assert [(work.work_id, work.text) for work in spoken] == [("w2", text)]
    else:
        assert [(line.directive.work_id, line.directive.text) for line in rig.updates] == [("w2", text)]
        rig.move(rig.updates[0], S.SENT)
    assert "w2" not in rig.ledger.unanswered()


async def test_an_answer_replaces_an_update_that_has_not_left() -> None:
    rig = Rig()
    run = await rig.running()
    await rig.silence(7.0)
    run.answer("Thursday.")
    await rig.turn()
    assert rig.updates[0].settled and len(rig.answers) == 1
    assert not any(isinstance(op, AnswerWork) for op in rig.runtime.ops)


async def test_an_answer_is_spoken_when_the_agent_changed_the_stage() -> None:
    rig = Rig()
    run = await rig.running()
    decision = StageDecision(True, "booking", 1)
    call: Any = run.ctx.call
    call._handle = double(cast("Any", CallHandle), go_to_stage=decision)     # what the session would answer
    run.ctx.call.go_to_stage("booking")
    rig.runtime.set_view(stage_revision=1)
    run.answer("Now for the booking.")
    await rig.turn()
    assert len(rig.answers) == 1


# ---- answers without a receipt: judged by ear (I10) ----
async def _by_ear() -> Rig:
    """Two sibling calls answered in one message at a moment when nobody speaks."""
    async def look_up() -> str:
        return "free"
    rig = Rig(BIDI, real_gateway=True, tools=[make_tool("look_up", look_up, effect="read")])
    rig.floor(Floor.WORKING, voice_heard_at=rig.now - 3.0)           # the voice was heard before all this
    for id, sibling in ("ab", "ba"):
        rig.call(id, kind="tool", tool="look_up", siblings=(sibling,))
    await rig.advance(0.2)
    assert len(rig.runtime.ops) == 1 and rig.task().told is Told.SENT
    return rig


async def test_by_ear_audible_is_not_heard_until_it_was_played() -> None:
    rig = await _by_ear()
    began = rig.now
    for heard_at in (None, began - 1.0):                   # about to be played; only older audio was
        rig.runtime.advance(0.3)
        rig.floor(Floor.VOICE, voice_heard_at=heard_at)
        assert rig.task().told is Told.SENT and not rig.runtime.emitted(AnswerTold)
    rig.runtime.advance(0.3)
    rig.floor(Floor.VOICE, voice_heard_at=rig.now - 0.1)
    assert {task.told for task in rig.ledger.all if task.answer} == {Told.HEARD}
    told = rig.runtime.emitted(AnswerTold)[0]
    since = rig.results._waiting("t1", rig.now).since
    assert told.answer_ms == pytest.approx((rig.now - 0.1 - since) * 1000)


async def test_by_ear_audio_cut_before_it_played_is_offered_again() -> None:
    rig = await _by_ear()
    rig.runtime.advance(0.3)
    rig.floor(Floor.VOICE, voice_heard_at=None)
    await rig.silence(4.5)
    assert rig.answers and all(line.directive.work_id is None for line in rig.answers)
    assert len(rig.answers) == 2 and rig.task().told is Told.READY     # one re-offer for each of the two results
    assert not [event for event in rig.runtime.emitted(AnswerTold) if event.told == "heard"]


# ---- a bound line that was refused closes its id once ----
_REFUSED = Plan(Route.REFUSED, Strength.UNSUPPORTED, LatencyCost(LatencyClass.LOCAL))


async def test_an_answer_our_planner_refused_closes_its_id_at_the_provider() -> None:
    rig = Rig()
    rig.runtime.plan_for = lambda line: _REFUSED if line.work_id else DEFAULT_PLAN
    refused = await _refused(rig)
    assert [(work.work_id, work.form, work.text) for work in rig.works] == [("w1", "silent", wrap.REVISED)]
    assert not rig.ledger.unanswered()
    assert [line.directive.work_id for line in rig.answers] == ["w1", None]
    assert rig.answers[1].directive.text == refused.directive.text

    wire = Rig()                                           # the provider refused: the id is gone there
    await _refused(wire)
    assert not wire.works and not wire.ledger.unanswered()
    assert [line.directive.work_id for line in wire.answers] == ["w1", None]


async def _refused(rig: Rig) -> Any:
    run = await rig.running()
    run.answer("Thursday at nine is free.")
    await rig.turn()
    line = rig.answers[0]
    rig.move(line, S.REFUSED)
    return line


@pytest.mark.parametrize("ours", [True, False])
async def test_a_refused_status_line_closes_its_id_once(ours: bool) -> None:
    rig = Rig()
    if ours:
        rig.runtime.plan_for = lambda line: _REFUSED if line.work_id else DEFAULT_PLAN
    await rig.running()
    rig.say("How is it going?")
    rig.call()
    await rig.advance(0.4)
    rig.move(rig.updates[0], S.REFUSED)
    assert [(work.work_id, work.form) for work in rig.works] == ([("w2", "silent")] if ours else [])
    assert rig.ledger.unanswered() == ("w1",)
    assert [line.directive.work_id for line in rig.updates] == ["w2", None]


async def test_an_answer_heard_with_low_confidence_is_heard_once() -> None:
    rig = Rig()
    line = await _answered(rig)
    rig.move(line, S.SENT)
    assert rig.task().told is Told.SENT and not line.proven
    rig.move(line, S.OBSERVED, effect=rig.now, confidence="low")
    assert line.proven and rig.task().told is Told.HEARD and rig.task().offers == 1
    for _ in range(4):
        rig.results.on_caller_turn(rig.now)
    assert len(rig.runtime.issued) == 1 and [event.told for event in rig.runtime.emitted(AnswerTold)] == ["heard"]


async def test_the_answer_clock_runs_from_the_last_words_to_the_line_that_answers() -> None:
    rig = Rig()
    await rig.running("Book me in on Thursday.")
    await rig.silence(4.0)
    rig.say("No, on Friday.")
    said_at = rig.now
    await rig.silence(0.3, step=0.1)
    rig.call()                                             # the revision starts the clock again
    await rig.advance(0.4)
    rig.agent.runs[-1].answer("Friday is free.")
    await rig.turn()
    rig.move(rig.answers[-1], S.SENT, sent=rig.now)
    turns = rig.runtime.view().turns
    heard = [assistant("Let me check that.", said_at + 0.5), assistant("Friday is free.", rig.now + 1.0)]
    rig.runtime.set_view(turns=(*turns, *heard, assistant("Anything else?", rig.now + 4.0)))
    rig.move(rig.answers[-1], S.OBSERVED, effect=rig.now + 2.0)      # the match was complete later in the line
    [told] = rig.runtime.emitted(AnswerTold)
    assert told.answer_ms == pytest.approx((rig.now + 1.0 - said_at) * 1000)


async def test_the_answer_clock_in_a_line_that_was_under_way() -> None:
    """ "Let me check that. Friday is free." without a pause: the clock ends at the first words after the answer had left."""
    rig = Rig()
    rig.say("Is Friday free?")
    said_at = rig.now
    rig.call()
    await rig.advance(0.4)
    rig.agent.runs[-1].answer("Friday is free.")
    await rig.turn()
    sent = rig.now
    rig.move(rig.answers[-1], S.SENT, sent=sent)
    turns = rig.runtime.view().turns
    rig.runtime.set_view(turns=(*turns, assistant("Let me check that. Friday is free.", sent - 0.5)))
    rig.move(rig.answers[-1], S.OBSERVED, opportunity=sent + 0.6, effect=sent + 1.4)
    [told] = rig.runtime.emitted(AnswerTold)
    assert told.answer_ms == pytest.approx((sent + 0.6 - said_at) * 1000)


async def test_the_answer_clock_starts_when_a_caller_who_was_still_talking_ends() -> None:
    rig = Rig()
    rig.say("Book me in on Thursday", end=False)
    at = rig.now
    rig.runtime.set_floor(Floor.CALLER)
    rig.call()
    await rig.advance(2.0)
    rig.runtime.set_floor(Floor.WORKING, caller_quiet_s=0.0)
    rig.end_utterance("Book me in on Thursday", at)
    ended = rig.now
    rig.agent.runs[-1].answer("Thursday is booked.")
    await rig.advance(1.0)
    rig.move(rig.answers[-1], S.SENT, S.OBSERVED, effect=rig.now)
    assert rig.runtime.emitted(AnswerTold)[0].answer_ms == pytest.approx((rig.now - ended) * 1000)
