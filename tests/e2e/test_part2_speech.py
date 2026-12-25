"""What the caller hears when somebody interrupts: T30, T32, T33, T37, T55, T61, T63, T64, T69."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from easyv2v import Answer, ConversationView, ReceiptState, Tell
from easyv2v.events import (
    AnswerTold,
    AssistantStarted,
    BargeIn,
    CallerStopped,
    ClipPlayed,
    LinkRestored,
    OutputClosed,
    OutputReopened,
    Problem,
    SpeechResumed,
    SteerDropped,
)
from easyv2v.testing import (
    Fault,
    ScriptedBrain,
    ScriptedVoiceModel,
    Wait,
    assert_every_answer_told,
    assert_heard,
    assert_not_heard,
    assert_receipt,
    assert_steer_latency,
    assert_task,
    on_caller,
    on_stop_order,
)
from tests.e2e._kit2 import BIDI, DUPLEX, LIVE, TURN_BASED, calling, clip, in_order, story

pytestmark = pytest.mark.virtual_time


@pytest.mark.parametrize("like", [LIVE, BIDI, DUPLEX, TURN_BASED])
async def test_silence_beats_slow_model(like: str, tmp_path: Path) -> None:
    """The voice talks for 1.4 s more. The caller hears none of it."""
    model = ScriptedVoiceModel([on_caller("tell me").says(story(30)), *(
        [on_stop_order().keeps_talking(1_400)] if like == LIVE else [])], like=like)
    async with calling(tmp_path, model) as call:
        await call.caller.says("tell me everything")
        await call.caller.hears("four five")
        silenced_at, receipt = call.now, call.session.steer.silence("wrong topic")
        heard = call.caller.heard_text
        assert (await receipt).state is ReceiptState.ENFORCED
        await call.caller.quiet(for_s=2.9)
        assert call.caller.heard_text == heard
        await call.caller.quiet(for_s=8.0)
    told = model.truth[-1]
    if like != TURN_BASED:                                 # that one is cancelled at the provider
        assert told.ended_at is not None and call.at(told.ended_at) >= silenced_at + 1.4, "the voice went on"
    assert len(told.text.split()) > len(call.caller.heard_text.split())
    assert call.caller.heard_text == heard, "and nothing of that speech comes back later"
    assert_receipt(call.session, "silence", "enforced")
    assert_steer_latency(call.session, verb="silence", within_ms=200)
    assert len(call.events(OutputClosed)) == 1


@pytest.mark.parametrize("like", [LIVE, BIDI, DUPLEX])
async def test_backchannel_ducks_and_restores(like: str, tmp_path: Path) -> None:
    model = ScriptedVoiceModel([on_caller("tell me").says(story(20))], like=like)
    async with calling(tmp_path, model) as call:
        await call.caller.says("tell me everything")
        await call.caller.hears("three four")
        await call.caller.hums()
        await call.caller.hears("nineteen")
        await call.caller.quiet(for_s=2.0)
    assert [event.phase for event in call.events(BargeIn)] == ["ducked", "dismissed"]
    ducked = sum(record["data"]["ducked_ms"] for record in call.journal("audio_second"))
    flushed = sum(record["data"]["flushed_ms"] + record["data"]["fenced_ms"] for record in call.journal("audio_second"))
    assert 0 < ducked < 2_500 and flushed == 0
    assert call.caller.heard_text == story(20) and [turn.text for turn in call.report.turns if turn.who == "assistant"] == [
        story(20)]


async def test_model_never_yields_speech_resumes(tmp_path: Path) -> None:
    """The voice ignores the caller. 3 s after they stop, its next breath lets it through again."""
    model = ScriptedVoiceModel([on_caller("tell me").says(story(44)).keeps_talking(100, pause_ms=200),
                                on_caller("listen")], like=LIVE, faults=[Fault("never_yield")])
    async with calling(tmp_path, model) as call:
        await call.caller.says("tell me everything")
        await call.caller.hears("three four")
        await call.caller.says("please listen", over=True)
        stopped_at = call.now
        await call.until(lambda: call.events(SpeechResumed), "the speech resumes", limit_s=10.0)
        resumed_at = call.now
        await call.caller.quiet(for_s=10.0)
    assert [event.phase for event in call.events(BargeIn)] == ["ducked", "committed"]
    assert 3.0 <= resumed_at - stopped_at <= 5.0
    whole, heard = model.truth[-1].text.split(), call.caller.heard_text.split()
    assert whole == story(44).split()
    lost = [word for word in whole if word not in heard]
    before = heard.index(whole[whole.index(lost[0]) - 1]) + 1
    assert heard == [word for word in whole if word not in lost] and before >= 4 and heard[-1] == whole[-1]
    reported = call.events(SpeechResumed)[0].lost_text.split()
    assert in_order(reported, whole)
    assert abs(len(reported) - len(lost)) <= 1 and set(lost[1:-1]) <= set(reported), (reported, lost)


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_correct_sequence_and_runaway(like: str, tmp_path: Path) -> None:
    model = ScriptedVoiceModel([on_caller("refund").says(f"Your refund is approved and {story(20)}")], like=like)
    async with calling(tmp_path, model) as call:
        await call.caller.says("about my refund")
        await call.caller.hears("approved and")
        receipt = call.session.steer.correct("Refunds need a manager to sign.")
        heard = call.caller.heard_text
        assert (await receipt).state is ReceiptState.OBSERVED, receipt.why
        await call.caller.quiet(for_s=1.0)
    assert_not_heard(call.session, "three four")
    assert_heard(call.session, "Refunds need a manager to sign.")
    if like != LIVE:                                       # nothing to wait for: the fix itself interrupts
        assert call.sent("request_speech")[-1]["data"]["interrupt"] is True
        return
    assert call.caller.heard_text == f"{heard} Refunds need a manager to sign."
    stop, fix = call.sent("append_rule", text="Stop speaking")[0], call.sent("request_speech", text="need a manager")[0]
    acked = next(record for record in call.received("op_acked") if record["data"]["op_id"] == stop["data"]["op_id"])
    told = model.truth[0]
    assert stop["t"] < acked["t"] <= fix["t"] and told.ended_at is not None
    assert call.at(told.ended_at) + 0.03 <= fix["t"], "the fix waits for quiet as well"
    assert "need a manager" not in stop["data"]["text"] and "approved" not in stop["data"]["text"]


@pytest.mark.parametrize("profile", ["balanced", "strict"])
async def test_correct_sequence_and_runaway_when_the_stop_is_ignored(profile: str, tmp_path: Path) -> None:
    model = ScriptedVoiceModel([on_caller("refund").says(f"Your refund is approved and {story(44)}")], like=LIVE,
                               faults=[Fault("ignore_stop")])
    async with calling(tmp_path, model, profile=profile) as call:
        await call.caller.says("about my refund")
        await call.caller.hears("approved and")
        issued_at, receipt = call.now, call.session.steer.correct("Refunds need a manager to sign.")
        if profile == "balanced":
            await call.until(lambda: call.events(Problem, code="runaway"), "the runaway is noticed", limit_s=10.0)
            assert 6.0 <= call.now - issued_at <= 6.5
            assert call.events(OutputReopened)
            await receipt
            assert not call.events(LinkRestored)
        else:
            await call.until(lambda: call.events(LinkRestored), "a new provider session", limit_s=10.0)
            assert call.events(LinkRestored)[0].how == "rebase" and 6.0 <= call.now - issued_at <= 9.0
            await call.caller.hears("need a manager")
            assert (await receipt).state is ReceiptState.OBSERVED, receipt.why
            assert_not_heard(call.session, "one two three")
        await call.caller.quiet(for_s=2.0)


async def test_stale_speech_does_not_commit_turn(tmp_path: Path) -> None:
    """The voice goes on with its old sentence for 1.4 s after the barge-in. That is no answer to the new words."""
    brain = ScriptedBrain(Wait(1.0), Answer("Friday at three is free."))
    model = ScriptedVoiceModel([on_caller("tell me").says(story(30))], like=LIVE)
    async with calling(tmp_path, model, agent=brain) as call:
        await call.caller.says("tell me everything")
        await call.caller.hears("four five")
        talking = asyncio.ensure_future(call.caller.says("book friday", over=True))
        await call.caller.quiet(for_s=0.5)
        note = call.session.steer.note("The caller is a premium member.")
        await talking
        stopped_at = call.now
        await call.caller.hears("friday at three")
        await call.caller.quiet(for_s=1.0)
    stale = model.truth[0]
    assert stale.ended_at is not None and call.at(stale.ended_at) > stopped_at, "the old sentence outlasts the caller"
    handed = call.received("work_call")
    wrote = call.sent(text="premium member")
    assert len(handed) == 1 and wrote and wrote[0]["t"] > handed[0]["t"], "the note waits for the hand-off"
    assert note.state is ReceiptState.DELIVERED and not note.forced
    assert_task(call.session, "t1", origin="handoff", told="heard")
    assert "premium" not in call.caller.heard_text


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_nothing_spoken_into_closed_gate(like: str, tmp_path: Path) -> None:
    """The answer is ready while a clip plays. It waits, and is said once."""
    brain, notice = ScriptedBrain(Wait(3.0), Answer("Friday at three is free.")), clip(story(20), "notice")
    async with calling(tmp_path, ScriptedVoiceModel(like=like), agent=brain) as call:
        await call.caller.says("please book me for friday")
        await call.caller.hears("check that")
        await call.caller.quiet(for_s=0.5)
        receipt = call.session.steer.say(notice, when="now")
        await call.until(lambda: call.report.tasks and call.report.tasks[0].answer, "the answer is there")
        assert not receipt.settled, "the clip must still be playing"
        await call.caller.hears("friday at three")
        await call.caller.quiet(for_s=6.0)
    played = call.events(ClipPlayed)[0]
    assert (played.fraction, played.confirmed) == (1.0, True)
    asked = [record for record in call.sent("answer_work", "request_speech") if "Friday at three" in str(record["data"])]
    assert len(asked) == 1 and asked[0]["t"] >= played.at - 0.05
    assert [(event.told, event.offers) for event in call.events(AnswerTold)] == [("heard", 1)]
    assert call.caller.heard_text.lower().count("friday at three") == 1


async def test_silence_survives_breath_pause(tmp_path: Path) -> None:
    """The next sentence of the monologue begins before the stop order has landed, so it stays unheard."""
    model = ScriptedVoiceModel([on_caller("tell me").says(story(20)).keeps_talking(100, pause_ms=500),
                                on_caller("hello").says("I am back again.")], like=LIVE,
                               faults=[Fault("late_ack", ms=1_500)])
    async with calling(tmp_path, model) as call:
        await call.caller.says("tell me everything")
        await call.caller.hears("eight")                   # the pause comes after ten words
        await call.session.steer.silence()
        silenced_at, heard = call.now, call.caller.heard_text
        await call.until(lambda: call.events(OutputReopened) or call.now > silenced_at + 2.9, "")
        assert call.caller.heard_text == heard
        await call.caller.says("hello")
        await call.caller.hears("back again")
    stop = call.sent("append_rule", text="Stop speaking")[0]
    acked = next(record for record in call.received("op_acked") if record["data"]["op_id"] == stop["data"]["op_id"])
    assert model.truth[0].text.split()[-1] in story(20).split()[11:], "it said more after its breath"
    assert acked["t"] - stop["t"] > 1.5
    assert call.caller.heard_text == f"{heard} I am back again."


async def test_fast_answer_in_same_segment_is_observed(tmp_path: Path) -> None:
    """The answer lands during "let me check" and is said without a pause: one stretch of speech, one offer."""
    ack = "Let me check that for you, it will only take one little moment of your time."
    model = ScriptedVoiceModel([on_caller("friday").hands_off(ack=ack)], like=LIVE)
    async with calling(tmp_path, model, agent=ScriptedBrain(Wait(2.0), Answer("Friday at three is free."))) as call:
        await call.caller.says("please book me for friday")
        await call.caller.hears("friday at three is free")
        await call.caller.quiet(for_s=8.0)
    assert len(call.events(AssistantStarted)) == 1, "one segment"
    assert_receipt(call.session, "answer", "observed")
    assert [(event.told, event.offers) for event in call.events(AnswerTold)] == [("heard", 1)]
    assert call.caller.heard_text == f"{ack} Friday at three is free."
    assert_every_answer_told(call.session)


async def test_cough_is_dismissed_and_speech_resumes(tmp_path: Path) -> None:
    issued: list[str] = []

    def director(view: ConversationView) -> Tell | None:
        if issued:
            return None
        issued.append(view.last_caller)
        return Tell("Parking is free on Friday.")

    # The voice breathes for 200 ms after 15 words: 1.1 s after the end of the cough.
    model = ScriptedVoiceModel([on_caller("tell me").says(story(30)).keeps_talking(100, pause_ms=200)], like=LIVE)
    async with calling(tmp_path, model, directors=[director]) as call:
        await call.caller.says("tell me everything")
        await call.caller.hears("nine")
        before = call.session.view.revision
        await call.caller.coughs(600)
        await call.until(lambda: call.events(SpeechResumed), "the speech goes on", limit_s=3.0)
        assert call.session.view.revision == before
        await call.caller.hears("parking is free on friday")
        await call.caller.quiet(for_s=2.0)
    assert [event.phase for event in call.events(BargeIn)] == ["ducked", "committed", "dismissed"]
    dismissed = call.events(BargeIn, phase="dismissed")[0]
    assert 0 < dismissed.at - call.events(CallerStopped)[-1].at <= 0.82, "0.8 s after the end of the noise"
    assert call.events(SpeechResumed)[0].at - dismissed.at <= 0.5, "at the next breath"
    assert not call.events(SteerDropped) and len(issued) == 1
    heard = call.caller.heard_text
    assert story(9) in heard and heard.endswith(f"{story(14, 16)} Parking is free on Friday.")
    assert_receipt(call.session, "tell", "observed")
