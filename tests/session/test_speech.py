"""The speech sequences of 6.5, with the real components, a virtual clock and a model fed by hand."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from easyv2v.audio.formats import Clip
from easyv2v.events import (
    AssistantSaid,
    BargeIn,
    ClipPlayed,
    ClipReplayed,
    ModelStuck,
    OutputClosed,
    OutputReopened,
    Problem,
    SpeechResumed,
    SpeechUntranscribed,
    ToolDenied,
)
from easyv2v.models import protocol as p
from easyv2v.playback.gate import ClaimKind
from easyv2v.steering.directives import Say, mentions
from easyv2v.steering.receipts import ReceiptState
from easyv2v.steering.stages import Stage
from easyv2v.text import estimate_tokens
from easyv2v.transports.protocol import KeyPressed
from tests.session.kit import Call, calling, codes, speaker
from tests.support import make_clip, make_row

pytestmark = pytest.mark.virtual_time

LIVE, BIDI, DUPLEX, TURNS = ("openai/gpt-live-1.2", "gemini/gemini-live-1", "gemini/gemini-live-duplex-1",
                             "scripted/turn-based")
LONG = "we are open from nine to five on every weekday and from ten to two on most of the saturdays in spring"


def phases(call: Call) -> list[str]:
    return [event.phase for event in call.got(BargeIn)]


def notes(call: Call) -> list[str]:
    return [op.text for op in call.ops(p.AppendFact) if "heard only" in op.text]


# ---- barge-in ------------------------------------------------------------------------------------------------
async def test_barge_in_sequence_duck_then_flush() -> None:
    async with calling(LIVE) as call:
        call.voice.say(LONG)
        await asyncio.sleep(2.0)
        started = call.now
        call.caller.starts()
        assert phases(call)[:1] == [] and call.core.parts.player.gate.gain_db() == -15.0         # in the same step
        await asyncio.sleep(0.25)
        assert phases(call) == ["ducked"]
        await call.until(lambda: "committed" in phases(call))
        assert call.now - started == pytest.approx(0.32, abs=0.03)
        assert call.core.parts.player.gate.gain_db() == 0.0
        said = call.got(AssistantSaid)[-1]
        assert said.interrupted and LONG.startswith(said.text)
        heard = call.played
        assert call.core.parts.player.producing                       # it still speaks, and nobody hears it
        await asyncio.sleep(1.0)
        assert call.played == heard
        call.voice.shut_up()
        call.caller.words("what about sundays")
        call.caller.stops()
        assert not call.ops(p.CancelGeneration)                       # it yields by itself; it is not told
        await asyncio.sleep(1.0)
        assert not notes(call)
        call.voice.say("closed on sundays")
        await asyncio.sleep(2.0)
        assert call.played.endswith("closed on sundays")              # from the first syllable
        assert len(notes(call)) == 1 and said.text.split()[-2] in notes(call)[0]
        assert not codes(call)


async def test_barge_in_commits_at_once_on_words() -> None:
    async with calling(LIVE) as call:
        call.voice.say(LONG)
        await asyncio.sleep(2.0)
        call.caller.starts()
        await asyncio.sleep(0.1)
        call.caller.words("wait a moment please")
        await asyncio.sleep(0.02)
        assert phases(call) == ["ducked", "committed"]


async def test_backchannel_dismissed() -> None:
    async with calling(LIVE) as call:
        call.voice.say(LONG)
        await asyncio.sleep(2.0)
        call.caller.starts()
        await asyncio.sleep(0.2)
        call.caller.words("mm-hm")
        await asyncio.sleep(0.4)                                      # past 320 ms: only "mm-hm" moves the threshold to 700
        assert phases(call) == ["ducked"]
        call.caller.stops()
        await asyncio.sleep(0.1)
        assert phases(call) == ["ducked", "dismissed"]
        await asyncio.sleep(10)
        assert call.played == LONG                                    # nothing was lost
        assert call.core.floor().caller_rev == 0


async def test_backchannel_that_goes_on_is_a_barge_in() -> None:
    async with calling(LIVE) as call:
        call.voice.say(LONG)
        await asyncio.sleep(2.0)
        started = call.now
        call.caller.starts()
        await asyncio.sleep(0.2)
        call.caller.words("mm-hm")
        assert await call.until(lambda: "committed" in phases(call)) - started == pytest.approx(0.7, abs=0.03)


async def test_a_short_hum_is_no_barge_in_while_the_detector_is_still_on() -> None:
    async with calling(LIVE) as call:
        call.voice.say(LONG)
        await asyncio.sleep(2.0)
        call.caller.starts()
        until = call.now + 0.25
        call.core.last_voiced = lambda: min(call.now, until)
        await asyncio.sleep(0.45)                                     # the detector needs 200 ms of quiet to say so
        assert phases(call) == ["ducked"]
        call.caller.stops()
        await asyncio.sleep(0.05)
        assert phases(call) == ["ducked", "dismissed"]
        call.caller.starts()                                          # and with a pause between words it is one
        paused = call.now
        call.core.last_voiced = lambda: call.now if call.now - paused > 0.4 else min(call.now, paused + 0.2)
        assert await call.until(lambda: "committed" in phases(call)) - paused == pytest.approx(0.44, abs=0.04)


async def test_noise_dismissed_after_barge_dismiss_ms() -> None:
    async with calling(LIVE) as call:
        call.voice.say(LONG)
        await asyncio.sleep(2.0)
        call.caller.starts()                                          # a cough: energy, and never a word
        await asyncio.sleep(0.5)
        call.caller.stops()
        stopped = call.now
        assert phases(call) == ["ducked", "committed"]
        assert await call.until(lambda: "dismissed" in phases(call)) - stopped == pytest.approx(0.8, abs=0.03)
        call.voice.shut_up(at_once=True)                                          # a breath ...
        await asyncio.sleep(0.12)
        call.voice.say("and by appointment")                          # ... and the same reply goes on
        await asyncio.sleep(2.0)
        assert call.played.endswith("and by appointment")
        assert len(call.got(SpeechResumed)) == 1
        assert call.core.floor().caller_rev == 0


async def test_caller_rev_only_from_transcripts() -> None:
    async with calling(LIVE) as call:
        call.voice.say(LONG)
        await asyncio.sleep(1.0)
        call.caller.starts()
        await asyncio.sleep(0.5)
        assert "committed" in phases(call) and call.core.floor().caller_rev == 0
        call.caller.words("hang on")
        await asyncio.sleep(0.02)
        assert call.core.floor().caller_rev == 1


async def test_resume_rule_after_yield_cap() -> None:
    async with calling(LIVE) as call:
        call.voice.say(LONG, ms_per_word=600)
        await asyncio.sleep(2.0)
        await call.caller.says("what about sundays")
        assert "committed" in phases(call)
        stopped, heard = call.now, call.played
        await asyncio.sleep(2.9)
        assert call.played == heard
        await asyncio.sleep(0.2)
        call.voice.shut_up(at_once=True)
        await asyncio.sleep(0.1)                                      # a dip: at least resume_dip_ms
        call.voice.say("so that was all")
        await call.until(lambda: call.got(SpeechResumed))
        assert call.now - stopped < 3.5
        assert call.got(SpeechResumed)[0].lost_text.strip()
        await asyncio.sleep(2.0)
        assert call.played.endswith("so that was all")


async def test_barge_in_flush_on_server_and_new_generation_fences_older() -> None:
    async with calling(BIDI) as call:                                 # the server says "interrupted"
        generation = call.voice.say(LONG, end=False)
        await asyncio.sleep(2.0)
        call.caller.starts()
        await asyncio.sleep(0.5)
        assert phases(call) == ["ducked"]                             # no cut on our own detector alone
        assert generation is not None
        call.link.feed(p.GenerationEnded(generation, "interrupted"))
        await asyncio.sleep(0.02)
        assert phases(call) == ["ducked", "committed"]
        assert call.got(AssistantSaid)[-1].interrupted
        call.voice.say("sure go ahead")                               # a new answer is never swallowed
        await asyncio.sleep(1.5)
        assert call.played.endswith("sure go ahead")
    async with calling(BIDI) as call:                                 # the server thinks it has finished, and says nothing
        call.voice.say(LONG)
        await asyncio.sleep(2.0)
        await call.caller.says("what about sundays")
        heard = call.played
        call.voice.say("closed on sundays")
        await asyncio.sleep(1.5)
        assert call.played.removeprefix(heard).split()[-3:] == ["closed", "on", "sundays"]
        assert phases(call) == ["ducked", "committed"] and call.got(AssistantSaid)[0].interrupted
    async with calling(BIDI) as call:                                 # no caller speech between: nothing is cut
        call.voice.say("let me look that up for you")
        await asyncio.sleep(0.5)
        call.voice.say("friday is free")
        await asyncio.sleep(5.0)
        assert call.played == "let me look that up for you friday is free"
        assert not phases(call)
    async with calling(BIDI) as call:                                 # neither signal within 2 s: it was noise
        call.voice.say(LONG)
        await asyncio.sleep(2.0)
        started = call.now
        call.caller.starts()
        await asyncio.sleep(0.4)
        call.caller.stops()
        assert await call.until(lambda: phases(call)[-1] == "dismissed") - started == pytest.approx(2.0, abs=0.05)
        assert not codes(call)


async def test_late_interrupted_does_not_touch_the_newer_answer() -> None:
    async with calling(BIDI) as call:
        old = call.voice.say(LONG, end=False)
        await asyncio.sleep(1.0)
        call.voice.say("a newer answer")
        assert old is not None
        call.link.feed(p.GenerationEnded(old, "interrupted"))
        await asyncio.sleep(9.0)
        assert call.played.endswith("a newer answer")


async def test_barge_in_duck_only() -> None:
    async with calling(DUPLEX) as call:
        call.voice.say(LONG)
        await asyncio.sleep(2.0)
        call.caller.starts()
        await asyncio.sleep(0.3)
        call.caller.words("yes that is good to know")                 # words alone do not cut here
        await asyncio.sleep(0.6)
        call.caller.stops()
        await asyncio.sleep(0.05)
        assert phases(call) == ["ducked", "dismissed"]
        started = call.now
        call.caller.starts()
        await call.until(lambda: phases(call)[-1] == "committed")
        assert call.now - started == pytest.approx(call.row.behaviour.barge_confirm_ms.value / 1000, abs=0.03)
        assert not call.ops(object)


async def test_barge_in_turn_based_cancel_truncate() -> None:
    async with calling(TURNS) as call:
        generation = call.voice.say(LONG)
        await asyncio.sleep(2.0)
        await call.caller.says("what about sundays")
        cancel, truncate = [op for op in call.ops(object) if isinstance(op, p.CancelGeneration | p.TruncateHistory)]
        assert isinstance(cancel, p.CancelGeneration) and isinstance(truncate, p.TruncateHistory)
        assert truncate.generation == generation
        assert truncate.heard_ms == pytest.approx(len(call.played.split()) * 300, abs=300)
        call.voice.say("closed on sundays")
        await asyncio.sleep(1.5)
        assert call.played.endswith("closed on sundays")
        assert not notes(call)                                        # the truncation is native


async def test_half_duplex_has_no_voice_barge_in_but_a_key() -> None:
    async with calling(LIVE, transport_options={"echo": "open"}) as call:
        call.voice.say(LONG)
        await asyncio.sleep(1.0)
        assert call.core.deaf and call.core.feed_silence
        call.caller.starts()
        await asyncio.sleep(0.5)
        assert not phases(call)
        call.transport.feed(KeyPressed("interrupt"))
        await asyncio.sleep(0.02)
        assert [event.owner for event in call.got(OutputClosed)] == ["key"]


# ---- silence -------------------------------------------------------------------------------------------------
async def test_silence_now_is_synchronous_and_enforced() -> None:
    for row in (LIVE, BIDI, DUPLEX, TURNS):
        async with calling(row) as call:
            call.voice.say(LONG)
            await asyncio.sleep(2.0)
            written = call.transport.playhead().epoch
            receipt = call.session.steer.silence("enough")
            assert receipt.state is ReceiptState.ENFORCED              # before the call returned
            assert call.transport.playhead().epoch == written + 1
            assert call.core.parts.player.gate.state() == "closed"
            heard = call.played
            await asyncio.sleep(1.0)
            assert call.played == heard
            assert call.got(OutputClosed)[0].owner == f"silence:{receipt.id}"
            assert not codes(call)


async def test_silence_sends_constant_stop_order_and_reopens_after_its_ack() -> None:
    async with calling(LIVE, ack=False) as call:
        call.voice.say(LONG)
        await asyncio.sleep(1.5)
        call.session.steer.silence()
        await asyncio.sleep(0.02)
        order, = call.ops(p.AppendRule)
        assert "Stop speaking" in order.text and not any(word in order.text for word in ("weekday", "nine"))
        call.voice.shut_up(at_once=True)
        await asyncio.sleep(0.5)
        call.voice.say("because we")                                   # it only paused for breath: not acknowledged yet
        await asyncio.sleep(1.0)
        assert "because" not in call.played and not call.got(OutputReopened)
        call.link.ack(order.op_id)
        await asyncio.sleep(0.5)
        assert not call.got(OutputReopened)                            # the ack alone does not reopen it
        call.voice.say("sorry go on")
        await asyncio.sleep(1.5)
        assert call.got(OutputReopened) and call.played.endswith("sorry go on")
    async with calling(LIVE, ack=False) as call:                       # nothing can mute the agent for good
        call.session.steer.silence()
        closed = call.now
        assert await call.until(lambda: call.got(OutputReopened)) - closed == pytest.approx(3.0, abs=0.05)
        assert not call.core.parts.player.gate.effective()


async def test_no_note_about_lost_speech_when_nothing_was_heard() -> None:
    async with calling(LIVE) as call:
        call.voice.say(LONG)
        await call.until(lambda: call.core.parts.player.producing)
        await asyncio.sleep(0.1)
        call.session.steer.silence("enough")
        await asyncio.sleep(0.5)
        call.voice.shut_up(at_once=True)
        await asyncio.sleep(0.5)
        call.voice.say("how can I help")
        await asyncio.sleep(2.0)
        assert not notes(call) and call.played == "how can I help"
        call.session.steer.say(make_clip(NOTICE))                     # nor about a recording that never sounded
        await asyncio.sleep(0.02)
        call.session.steer.silence("enough")
        await asyncio.sleep(0.5)
        call.voice.say("how can I help")
        await asyncio.sleep(2.0)
        assert not notes(call)


async def test_silence_without_text_channel_reopens_after_caller_speech() -> None:
    async with calling(DUPLEX) as call:
        call.voice.say("one two three")
        await asyncio.sleep(0.5)
        receipt = call.session.steer.silence()
        await asyncio.sleep(1.0)
        call.voice.say("four five")                                    # the caller has not said anything
        await asyncio.sleep(0.8)
        assert not call.got(OutputReopened)
        await call.caller.says("go on then", seconds=0.3)
        await asyncio.sleep(0.2)
        call.voice.say("six seven")
        await asyncio.sleep(1.0)
        assert call.got(OutputReopened) and call.played.endswith("six seven") and "four" not in call.played
        assert "cannot be told to stop" in receipt.evidence[-1].text


async def test_silence_until_resume_outlives_its_claims() -> None:
    async with calling(LIVE) as call:
        call.session.steer.silence(until="resume")
        call.voice.say(LONG)
        await asyncio.sleep(75.0)
        assert call.core.parts.player.gate.state() == "closed" and not call.got(OutputReopened)
        call.voice.say("quietly said")
        await asyncio.sleep(0.2)
        call.session.steer.resume()
        assert call.core.parts.player.gate.state() == "open"
        await asyncio.sleep(1.0)
        assert call.played == ""                                       # speech that began while it was closed stays fenced
        call.voice.say("here again")
        await asyncio.sleep(1.0)
        assert call.played == "here again"


# ---- correct -------------------------------------------------------------------------------------------------
async def test_correct_waits_for_ack_and_quiet_and_uses_correction_via() -> None:
    async with calling(LIVE, ack=False) as call:
        call.voice.say(LONG)
        await asyncio.sleep(1.5)
        receipt = call.session.steer.correct("We close at four on Fridays.")
        assert call.core.parts.player.gate.state() == "closed"
        await asyncio.sleep(0.1)
        order, = call.ops(p.AppendRule)
        call.link.ack(order.op_id)
        await asyncio.sleep(0.3)
        assert not call.ops(p.RequestSpeech)                           # acknowledged, but it still talks
        call.voice.shut_up(at_once=True)
        await asyncio.sleep(0.03)
        assert not call.ops(p.RequestSpeech)
        await asyncio.sleep(0.1)
        fix, = call.ops(p.RequestSpeech)                               # row: correction_via == "speech"
        assert "close at four on Fridays" in fix.text
        assert "weekday" not in fix.text                               # what was heard goes separately, on the fact channel
        call.voice.say("not yet")
        await asyncio.sleep(0.7)
        assert "not yet" not in call.played                            # the fix is not acknowledged
        call.voice.shut_up(at_once=True)
        call.link.ack(fix.op_id)
        await asyncio.sleep(0.6)
        call.voice.say("sorry we close at four on fridays")
        await asyncio.sleep(3.5)
        assert call.played.endswith("sorry we close at four on fridays")
        assert receipt.state is ReceiptState.OBSERVED
        assert not codes(call)
    async with calling(BIDI) as call:                                  # no stop order: the fix interrupts, and says what was heard
        call.voice.say(LONG)
        await asyncio.sleep(1.5)
        receipt = call.session.steer.correct("We close at four on Fridays.")
        await asyncio.sleep(0.02)
        fix, = call.ops(p.RequestSpeech)
        assert fix.interrupt and "close at four" in fix.text
        said, asked = fix.text.split("Say this to the caller", 1)      # the quote is ours, and nobody is to say it
        assert 'The caller heard only: "we are' in said and "heard only" not in asked
        call.voice.say("sorry we close at four on fridays")
        await asyncio.sleep(3.5)
        assert receipt.state is ReceiptState.OBSERVED


async def test_correct_continues_when_the_stop_order_is_not_acknowledged() -> None:
    row = make_row(LIVE, stuck_ack_s=2.0)
    async with calling(row, ack=False) as call:
        call.voice.say("one two three")
        await asyncio.sleep(0.5)
        call.session.steer.correct("Four.")
        await asyncio.sleep(1.9)
        assert not call.ops(p.RequestSpeech)
        await asyncio.sleep(0.3)
        assert call.ops(p.RequestSpeech) and call.got(ModelStuck)


async def test_correct_with_a_clip_is_exact() -> None:
    async with calling(LIVE) as call:
        call.voice.say(LONG)
        await asyncio.sleep(1.5)
        receipt = call.session.steer.correct("We close at four.", clip=make_clip("we close at four"))
        await asyncio.sleep(0.6)
        assert not receipt.settled
        await asyncio.sleep(1.5)
        assert receipt.state is ReceiptState.ENFORCED and call.played.endswith("we close at four")


async def test_runaway_reopen_or_rebase() -> None:
    async with calling(LIVE, ack=True) as call:                        # "reopen"
        call.voice.say(LONG * 3, ms_per_word=600)
        await asyncio.sleep(1.5)
        call.session.steer.correct("Four.")
        asked = call.now
        await call.until(lambda: [event for event in call.got(Problem) if event.code == "runaway"])
        assert call.now - asked == pytest.approx(call.row.behaviour.runaway_after_s.value, abs=0.1)
        await asyncio.sleep(0.05)
        assert call.core.parts.player.gate.state() == "open" and call.ops(p.RequestSpeech)
        assert len(call.model.links) == 1
    async with calling(LIVE, profile="strict") as call:                # "rebase"
        call.voice.say(LONG * 3, ms_per_word=600)
        await asyncio.sleep(1.5)
        call.session.steer.correct("We close at four.")
        await call.until(lambda: len(call.model.links) == 2)
        call.voice.shut_up(at_once=True)
        await asyncio.sleep(0.5)
        seed = str(call.link.setup)
        assert "every weekday and from ten" not in seed                # only what was heard
        assert [op for op in call.link.ops if isinstance(op, p.RequestSpeech) and "close at four" in op.text]
        call.voice.say("we close at four")
        await asyncio.sleep(3.0)
        assert call.played.endswith("we close at four")


# ---- clips ---------------------------------------------------------------------------------------------------
NOTICE = "this call is recorded for training"


async def test_clip_sequence_interruptible_and_not() -> None:
    async with calling(LIVE) as call:
        clip = make_clip(NOTICE)
        receipt = call.session.steer.say(clip)
        await asyncio.sleep(0.9)
        assert receipt.state == "playing" and call.core.parts.player.gate.state() == "exclusive"
        call.voice.say("behind the gate")                              # model audio is fenced throughout
        assert not call.core.feed_silence
        await call.caller.says("who is this please")
        await asyncio.sleep(0.1)
        assert receipt.state is ReceiptState.CANCELLED
        played, = call.got(ClipPlayed)
        assert 0.0 < played.fraction < 1.0 and not played.confirmed
        assert not call.session.view.heard(clip)
        await asyncio.sleep(1.5)
        assert not notes(call)                                         # the line is quiet: a note now would be read out
        call.voice.say("this is bright dental")
        await asyncio.sleep(1.5)
        assert "training" not in notes(call)[0] and "this call" in notes(call)[0]
    async with calling(LIVE) as call:
        clip = make_clip(NOTICE)
        receipt = call.session._core.issue(Say(clip, interruptible=False))
        await asyncio.sleep(0.5)
        assert call.core.feed_silence and not call.core.deaf           # the model must not answer; we still notice
        await call.caller.says("who is this please")
        await asyncio.sleep(2.0)
        assert receipt.state is ReceiptState.ENFORCED and call.played == NOTICE
        told = [op.text for op in call.ops(p.AppendRule)]
        assert len(told) == 1 and NOTICE in told[0]                    # a trusted clip: on the rule channel
        call.voice.say("how can I help")
        await asyncio.sleep(2.0)
        assert call.played.endswith("how can I help")


async def test_untrusted_clip_text_never_on_the_rule_channel() -> None:
    async with calling(LIVE) as call:
        call.session.steer.say(make_clip(NOTICE, trusted=False))
        await asyncio.sleep(4.0)
        assert not call.ops(p.AppendRule)
        assert [op for op in call.ops(p.AppendFact) if NOTICE in op.text]


async def test_say_text_is_synthesised_first() -> None:
    async with calling(LIVE, speaker=speaker) as call:
        receipt = call.session.steer.say("one moment please")
        await asyncio.sleep(3.0)
        assert receipt.state is ReceiptState.ENFORCED and call.played == "one moment please"

    async def broken(text: str) -> Any:
        raise OSError("no audio today")
    async with calling(LIVE, speaker=broken) as call:
        receipt = call.session.steer.say("one moment please")
        await asyncio.sleep(1.0)
        assert receipt.state is ReceiptState.REFUSED and "no audio today" in receipt.why


async def test_a_clip_without_audio_is_synthesised_and_keeps_its_name() -> None:
    line = Clip("Your code is 4 1 7.")
    async with calling(LIVE, speaker=speaker) as call:
        receipt = call.session.steer.say(line)
        await asyncio.sleep(5.0)
        assert receipt.proven and call.played == line.text and call.session.view.heard(line.id)
    async with calling(LIVE) as call:
        receipt = call.session.steer.issue(Say(line))
        assert receipt.state is ReceiptState.REFUSED and "E404" in receipt.why
    assert call.played == ""


async def test_correct_with_a_clip_that_has_to_be_made_first() -> None:
    line = Clip("we close at four")

    async def slow(text: str) -> Clip:
        await asyncio.sleep(1.0)
        if fails:
            raise OSError("no audio today")
        return await speaker(text)
    for row, fails in ((LIVE, False), (LIVE, True), (DUPLEX, False), (TURNS, False), (TURNS, True)):
        async with calling(row, speaker=slow) as call:
            call.voice.say(LONG)
            await asyncio.sleep(1.5)
            receipt = call.session.steer.correct("We close at four.", clip=line)
            heard = call.played
            call.voice.shut_up(at_once=True)
            await asyncio.sleep(0.5)
            call.voice.say("so as I said")                             # a new onset does not get in before the correction
            await asyncio.sleep(0.4)
            assert call.played == heard and call.core.parts.player.gate.state() == "closed"
            await asyncio.sleep(4.0)
            assert receipt.proven is not fails and call.played.endswith("we close at four") is not fails
            call.voice.say("anything else today")
            await asyncio.sleep(3.0)
            assert call.played.endswith("anything else today") and not codes(call)


async def test_a_lost_link_ends_the_generation_that_was_open() -> None:
    async with calling(BIDI) as call:
        call.voice.say("one two three four five six seven eight", end=False)
        await asyncio.sleep(0.3)
        assert call.core.parts.player.producing
        call.link.drop()
        await asyncio.sleep(3.0)
        floor = call.core.floor()
        assert not floor.voice_audible and not floor.model_speaking and not call.core.parts.player.producing
        assert call.played == "one two three four five six seven eight"    # what had arrived still plays


async def test_clip_enforced_only_on_confirmed_report() -> None:
    clip = make_clip(NOTICE)
    async with calling(LIVE) as call:
        receipt = call.session.steer.say(clip)
        end = clip.format.ms_for(len(clip.pcm)) / 1000
        await asyncio.sleep(end - 0.1)
        assert not receipt.settled
        await call.until(lambda: receipt.settled)
        assert receipt.state is ReceiptState.ENFORCED and call.played == NOTICE
        assert [(event.fraction, event.confirmed) for event in call.got(ClipPlayed)] == [(1.0, True)]
        assert call.session.view.heard(clip)
    async with calling(LIVE, transport_options={"precision": "clock"}) as call:       # a guess is no confirmation
        receipt = call.session.steer.say(clip)
        await asyncio.sleep(end + 1.0)
        assert not receipt.proven and not call.session.view.heard(clip)


async def test_clip_stalled_is_inconclusive() -> None:
    clip = make_clip(NOTICE)
    async with calling(LIVE, transport_options={"faults": ("stall_playhead",)}) as call:
        receipt = call.session.steer.say(clip)
        length = clip.format.ms_for(len(clip.pcm)) / 1000
        started = call.now
        await call.until(lambda: receipt.settled)
        assert call.now - started == pytest.approx(length + 5.0, abs=0.2)
        assert receipt.state is ReceiptState.INCONCLUSIVE
        assert not call.session.view.heard(clip) and not call.got(ClipPlayed)[0].confirmed
        await asyncio.sleep(0.1)
        assert call.core.parts.player.gate.state() == "open"


async def test_after_heard_clip_replayed_twice_at_most() -> None:
    clip = make_clip(NOTICE)
    async with calling(BIDI, stages=[Stage("consent", tools="all", after_heard=[clip])]) as call:
        def deny() -> None:
            call.core.emit(ToolDenied(name="book", rule="stage", reason="not heard", call_id="c1"))
        for attempt in (1, 2, 3):
            deny()
            deny()                                                     # while it waits or plays, it is not issued again
            await asyncio.sleep(0.6)
            await call.caller.says("yes yes go on")
            await asyncio.sleep(6.0)
            replayed = call.got(ClipReplayed)
            assert [event.attempt for event in replayed] == [1, 2][:attempt]
        says = [receipt for receipt in call.core.parts.receipts._receipts.values() if isinstance(receipt.directive, Say)]
        assert [(item.directive.replay_of, item.directive.interruptible) for item in says if isinstance(item.directive, Say)] == [
            (clip.id, True), (clip.id, False)]
        assert says[1].state is ReceiptState.ENFORCED and call.session.view.heard(clip)


# ---- untranscribed speech ------------------------------------------------------------------------------------
async def test_untranscribed_actions_by_profile() -> None:
    async def garbled(profile: str, row: str = LIVE, *, reading: bool = False) -> Call:
        async with calling(row, profile=profile) as call:
            if reading:
                call.core.issue(Say("terms and conditions apply to every order", exact="checked"))
                await asyncio.sleep(0.1)
                call.voice.say("terms and conditions apply")
                await asyncio.sleep(0.8)
                await call.caller.says("stop stop stop please")
                call.voice.shut_up(at_once=True)
                await asyncio.sleep(1.0)
            call.voice.transcribed = False
            call.voice.say(LONG, ms_per_word=600)
            await asyncio.sleep(6.0)
            call.gate = call.core.parts.player.gate.state()            # type: ignore[attr-defined]
        return call

    def actions(call: Call) -> list[str]:
        return [event.action for event in call.got(SpeechUntranscribed)]
    call = await garbled("fast")
    assert actions(call) == ["report"] and call.gate == "open"         # type: ignore[attr-defined]
    call = await garbled("balanced")                                   # not armed
    assert actions(call) == ["report"] and call.gate == "open"         # type: ignore[attr-defined]
    call = await garbled("balanced", reading=True)
    assert actions(call) == ["close_gate"] and call.gate == "closed"   # type: ignore[attr-defined]
    call = await garbled("strict")
    assert actions(call) == ["close_gate"] and call.gate == "closed"   # type: ignore[attr-defined]
    call = await garbled("strict", BIDI)
    assert actions(call) == ["rebase"] and len(call.model.links) == 2


async def test_untranscribed_guard_ends_with_a_transcript_or_after_15_s() -> None:
    async with calling(LIVE, profile="strict") as call:
        call.voice.transcribed = False
        call.voice.say(LONG * 2, ms_per_word=600)
        closed = await call.until(lambda: [event for event in call.got(OutputClosed) if event.owner == "untranscribed"])
        reopened = await call.until(lambda: call.got(OutputReopened))
        assert reopened - closed == pytest.approx(15.0, abs=0.1)
    async with calling(LIVE, profile="strict") as call:
        call.voice.transcribed = False
        call.voice.say(LONG, ms_per_word=600)
        closed = await call.until(lambda: call.got(OutputClosed))
        call.link.feed(p.Transcript("assistant", "we are open"))
        assert await call.until(lambda: call.got(OutputReopened)) - closed < 0.1


async def test_late_transcripts_do_not_close_gate_in_balanced() -> None:
    async with calling(LIVE) as call:
        call.voice.transcribed = False
        call.voice.say(LONG)
        await asyncio.sleep(4.0)
        call.link.feed(p.Transcript("assistant", LONG))
        await asyncio.sleep(4.0)
        assert not call.got(OutputClosed)


async def test_a_burst_is_untranscribed_when_its_transcript_stops_growing() -> None:
    for arrives, alarms in ((20, []), (6, ["rebase"])):
        async with calling(BIDI, profile="strict") as call:
            call.voice.transcribed = False
            generation = call.voice.say(LONG, ms_per_word=450)        # 9 s of audio at once, and its text word by word
            for word in LONG.split()[:arrives]:
                call.link.feed(p.Transcript("assistant", f" {word}", generation=generation))
                await asyncio.sleep(0.45)
            await asyncio.sleep(4.0)
            assert [event.action for event in call.got(SpeechUntranscribed)] == alarms


async def test_a_burst_that_waits_behind_older_speech_is_not_untranscribed() -> None:
    """The second reply arrives, 9 s of it at once, while the first is still played. Its text comes when it is heard."""
    async with calling(BIDI, profile="strict") as call:
        call.voice.transcribed = False
        replies = [call.voice.say(LONG, ms_per_word=450)]
        for number, word in enumerate(LONG.split() * 2):
            call.link.feed(p.Transcript("assistant", f" {word}", generation=replies[number // 22]))
            if number == 5:
                replies.append(call.voice.say(LONG, ms_per_word=450))
            await asyncio.sleep(0.45)
        assert not call.got(SpeechUntranscribed)


async def test_text_that_came_before_a_directive_is_no_evidence_for_it() -> None:
    """No transcript times. "parking" has been transcribed and not yet counted as heard when the note leaves."""
    async with calling(BIDI) as call:
        call.voice.transcribed = False
        generation = call.voice.say(LONG, ms_per_word=450)
        await asyncio.sleep(1.0)
        call.link.feed(p.Transcript("assistant", " parking is free", generation=generation))
        await asyncio.sleep(0.05)
        receipt = call.session.steer.note("The garage is full.", expect=mentions("parking"), when="now")
        await asyncio.sleep(25.0)
        assert receipt.timing.sent is not None and not receipt.proven


async def test_every_claim_ends_by_its_deadline() -> None:
    async with calling(LIVE, ack=False) as call:
        for owner in ("a", "b"):
            call.core.parts.player.gate.claim(ClaimKind.CLOSED, owner, now=call.now, ttl_s=1.0)
        await asyncio.sleep(1.1)
        assert call.core.parts.player.gate.state() == "open"



# ---- a voice that begins while the caller talks ----------------------------------------------------------------
@pytest.mark.parametrize("row", [LIVE, DUPLEX])
async def test_a_voice_that_begins_over_the_caller_yields_to_their_words(row: str) -> None:
    async with calling(row) as call:
        call.caller.starts()
        await asyncio.sleep(1.0)
        call.voice.say(LONG)
        await asyncio.sleep(1.0)
        call.caller.words("actually I also want")                      # as old as the voice: it may have answered them
        assert not phases(call)
        await asyncio.sleep(1.0)
        call.caller.words(" to change the address")
        await asyncio.sleep(0.02)
        assert phases(call)[0] == "ducked"
        await call.until(lambda: "committed" in phases(call), within=1.5)
        await asyncio.sleep(1.0)
        assert "ten" not in call.played


async def test_steady_noise_does_not_cut_a_voice_that_began_over_it() -> None:
    async with calling(LIVE) as call:
        call.caller.starts()                                           # a fan: the detector stays on, and no words come
        await asyncio.sleep(1.0)
        call.voice.say("we are open from nine to five on every weekday")
        await asyncio.sleep(5.0)
        call.caller.stops()
        assert not phases(call) and call.played == "we are open from nine to five on every weekday"


async def test_a_runaway_correction_does_not_open_what_the_app_closed() -> None:
    async with calling(LIVE) as call:
        call.voice.say(LONG * 3, ms_per_word=600)
        await asyncio.sleep(1.0)
        call.session.steer.silence(until="resume")
        await asyncio.sleep(0.5)
        call.session.steer.correct("We close at four.")
        await call.until(lambda: [event for event in call.got(Problem) if event.code == "runaway"])
        heard = call.played
        await asyncio.sleep(3.0)
        assert not call.got(OutputReopened) and call.played == heard


# ---- quotations that are too long for one append ---------------------------------------------------------------
async def test_the_note_about_a_long_clip_fits_one_append() -> None:
    async with calling(LIVE) as call:
        notice = " ".join(f"word{n}" for n in range(600))
        clip = make_clip("this call is recorded")
        call.session.steer.say(Clip(notice, clip.pcm, clip.format, "notice", True))
        await asyncio.sleep(4.0)
        assert call.got(ClipPlayed)[0].confirmed and not codes(call)
        told = next(op.text for op in call.ops(p.AppendRule) if "word0" in op.text)
        assert estimate_tokens(told) <= 400 and "word0 word1" in told and "word598 word599" in told and " ... " in told


async def test_the_note_about_a_long_cut_keeps_the_last_words() -> None:
    async with calling(LIVE) as call:
        call.voice.say(" ".join(f"word{n}" for n in range(500)), ms_per_word=100)
        await asyncio.sleep(47.0)
        await call.caller.says("stop that please")
        await asyncio.sleep(3.0)
        call.voice.shut_up(at_once=True)
        await asyncio.sleep(0.5)
        call.voice.say("sorry about that")
        await asyncio.sleep(1.5)
        assert not codes(call)
        note, = notes(call)
        assert estimate_tokens(note) <= 400 and "word0 " not in note and "word440" in note
