"""Transcripts that are late or missing: T36, T67."""

from __future__ import annotations

from pathlib import Path

import pytest

from easyv2v import Answer, ReceiptState, mentions
from easyv2v.events import LinkRestored, OutputClosed, OutputReopened, SpeechUntranscribed
from easyv2v.testing import (
    Fault,
    ScriptedBrain,
    ScriptedVoiceModel,
    assert_heard,
    assert_no_added_delay,
    on_caller,
    on_tell,
)
from tests.e2e._kit2 import BIDI, LIVE, calling, story

pytestmark = pytest.mark.virtual_time


@pytest.mark.parametrize("profile", ["fast", "balanced", "strict"])
async def test_untranscribed_speech_by_profile(profile: str, tmp_path: Path) -> None:
    """9 s of speech without a word of transcript."""
    model = ScriptedVoiceModel([on_tell("4719").says(story(30), transcript=False)], like=LIVE)
    async with calling(tmp_path, model, profile=profile) as call:
        await call.caller.quiet(for_s=0.5)
        receipt = call.session.steer.tell("Your code is 4719.", expect=mentions("4719"), retry=0)
        await receipt
        await call.caller.quiet(for_s=8.0)
    assert receipt.state is ReceiptState.INCONCLUSIVE, receipt.why
    alarm = call.events(SpeechUntranscribed)
    assert len(alarm) == 1 and alarm[0].ms > 3_000
    closed = call.events(OutputClosed)
    if profile == "strict":
        assert alarm[0].action == "close_gate" and [event.owner for event in closed] == ["untranscribed"]
        reopened = call.events(OutputReopened)
        assert not reopened or reopened[0].at - closed[0].at <= 15.1
        assert "twenty" not in call.caller.heard_text
    else:
        assert alarm[0].action == "report" and closed == []
        assert call.caller.heard_text == story(30)


async def test_untranscribed_speech_by_profile_after_an_interrupted_reading(tmp_path: Path) -> None:
    """The one case in which balanced closes the gate."""
    line = f"Your code is 4719 and {story(12)}"
    model = ScriptedVoiceModel([on_caller("really").says(story(30, first=13), transcript=False)], like=LIVE)
    async with calling(tmp_path, model) as call:
        await call.caller.quiet(for_s=0.5)
        reading = call.session.steer.say(line, exact="checked")
        await call.caller.hears("4719 and")
        await call.caller.says("is that really true", over=True)
        await call.until(lambda: call.events(OutputClosed), "the gate closes", limit_s=10.0)
        await call.until(lambda: call.events(OutputReopened), "and opens again", limit_s=15.5)
        await call.caller.quiet(for_s=2.0)
    assert not reading.proven
    assert call.events(SpeechUntranscribed)[0].action == "close_gate"
    assert call.events(OutputClosed)[0].owner == "untranscribed"


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_late_transcripts_do_not_close_gate_in_balanced(like: str, tmp_path: Path) -> None:
    """Every transcript is 4 s late. Nothing is withheld, and the answer still counts as heard."""
    model = ScriptedVoiceModel([on_caller("tell me").says(story(30))], like=like,
                               faults=[Fault("late_transcript", at_s=0.0, ms=4_000)])
    async with calling(tmp_path, model, agent=ScriptedBrain(Answer("Friday at three is free."))) as call:
        await call.caller.says("tell me everything")
        await call.caller.hears("twenty")
        await call.caller.quiet(for_s=5.0)
        await call.caller.says("please book me for friday")
        await call.caller.hears("friday at three is free")
        await call.caller.quiet(for_s=8.0)
    assert call.events(OutputClosed) == [] and call.events(LinkRestored) == []
    assert_heard(call.session, story(30))
    assert_no_added_delay(call.session)


async def test_untranscribed_speech_by_profile_does_not_cut_a_long_reply_in_strict(tmp_path: Path) -> None:
    """The same burst in strict, where an alarm would replace the provider session."""
    model = ScriptedVoiceModel([on_caller("tell me").says(story(30))], like=BIDI)
    async with calling(tmp_path, model, profile="strict") as call:
        await call.caller.says("tell me everything")
        await call.until(lambda: "india" in call.caller.heard_text or call.events(LinkRestored), "the end of the reply")
        await call.caller.quiet(for_s=2.0)
    assert call.events(LinkRestored) == [] and call.caller.heard_text == story(30)


async def test_late_transcripts_do_not_close_gate_in_balanced_and_burst_audio_is_no_alarm(tmp_path: Path) -> None:
    """Bidi sends 9 s of audio in under 2 s, with the transcript at the pace of speech."""
    async with calling(tmp_path, ScriptedVoiceModel([on_caller("tell me").says(story(30))], like=BIDI)) as call:
        await call.caller.says("tell me everything")
        await call.caller.hears(story(30))
        await call.caller.quiet(for_s=2.0)
    assert call.events(SpeechUntranscribed) == [] and call.events(OutputClosed) == []
