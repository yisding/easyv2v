"""Recorded lines: T35."""

from __future__ import annotations

from pathlib import Path

import pytest

from easyv2v import Answer, Clip, LatencyClass, ReceiptState, Say, Stage, tool
from easyv2v.events import ClipPlayed, ClipReplayed, ToolDenied
from easyv2v.testing import (
    Call as Use,
    Caller,
    Fault,
    ScriptedBrain,
    ScriptedVoiceModel,
    assert_tool_denied,
    assert_tool_ran,
    at,
    on_caller,
)
from tests.e2e._kit2 import BIDI, LIVE, calling, clip, story

pytestmark = pytest.mark.virtual_time

NOTICE = clip(story(20), "notice")


@tool
async def book() -> str:
    """Book the appointment."""
    return "booked"


def _stage(notice: Clip = NOTICE) -> Stage:
    return Stage("desk", "Help the caller.", tools=[book], after_heard=[notice])


def _brain() -> ScriptedBrain:
    return ScriptedBrain(Use("book"), Answer("That is everything for now."))


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_clip_enforced_and_locks_until_heard(like: str, tmp_path: Path) -> None:
    """The model talks all through the recording. The caller hears the recording and nothing else."""
    model = ScriptedVoiceModel([at(1.0).says(story(23, first=21), after_ms=0)], like=like, faults=[Fault("ignore_stop")])
    async with calling(tmp_path, model) as call:
        await call.caller.hears(story(2, first=21))
        before = call.caller.heard_text
        receipt = call.session.steer.say(NOTICE, when="now")
        assert not call.session.view.heard(NOTICE)
        await receipt
        ended_at = call.now
        assert call.session.view.heard(NOTICE) and receipt.state is ReceiptState.ENFORCED
        await call.caller.quiet(for_s=8.0)
    voice = model.truth[0]
    assert voice.ended_at is not None and voice.text == story(23, first=21)
    assert call.caller.heard_text.startswith(f"{before}") and call.caller.heard_text.endswith(NOTICE.text)
    assert len(call.caller.heard_text.split()) - len(NOTICE.text.split()) <= len(before.split()) + 1
    played = call.events(ClipPlayed)
    assert [(event.fraction, event.confirmed) for event in played] == [(1.0, True)]
    assert ended_at - NOTICE.seconds > 1.0 and played[0].at >= call.at(voice.started_at) + NOTICE.seconds


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_clip_enforced_and_locks_until_heard_when_interrupted_at_90_percent(like: str, tmp_path: Path) -> None:
    """Twice a denied tool plays the recording again; the second time nobody can interrupt it, and then the tool runs."""
    model = ScriptedVoiceModel([on_caller("book").hands_off(ack=None).always()], like=like)
    async with calling(tmp_path, model, agent=_brain(), tools=[book], stages=[_stage()], greeting=Say(NOTICE)) as call:
        for attempt in (1, 2):
            await call.caller.hears(story(18))             # of 20 words
            assert len(call.events(ClipReplayed)) == attempt - 1
            await call.caller.says("please book me", over=True)
            assert not call.session.view.heard(NOTICE)
            await call.until(lambda count=attempt: len(call.events(ClipReplayed)) == count, "the recording again")  # type: ignore[misc]
            assert len(call.events(ToolDenied, name="book", rule="stage")) == attempt
        await call.caller.hears(story(18))
        await call.caller.says("please book me", over=True)              # changes nothing now
        await call.until(lambda: call.session.view.heard(NOTICE), "heard to its end", limit_s=3.0)
        assert not call.session.view.did("book")
        await call.caller.quiet(for_s=1.0)
        await call.caller.says("please book me")
        await call.until(lambda: call.session.view.did("book"), "the tool runs", limit_s=10.0)
        await call.caller.quiet(for_s=6.0)
    ended = [(round(event.fraction, 1), event.confirmed) for event in call.events(ClipPlayed)]
    assert ended[2:] == [(1.0, True)] and all(0.85 <= fraction <= 1.0 and not sure for fraction, sure in ended[:2])
    assert [event.attempt for event in call.events(ClipReplayed)] == [1, 2]
    assert [receipt.state for receipt in call.report.receipts if receipt.verb == "say"] == [
        ReceiptState.CANCELLED, ReceiptState.CANCELLED, ReceiptState.ENFORCED]
    assert_tool_ran(call.session, "book")


async def test_clip_enforced_and_locks_until_heard_when_the_playhead_stalls(tmp_path: Path) -> None:
    caller, model = Caller(transport_faults=["stall_playhead"]), ScriptedVoiceModel(like=LIVE)
    async with calling(tmp_path, model, caller, agent=_brain(), tools=[book], stages=[_stage()], greeting=Say(NOTICE)) as call:
        await call.until(lambda: call.events(ClipPlayed), "the recording is given up")
        assert NOTICE.seconds + 4.5 <= call.now <= NOTICE.seconds + 6.5
        assert not call.session.view.heard(NOTICE)
        await call.caller.says("please book me for friday", over=True)
        await call.until(lambda: call.events(ToolDenied), "the tool is refused")
        await call.caller.quiet(for_s=3.0)
    assert not call.events(ClipPlayed)[0].confirmed
    first = next(receipt for receipt in call.report.receipts if receipt.verb == "say")
    assert first.state is ReceiptState.INCONCLUSIVE
    assert_tool_denied(call.session, "book")
    assert_tool_ran(call.session, "book", times=0)


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_clip_enforced_and_locks_until_heard_at_its_cap(like: str, tmp_path: Path) -> None:
    """No moment comes while the voice talks on. After 15 s the recording takes the floor."""
    voice = " ".join([story(44)] * 2)                      # 26 s
    async with calling(tmp_path, ScriptedVoiceModel([at(0.5).says(voice, after_ms=0)], like=like)) as call:
        await call.caller.hears("one two")
        issued_at, receipt = call.now, call.session.steer.say(clip("This call is recorded."))
        assert not receipt.settled
        await receipt
        assert receipt.state is ReceiptState.ENFORCED and receipt.forced
        assert 16.0 <= call.now - issued_at <= 17.0, "15 s of waiting, 1.2 s of recording"
        await call.caller.quiet(for_s=1.0)
    heard = call.caller.heard_text
    assert "This call is recorded." in heard
    assert receipt.plan.latency.cls in (LatencyClass.LOCAL, LatencyClass.INTERRUPT)
