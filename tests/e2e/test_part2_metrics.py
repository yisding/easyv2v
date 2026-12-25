"""Figures a user can trust: T53, T70."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import pytest

from easyv2v.events import ReplyTimed
from easyv2v.testing import (
    Caller,
    Fault,
    ScriptedVoiceModel,
    assert_steer_latency,
    at,
    on_caller,
)
from tests.e2e._kit2 import BIDI, DUPLEX, LIVE, TURN_BASED, calling, clip, in_order, story

pytestmark = pytest.mark.virtual_time

SEEDS = int(os.environ.get("EASYV2V_E2E_SEEDS", "500"))
BATCH = 25


async def _short_call(seed: int, folder: Path) -> None:
    """A random call of a few seconds. What we claim was heard must have been heard, in that order."""
    dice = random.Random(seed)
    like = dice.choice((LIVE, LIVE, BIDI, DUPLEX, TURN_BASED))
    transport: Any = [name for name in ("late_cleared", "old_epoch_report", "marks_burst") if dice.random() < 0.3]
    # Only with transcript times can words that come later than the tail of 1.5 s be put where they belong.
    lags = (400, 900, 2_000) if like == LIVE else (400, 900)
    faults = [Fault("late_transcript", at_s=0.0, ms=dice.choice(lags))] if dice.random() < 0.3 else []
    if like == LIVE and dice.random() < 0.3:
        faults.append(Fault("never_yield"))
    model = ScriptedVoiceModel([on_caller("tell me").says(story(dice.randint(6, 20))).always(),
                                on_caller("listen").says(story(dice.randint(3, 8), first=21)).always()],
                               like=like, seed=seed, faults=faults, strict=False)
    caller = Caller(precision=dice.choice(("device", "client", "mark", "clock")), network_ms=dice.choice((0, 40, 150)),
                    transport_faults=transport)
    session = {"greeting": clip("Welcome to the shop.")} if dice.random() < 0.3 else {}
    async with calling(folder, model, caller, profile=dice.choice(("fast", "balanced", "strict")), checked=False, **session) as call:
        for _ in range(dice.randint(1, 3)):
            await call.caller.says("tell me everything", over=True)
            await call.caller.quiet(for_s=dice.uniform(0.8, 4.0))
            act = dice.randrange(6)
            if act == 0:
                await call.caller.says("please listen", over=True)
            elif act == 1:
                await call.caller.hums()
            elif act == 2:
                call.session.steer.silence()
            elif act == 3:
                call.session.steer.say(clip(story(dice.randint(2, 6), first=30)), when="now")
            elif act == 4:
                await call.caller.coughs(dice.randint(200, 700))
            await call.caller.quiet(for_s=dice.uniform(0.0, 2.0))
        await call.session.stop(force=dice.random() < 0.5)
    claimed = " ".join(turn.text for turn in call.report.turns if turn.who == "assistant").split()
    viewed = " ".join(turn.text for turn in call.session.view.turns if turn.who != "caller").split()
    truth = call.caller.heard_text.split()
    assert in_order(claimed, truth), f"seed {seed} on {like}, report:\nclaimed {claimed}\nheard   {truth}"
    assert in_order(viewed, truth), f"seed {seed} on {like}, view:\nclaimed {viewed}\nheard   {truth}"


@pytest.mark.parametrize("first", range(0, SEEDS, BATCH))
async def test_heard_text_never_exceeds_ground_truth(first: int, tmp_path: Path) -> None:
    wrong: list[str] = []
    for seed in range(first, min(first + BATCH, SEEDS)):
        try:
            await _short_call(seed, tmp_path)
        except AssertionError as failure:
            wrong.append(str(failure))
    assert not wrong, f"{len(wrong)} of {BATCH} calls:\n" + "\n".join(wrong)


async def test_heard_text_never_exceeds_ground_truth_of_an_interrupted_clip(tmp_path: Path) -> None:
    model = ScriptedVoiceModel([on_caller("tell me")], like=LIVE)
    async with calling(tmp_path, model, greeting=clip(story(12))) as call:
        await call.caller.hears("three four")
        await call.caller.says("tell me everything", over=True)
        await call.caller.quiet(for_s=2.0)
    heard = call.caller.heard_text.split()
    assert 5 <= len(heard) <= 8, "it was cut"
    for turns in (call.session.view.turns, call.report.turns):
        assert in_order(" ".join(turn.text for turn in turns if turn.who == "app").split(), heard), turns


async def test_heard_text_never_exceeds_ground_truth_when_words_come_after_the_tail(tmp_path: Path) -> None:
    """No transcript times, and transcripts 2.2 s behind: words of the first speech come during the second."""
    model = ScriptedVoiceModel([on_caller("tell me").says(story(9)), on_caller("listen").says(story(12, first=21))],
                               like=DUPLEX, faults=[Fault("late_transcript", at_s=0.0, ms=2_000)])
    async with calling(tmp_path, model) as call:
        await call.caller.says("tell me everything")
        await call.caller.hears("two three")
        call.session.steer.silence()
        await call.caller.quiet(for_s=0.6)
        await call.caller.says("please listen", over=True)
        await call.caller.hears("alpha bravo")
        await call.caller.quiet(for_s=3.0)
    claimed = " ".join(turn.text for turn in call.report.turns if turn.who == "assistant").split()
    assert in_order(claimed, call.caller.heard_text.split()), (claimed, call.caller.heard_text)


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_steer_latency_and_cut_in_metrics(like: str, tmp_path: Path) -> None:
    """Three turns. In the second, the voice starts to speak before the caller has finished."""
    model = ScriptedVoiceModel([on_caller("one").says("The first reply is this."), at(12.0).says(story(4)),
                                on_caller("three").says("The third reply is that."), on_caller("question number two")], like=like)
    async with calling(tmp_path, model) as call:
        await call.caller.quiet(for_s=1.0)
        await call.session.steer.tell("Parking is free on Friday.", when="now")
        await call.caller.quiet(for_s=1.0)
        await call.caller.says("question number one please")
        await call.caller.hears("reply is this")
        await call.caller.quiet(for_s=10.5 - call.now)
        await call.caller.says(f"question number two {story(8, first=21)}", over=True)
        await call.caller.quiet(for_s=4.0)
        await call.caller.says("question number three please")
        await call.caller.hears("reply is that")
        await call.caller.quiet(for_s=2.0)
        assert_steer_latency(call.session, verb="tell", within_ms=3_000)
        with pytest.raises(AssertionError, match="over 100 ms"):
            assert_steer_latency(call.session, verb="tell", within_ms=100)
        with pytest.raises(AssertionError, match="needs 20 samples"):
            assert_steer_latency(call.session, verb="tell", p95_ms=9_000)
    latency = call.report.latency
    assert latency.steer["tell"].count == 1
    assert latency.steer["tell"].low_confidence == (0 if like == LIVE else 1), "interpolated without transcript times"
    assert latency.cut_ins == 1 and [event.cut_in for event in call.events(ReplyTimed)] == [False, True, False]
    assert latency.first_word.count == 2 and latency.first_word.missing >= 1
    assert latency.first_word.max_ms is not None and latency.first_word.max_ms <= 1_500

