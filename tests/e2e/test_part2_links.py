"""A planned change of the provider session: T39."""

from __future__ import annotations

from pathlib import Path

import pytest

from easyv2v import Answer, Guide, ReceiptState, Stage
from easyv2v.events import LinkLost, LinkRestored
from easyv2v.testing import (
    Fault,
    ScriptedBrain,
    ScriptedVoiceModel,
    assert_every_handoff_answered,
    assert_not_heard,
    on_caller,
    on_tell,
)
from tests.e2e._kit2 import BIDI, LIVE, calling

pytestmark = pytest.mark.virtual_time

GREETING = "Welcome to the shop, how can I help?"


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_planned_rollover_at_a_pause(like: str, tmp_path: Path) -> None:
    model = ScriptedVoiceModel([on_caller("tell me").says("We are open from nine to five every day."),
                                on_caller("saturday").says("Saturday is fine too.")],
                               like=like, faults=[Fault("go_away", ms=60_000)])
    stages = [Stage("sales", "Sell a box.", enter=[Guide("Never offer the blue discount.")], exits=["wrap"]),
              Stage("wrap", "Wrap things up.")]
    async with calling(tmp_path, model, greeting=GREETING, stages=stages, agent=ScriptedBrain(Answer("Done."))) as call:
        await call.caller.hears("how can I help")
        call.session.steer.guide("Always mention the green voucher.", key="voucher", lifetime="session")
        withdrawn = call.session.steer.guide("Always mention the red coupon.", key="coupon", lifetime="session")
        await call.caller.quiet(for_s=1.0)
        withdrawn.withdraw("over")
        assert call.session.stages.go("wrap").moved
        await call.caller.says("tell me the hours")
        await call.caller.hears("nine to five")
        assert not call.events(LinkRestored), "not while the voice speaks"
        await call.until(lambda: call.events(LinkRestored), "the new session", limit_s=30.0)
        await call.caller.quiet(for_s=1.0)
        await call.caller.says("and on saturday")
        await call.caller.hears("saturday is fine")
        await call.caller.quiet(for_s=2.0)
    assert [event.how for event in call.events(LinkRestored)] == ["rollover" if like == LIVE else "resume"]
    assert call.events(LinkRestored)[0].gap_ms <= 20 and call.events(LinkLost) == []
    assert call.caller.heard_text == f"{GREETING} We are open from nine to five every day. Saturday is fine too."
    first, second = (str(record["data"]) for record in call.journal("setup"))
    switched_at = call.events(LinkRestored)[0].at
    given = second + "".join(str(record["data"]) for record in call.sent() if record["t"] >= switched_at)
    assert "green voucher" not in first and "green voucher" in given
    assert "Wrap things up." in given and "nine to five" in given, "the stage and what was heard"
    assert "red coupon" not in given and "blue discount" not in given and "Sell a box" not in given


async def test_planned_rollover_at_a_pause_with_a_voice_that_speaks_too_early(tmp_path: Path) -> None:
    """A cough when the new session is ready keeps it waiting. Meanwhile it says "Hello again." and hands work over."""
    brain = ScriptedBrain(Answer("Done."))
    model = ScriptedVoiceModel([on_caller("tell me").says("We are open from nine to five every day.")], like=LIVE,
                               faults=[Fault("go_away", ms=60_000), Fault("slow_start", nth=2, ms=1_000),
                                       Fault("speak_before_switch")])
    async with calling(tmp_path, model, agent=brain) as call:
        await call.caller.says("tell me the hours")
        await call.caller.hears("every day")
        await call.caller.quiet(for_s=1.0)
        await call.caller.coughs(2_500)
        assert len(call.model.truth) == 2 and not call.events(LinkRestored)
        await call.until(lambda: call.events(LinkRestored), "the new session", limit_s=30.0)
        await call.caller.quiet(for_s=8.0)
    assert any("Hello again." in turn.text for turn in model.truth), "it did speak"
    assert_not_heard(call.session, "Hello again")
    assert call.caller.heard_text == "We are open from nine to five every day."
    assert not brain.tasks and not call.report.tasks
    assert_every_handoff_answered(call.session)            # and assert_done() asks the voice whether its id was closed


async def test_planned_rollover_at_a_pause_brings_the_turns_of_the_meantime(tmp_path: Path) -> None:
    """The new session takes 4 s to start. What is said in that time is in no seed: it follows as one note, with the next
    thing that happens on the line (6.4: never alone onto a quiet one)."""
    model = ScriptedVoiceModel([on_caller("tell me").says("We are open from nine to five every day."),
                                on_caller("saturday").says("Saturday is fine too."),
                                on_caller("parking").says("Parking is free.")],
                               like=LIVE, faults=[Fault("go_away", ms=60_000), Fault("slow_start", nth=2, ms=4_000)])
    async with calling(tmp_path, model) as call:
        await call.caller.says("tell me the hours")
        await call.caller.hears("every day")
        await call.caller.quiet(for_s=2.0)
        assert not call.events(LinkRestored)
        await call.caller.says("and on saturday")
        await call.caller.hears("saturday is fine")
        await call.until(lambda: call.events(LinkRestored), "the new session", limit_s=30.0)
        await call.caller.quiet(for_s=2.0)
        await call.caller.says("and the parking")
        await call.caller.hears("parking is free")
        await call.caller.quiet(for_s=2.0)
    switched_at = call.events(LinkRestored)[0].at
    seeds = [str(record["data"]) for record in call.journal("setup")]
    assert "nine to five" in seeds[-1] and "Saturday is fine" not in seeds[-1]
    told = [str(record["data"]) for record in call.sent("append_fact") if record["t"] >= switched_at - 0.01]
    assert call.caller.heard_text == ("We are open from nine to five every day. Saturday is fine too. "
                                       "Parking is free."), "nobody reads the note out"
    assert len(told) == 1 and "on saturday" in told[0] and "Saturday is fine too." in told[0]
    assert call.events(LinkRestored)[0].gap_ms <= 20


@pytest.mark.parametrize("renewed", [False, True], ids=["same_session", "new_session"])
async def test_planned_rollover_at_a_pause_lets_old_words_prove_nothing(renewed: bool, tmp_path: Path) -> None:
    """The voice ignores the line. Similar words that the caller heard before it was issued are no evidence for it."""
    model = ScriptedVoiceModel([on_caller("tell me").says("The parking is free on Friday afternoon as always."),
                                on_tell("parking").ignores().always()], like=LIVE)
    async with calling(tmp_path, model) as call:
        await call.caller.quiet(for_s=4.0)
        await call.caller.says("tell me everything")
        await call.caller.hears("as always")
        await call.caller.quiet(for_s=1.0)
        if renewed:
            await call.session.rebase()
            await call.until(lambda: call.events(LinkRestored), "the new session", limit_s=10.0)
        issued_at, receipt = call.now, call.session.steer.tell("Parking is free on Friday.", retry=0)
        await receipt
        assert call.now - issued_at > 1.0
    assert receipt.state is ReceiptState.FAILED and not receipt.proven, receipt.why
