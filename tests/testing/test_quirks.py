"""One test per quirk: the misbehaviour shows with the quirk on, and not with it off. Everything else is the same."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from easyv2v._clock import now as loop_now
from easyv2v.models import protocol as p
from easyv2v.prompts import text as prompts
from easyv2v.testing.script import Quirk, on_caller, on_start
from easyv2v.testing.scripted import ScriptedVoiceModel
from tests.support.build import BIDI, DUPLEX, LIVE, LIVE_1_1, TURN_BASED
from tests.testing.kit import talking

pytestmark = pytest.mark.virtual_time
TAG = "7f3a"
LONG = "one two three four five six seven eight nine ten eleven twelve"
NOTE = p.AppendFact("op_1", prompts.note(TAG, ["tier is premium"]))


def on_and_off(quirk: Quirk) -> Sequence[tuple[bool, dict[str, Any]]]:
    return [(True, {"quirks": [quirk]}), (False, {"quirks": "none"})]


async def test_quirk_note_at_turn_end_suppresses_handoff() -> None:
    for on, options in on_and_off("note_at_turn_end_suppresses_handoff"):
        for wait, suppressed in ((0.0, on), (1.5, False)):             # with the note well after the turn it hands off
            async with talking(**options) as talk:
                await talk.run(0.9, saying="please book me")
                await talk.run(wait)
                talk.link.submit(NOTE)
                await talk.run(3.0)
                assert len(talk.of(p.WorkCall)) == (0 if suppressed else 1), f"quirk {on}, note after {wait} s"


async def test_quirk_quiet_line_note_is_spoken() -> None:
    for on, options in on_and_off("quiet_line_note_is_spoken"):
        async with talking(**options) as talk:
            await talk.run(2.0)
            talk.link.submit(NOTE)
            await talk.run(4.0)
            assert talk.heard("tier is premium") is on
        async with talking([on_start().says(LONG, after_ms=0)], **options) as talk:
            await talk.run(1.0)
            talk.link.submit(NOTE)                                     # the line is not quiet: never read out
            await talk.run(6.0)
            assert talk.spoken() == LONG


async def test_quirk_unprompted_commentary_is_silent() -> None:
    for on, options in on_and_off("unprompted_commentary_is_silent"):
        async with talking([on_start().says("Hello.", after_ms=0), on_caller("book").hands_off(ack=None)], **options) as talk:
            await talk.run(2.0)
            talk.link.submit(p.RequestSpeech("op_1", "Bring your card."))
            await talk.run(4.0)
            assert talk.acked == ["op_1"]
            assert talk.heard("Bring your card.") is not on
            talk.answer(await talk.book())                             # commentary for its own hand-off is spoken
            await talk.run(3.0)
            assert talk.heard("Friday at three.")


async def test_quirk_answer_while_caller_talks_is_lost() -> None:
    for on, options in on_and_off("answer_while_caller_talks_is_lost"):
        rules = [on_caller("book").hands_off(ack=None).always(), on_caller("also").ignores()]
        async with talking(rules, **options) as talk:
            work = await talk.book()
            await talk.run(1.0)
            await talk.run(0.4, saying="also")
            talk.answer(work)
            await talk.run(0.3, saying="also")
            await talk.run(5.0)
            assert "op_answer" in talk.acked, "it is acked either way"
            assert talk.heard("Friday at three.") is not on
            talk.answer(await talk.book(), "Thursday at two.", op_id="op_2")
            await talk.run(3.0)
            assert talk.heard("Thursday at two."), "in silence an answer is never lost"


async def test_quirk_rule_cuts_speech() -> None:
    for on, options in on_and_off("rule_cuts_speech"):
        async with talking([on_start().says(LONG, after_ms=0)], **options) as talk:
            await talk.run(1.0)
            talk.link.submit(p.AppendRule("op_1", prompts.stage_note(TAG, "schedule", 2, "Offer the earliest slot.")))
            await talk.run(6.0)
            assert talk.voice.truth[0].interrupted is on
            assert talk.heard("twelve") is not on


async def test_quirk_append_cancels_auto_ack() -> None:
    for on, options in on_and_off("append_cancels_auto_ack"):
        async with talking(**options) as talk:
            await talk.book()
            talk.link.submit(NOTE)
            await talk.run(4.0)
            assert talk.heard("Let me check that.") is not on
        async with talking(**options) as talk:
            await talk.book()
            await talk.run(4.0)
            assert talk.heard("Let me check that."), "without an append it says so"


async def test_quirk_yields_slowly() -> None:
    lasted = {}
    for on, options in on_and_off("yields_slowly"):
        async with talking([on_start().says(f"{LONG} {LONG}", after_ms=0)], yield_ms=1_400, **options) as talk:
            await talk.run(1.0)
            start = loop_now()
            await talk.run(2.5, saying="no wait please")
            [first] = talk.voice.truth[:1]
            assert first.interrupted and first.ended_at is not None
            lasted[on] = first.ended_at - start
    assert lasted[False] <= 0.6, f"{lasted}"
    assert 1.3 <= lasted[True] <= 1.7, f"{lasted}"


async def test_quirk_context_update_ignored() -> None:
    for on, options in on_and_off("context_update_ignored"):
        async with talking(like=BIDI, **options) as talk:
            only_hours = (p.ToolDecl("clinic_hours", "The opening hours.", {"type": "object"}),)
            talk.link.submit(p.ReplaceInstructions("op_1", "Do not book anything.", only_hours))
            await talk.run(0.5)
            await talk.run(4.0, saying="please book me")
            assert bool(talk.of(p.WorkCall)) is on, "the old tool is still called only if the update was ignored"


async def test_quirk_prefixed_tool_names() -> None:
    for on, options in on_and_off("prefixed_tool_names"):
        async with talking([on_caller("book").calls("find_slots", day="Friday")], like=BIDI, **options) as talk:
            work = await talk.book()
            assert work.tool == "find_slots", "the row says that the adapter repairs the name"
            assert any(frame.get("tool") == "thinker:find_slots" for way, frame in talk.wire if way == "in") is on
        async with talking([on_caller("book").calls("find_slots")], like=DUPLEX, **options) as talk:
            assert (await talk.book()).tool == ("thinker:find_slots" if on else "find_slots"), "no repair on this row"


async def test_quirk_claims_without_calling() -> None:
    for on, options in on_and_off("claims_without_calling"):
        async with talking(like=DUPLEX, **options) as talk:
            await talk.run(1.0, saying="please cancel my appointment")
            await talk.run(4.0)
            assert (talk.heard("I've updated that for you."), bool(talk.of(p.WorkCall))) == (on, not on)


async def test_quirk_delegates_every_turn() -> None:
    for on, options in on_and_off("delegates_every_turn"):
        async with talking(**options) as talk:
            await talk.run(1.0, saying="hello")
            await talk.run(3.0)
            assert bool(talk.of(p.WorkCall)) is on


def test_reported_quirks_of_each_row() -> None:
    reported = {like: ScriptedVoiceModel(like=like)._quirks for like in (LIVE, LIVE_1_1, BIDI, DUPLEX, TURN_BASED)}
    seven = {"note_at_turn_end_suppresses_handoff", "quiet_line_note_is_spoken", "unprompted_commentary_is_silent",
             "answer_while_caller_talks_is_lost", "rule_cuts_speech", "append_cancels_auto_ack", "yields_slowly"}
    assert reported == {LIVE: seven, LIVE_1_1: seven - {"unprompted_commentary_is_silent"},
                        BIDI: {"prefixed_tool_names"}, DUPLEX: {"claims_without_calling"}, TURN_BASED: set()}
