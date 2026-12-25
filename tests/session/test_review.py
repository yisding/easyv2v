"""Review regressions: the reply clock, what the journal says about audio and deliveries, and slow or foreign consumers."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from easyv2v.events import (
    AssistantSaid,
    AssistantStarted,
    AssistantText,
    CallerPartial,
    CallerStopped,
    ConsumerLagged,
    FactsChanged,
    ReplyTimed,
)
from easyv2v.journal.metrics import report_from
from easyv2v.oversight import Monitor
from easyv2v.session.ports import Tick
from tests.session.core_kit import CoreRig
from tests.session.kit import calling, codes

pytestmark = pytest.mark.virtual_time
BIDI, DUPLEX, TURNS = "gemini/gemini-live-1", "gemini/gemini-live-duplex-1", "scripted/turn-based"


async def test_reply_clock_runs_from_the_last_voiced_frame_when_the_transcript_is_late() -> None:
    """Providers send the caller's transcript after the reply has begun. The reply is still timed once, from the voice."""
    async with calling() as call:
        call.caller.starts()
        await asyncio.sleep(0.6)
        call.caller.stops()
        await asyncio.sleep(1.1)
        call.voice.say("we open at nine in the morning")
        await asyncio.sleep(0.5)
        call.caller.words("when do you")                               # late text of words that were already answered
        await asyncio.sleep(0.4)
        call.caller.words("open")
        await asyncio.sleep(4)
        call.voice.say("is there anything else")                       # a later onset must not be timed against old words
        await asyncio.sleep(4)
        timed = call.got(ReplyTimed)
        assert len(timed) == 1 and not timed[0].cut_in
        assert timed[0].first_word_ms == pytest.approx(1200, abs=150)   # the silence, plus the player's reserve
        stat = report_from(call.session._journal.records()).latency.first_word
        assert stat.count == 1 and stat.missing == 0 and stat.p50_ms == timed[0].first_word_ms
        assert not codes(call)


async def test_delivery_record_names_the_ops_it_wrote() -> None:
    async with calling() as call:
        call.session.steer.tell("The three o'clock slot is free.")
        await asyncio.sleep(1)
        records = call.records("delivery")
        written = {op.op_id for link in call.model.links for op in link.ops}
        assert records and all(record["ops"] for record in records)
        assert {op_id for record in records for op_id in record["ops"]} <= written


@pytest.mark.parametrize("row", ["openai/gpt-live-1.2", BIDI, DUPLEX])
async def test_silence_is_not_counted_as_fenced_audio(row: str) -> None:
    """Fenced audio is output the gate refused. Silence before the first words and between utterances is neither."""
    async with calling(row) as call:
        await asyncio.sleep(2.5)
        call.voice.say("we are open today")
        await asyncio.sleep(4)
        seconds = call.records("audio_second")
        assert len(seconds) >= 5 and sum(record["rx_ms"] for record in seconds) > 0
        assert [record["fenced_ms"] for record in seconds] == [0] * len(seconds)
        assert call.played == "we are open today"


async def test_audio_of_a_link_that_is_not_the_session_counts_as_fenced() -> None:
    rig = CoreRig()
    rig.tick()
    rig.link.fenced_ms = 240                                           # a standby link's output, counted by the supervisor
    rig.now += 1.05
    rig.tick()
    rig.link.fenced_ms = 300
    rig.now += 1.05
    rig.tick()
    fenced = [data["fenced_ms"] for name, data in rig.records if name == "audio_second"]
    assert fenced[-2:] == [240, 60]


async def test_a_full_queue_loses_its_delta_events_first() -> None:
    async with calling() as call:
        slow = call.session.events(maxsize=4)
        call.session.facts["a"] = 1
        await asyncio.sleep(0.01)
        call.core.emit(AssistantText(delta="we", segment=1))
        call.core.emit(CallerPartial(text="hel"))
        call.core.post(Tick(at=call.now))
        await asyncio.sleep(0.01)
        for key in ("b", "c", "d"):
            call.session.facts[key] = 1
            await asyncio.sleep(0.01)
        kept: list[Any] = [await anext(slow) for _ in range(4)]
        assert [event.keys for event in kept if isinstance(event, FactsChanged)] == [("a",), ("b",), ("c",), ("d",)]
        await asyncio.sleep(0.02)
        assert [event.dropped for event in call.got(ConsumerLagged)] == [2]


async def test_journal_lines_from_another_thread_are_written_on_the_loop() -> None:
    async with calling() as call:
        await asyncio.wait_for(asyncio.to_thread(call.core.journal, "from_thread", {"n": 1}), 5)
        await asyncio.sleep(0.1)
        assert call.records("from_thread") == [{"n": 1}]
        numbers = [record["seq"] for record in call.session._journal.records()]
        assert numbers == list(range(1, len(numbers) + 1))


async def test_a_pause_inside_one_segment_keeps_what_was_said_before_it() -> None:
    """A pause shorter than the gap between segments is not a new utterance: checks see the whole sentence."""
    seen: list[tuple[int, str]] = []
    watch = Monitor(lambda speech: seen.append((speech.segment, speech.text)), name="w")
    async with calling(monitors=[watch]) as call:
        call.voice.say("we are open")
        await asyncio.sleep(0.9 + 0.3)                                 # quiet for longer than "producing", shorter than a gap
        call.voice.say("from nine to five")
        await asyncio.sleep(4)
        said = call.got(AssistantSaid)
        assert len(call.got(AssistantStarted)) == 1 and len(said) == 1
        assert {segment for segment, _ in seen} == {said[0].segment}
        texts = [text for _, text in seen]
        assert all(later.startswith(earlier) for earlier, later in zip(texts, texts[1:], strict=False))
        assert texts[-1] == said[0].text and "open" in texts[-1] and texts[-1].endswith("five")
        assert not codes(call)


async def test_caller_stopped_is_stamped_in_session_time() -> None:
    async with calling() as call:
        await asyncio.sleep(2)
        await call.caller.says("a table for two please")
        await asyncio.sleep(3)
        stopped = call.got(CallerStopped)
        assert stopped and all(event.last_voiced_at is not None for event in stopped)
        for event in stopped:
            assert event.last_voiced_at is not None and 2.0 <= event.last_voiced_at <= event.at < 10
