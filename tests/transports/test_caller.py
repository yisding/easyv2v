"""The scripted caller, and the faults of its transport."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import pytest

from easyv2v._clock import now as loop_now
from easyv2v.audio.pcm import rms
from easyv2v.errors import EasyV2VError
from easyv2v.playback.player import Player
from easyv2v.testing import Caller, vox
from easyv2v.testing.caller import TransportFault
from easyv2v.transports.memory import PCM16, PCM24
from easyv2v.transports.protocol import CallerAudio, KeyPressed, Played, TransportClosed, TransportEvent
from easyv2v.transports.twilio import MULAW8
from tests.support import make_clip, make_row, make_transport_info

pytestmark = pytest.mark.virtual_time
FRAME = PCM24.bytes_for(20)


class Line:
    """An open caller, and everything that arrived from it."""
    def __init__(self, caller: Caller) -> None:
        self.caller, self.transport = caller, caller.transport
        self.events: list[tuple[float, TransportEvent]] = []
        self.reader = asyncio.create_task(self.read())

    async def read(self) -> None:
        async for event in self.transport.events():
            self.events.append((loop_now(), event))

    @property
    def audio(self) -> list[tuple[float, CallerAudio]]:
        return [(at, event) for at, event in self.events if isinstance(event, CallerAudio)]

    @property
    def said(self) -> str:
        return vox.decode(b"".join(event.pcm for _, event in self.audio), PCM24)

    @property
    def played(self) -> list[Played]:
        return [event for _, event in self.events if isinstance(event, Played)]


async def dial(caller: Caller | None = None) -> Line:
    line = Line(caller or Caller())
    await line.transport.open(PCM24, PCM24)
    return line


async def test_the_caller_speaks_in_real_time() -> None:
    line = await dial()
    await line.caller.says("book me a table")
    assert loop_now() == pytest.approx(1.2)
    await asyncio.sleep(0)                                 # the reader takes the last frame
    assert line.said == "book me a table"
    assert [at for at, _ in line.audio] == pytest.approx([0.02 * n for n in range(1, 61)])
    assert all(at == event.at and len(event.pcm) == FRAME for at, event in line.audio)


async def test_audio_keys_and_hang_up_take_the_network_time() -> None:
    line = await dial(Caller(network_ms=150))
    await line.caller.hums()
    await line.caller.presses("5")
    await line.caller.hangs_up()
    await line.reader
    assert line.audio[0][0] == pytest.approx(0.17) == line.audio[0][1].at
    assert line.said == "mm-hm"
    assert [event for _, event in line.events[-2:]] == [KeyPressed("5"), TransportClosed("caller_left")]
    assert [at for at, _ in line.events[-2:]] == pytest.approx([0.45, 0.45])


async def test_a_cough_is_voice_without_words() -> None:
    line = await dial()
    await line.caller.coughs(400)
    await asyncio.sleep(0)
    pcm = b"".join(event.pcm for _, event in line.audio)
    assert len(pcm) == PCM24.bytes_for(400) and rms(pcm, PCM24) > 0.1
    assert vox.decode(pcm, PCM24) == ""


async def test_the_caller_waits_for_a_pause_unless_told_to_talk_over() -> None:
    line = await dial()
    line.transport.write(vox.encode("a long sentence", PCM24))       # 0.9 s
    await asyncio.sleep(0.1)
    await line.caller.says("excuse me", over=True)
    await asyncio.sleep(0)
    assert line.audio[0][0] == pytest.approx(0.12)
    before = len(line.audio)
    await line.caller.says("thanks")
    assert line.audio[before][0] >= 0.9 + 0.3
    assert line.audio[before][0] < 1.3


async def test_silence_from_the_model_is_a_pause() -> None:
    line = await dial()

    async def endless() -> None:
        while True:
            line.transport.write(bytes(FRAME))
            await asyncio.sleep(0.02)
    model = asyncio.create_task(endless())
    await line.caller.says("hello")
    assert loop_now() < 1.0
    model.cancel()


async def test_hears_returns_when_the_words_were_played() -> None:
    line = await dial()
    await asyncio.sleep(1.0)
    line.transport.write(vox.encode("The refund, is approved. Thank you!", PCM24))
    assert await line.caller.hears("refund is APPROVED") == pytest.approx(1.9, abs=1e-3)
    assert loop_now() == pytest.approx(1.92, abs=0.02)     # at once, not at the end of the sentence
    assert await line.caller.hears("thank") == pytest.approx(2.2, abs=1e-3)
    line.transport.write(vox.encode("Thank goodness", PCM24))
    assert await line.caller.hears("thank") == pytest.approx(2.8, abs=1e-3)          # the next one, not the same again


async def test_hears_needs_whole_words_that_were_played() -> None:
    line = await dial()
    line.transport.write(vox.encode("a warranty applies", PCM24))
    await asyncio.sleep(0.2)
    line.transport.clear()
    with pytest.raises(AssertionError, match=r"did not hear 'warranty' within 2 s\. Heard: 'a'"):
        await line.caller.hears("warranty", timeout_s=2)
    assert loop_now() == pytest.approx(2.2, abs=0.05)
    waiting = asyncio.create_task(line.caller.hears("ever"))
    await asyncio.sleep(0.5)
    await line.transport.close()
    with pytest.raises(AssertionError, match="before the call ended"):
        await waiting


async def test_hears_across_gaps_and_misaligned_audio() -> None:
    """The incremental decoder finds the same words as vox.decode()."""
    line = await dial()
    speech = vox.encode("one two three", PCM24)
    pieces = [speech[:3_001 * 2], speech[3_001 * 2:9_100 * 2], speech[9_100 * 2:]]
    for piece, gap in zip(pieces, (0.13, 0.26, 0.0), strict=True):
        line.transport.write(bytes(74) + piece)
        await asyncio.sleep(len(piece) / 48_000 + gap)
    assert await line.caller.hears("three") > 0.6
    assert line.caller.heard_text.split()[-1] == "three"


async def test_quiet_and_waiting_for_the_line_to_open() -> None:
    caller = Caller()
    await caller.quiet(for_s=1.5)
    assert loop_now() == pytest.approx(1.5)
    early = asyncio.create_task(caller.says("hello"))
    await asyncio.sleep(1.0)
    line = await dial(caller)
    await early
    assert line.said == "hello" and line.audio[0][0] == pytest.approx(2.52)


async def test_info_and_formats() -> None:
    assert Caller().transport.info == make_transport_info("memory")
    phone = Caller(phone=True, precision="mark", echo="open").transport
    assert phone.info == make_transport_info("memory", phone=True, precision="mark", echo="open",
                                             actions=frozenset({"hangup"}), caller_id="+15550100")
    with pytest.raises(EasyV2VError) as refused:
        await phone.open(MULAW8, PCM24)
    assert refused.value.code == "EASYV2V_E103"
    await phone.open(PCM16, PCM24)
    caller = Caller()
    await caller.transport.open(PCM16, PCM24)
    await caller.says("hi")
    await caller.transport.close()
    events = [event async for event in caller.transport.events()]
    assert len(events) == 16 and isinstance(events[0], CallerAudio) and len(events[0].pcm) == PCM16.bytes_for(20)


async def test_hangup_ends_the_call() -> None:
    line = await dial(Caller(phone=True))
    await line.transport.perform("hangup")
    await asyncio.sleep(0)
    assert line.events[-1][1] == TransportClosed("closed")
    with pytest.raises(ValueError, match="cannot dtmf"):
        await line.transport.perform("dtmf")


async def cut_in_the_middle(*faults: TransportFault) -> tuple[Line, int]:
    """600 ms are written, cut after 230 ms, and 100 ms of new audio follow at once."""
    line = await dial(Caller(precision="mark", transport_faults=faults))
    line.transport.write(vox.encode("first second", PCM24), mark="end")
    await asyncio.sleep(0.23)
    head = line.transport.clear()
    assert head.cursor == 24 * 230 and head.epoch == 0
    line.transport.write(vox.encode("third", PCM24)[:PCM24.bytes_for(100)])
    await asyncio.sleep(1.0)
    return line, len([event for event in line.played if event.head.epoch == 1])


@pytest.mark.parametrize("faults, late", [
    ([], []), (["late_cleared"], [24 * 290]), (["old_epoch_report"], [24 * 200]), (["marks_burst"], []),
    (["late_cleared", "old_epoch_report", "marks_burst"], [24 * 200, 24 * 290])])
async def test_caller_transport_faults(faults: Sequence[TransportFault], late: list[int]) -> None:
    line, new = await cut_in_the_middle(*faults)
    old = [event.head for event in line.played if event.head.epoch == 0]
    assert [head.cursor for head in old] == [24 * 100, 24 * 200, *late]
    assert new == 1 and all(event.head.cursor <= 24 * 100 for event in line.played if event.head.epoch == 1)
    assert line.transport.playhead().epoch == 1 and line.transport.playhead().cursor == 24 * 100
    if "late_cleared" in faults:                           # what the late report says was really played
        [old_run, new_run] = line.caller._line.runs
        assert len(old_run.pcm) == PCM24.bytes_for(290) and new_run.at == pytest.approx(0.29)


async def test_stall_playhead_stops_before_the_end_of_a_clip() -> None:
    """The clip ends as stalled, and the call goes on after the clear."""
    line = await dial(Caller(transport_faults=["stall_playhead"]))
    player = Player(line.transport, make_row(), model_format=PCM24, transport_format=PCM24, hold_ms=300)
    clip = make_clip("this call is recorded", id="notice")
    player.play_clip(clip, "say:r1", 0.0)
    stalled: list[str] = []
    for _ in range(400):
        report = player.tick(loop_now())
        assert report.clip_done is None
        stalled += [report.clip_stalled] if report.clip_stalled else []
        await asyncio.sleep(0.02)
    assert stalled == ["notice"]
    assert not [event for event in line.played if event.head.cursor >= len(clip.pcm) // 2]
    assert line.transport.playhead().epoch >= 1
    line.transport.write(vox.encode("onwards", PCM24))
    await line.caller.hears("onwards", timeout_s=1)


async def test_the_clock_precision_never_confirms() -> None:
    line = await dial(Caller(precision="clock"))
    line.transport.write(vox.encode("one two", PCM24), mark="end")
    await asyncio.sleep(1.0)
    assert line.played and not [event for event in line.played if event.head.confirmed]
    assert not line.transport.playhead().confirmed


def test_the_truth_can_be_read_after_the_loop_has_ended() -> None:
    caller = Caller()

    async def one_call() -> None:
        await caller.transport.open(PCM24, PCM24)
        caller.transport.write(vox.encode("still here", PCM24))
        await asyncio.sleep(1.0)
        caller.transport.playhead()
    asyncio.run(one_call())
    assert caller.heard_text == "still here"
