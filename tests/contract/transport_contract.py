"""What every transport must do, on a virtual clock, with the real Player where the player has a part in it.

A subject implements make(), which returns an open transport, and heard(), the audio that came out at the caller's end.
Faults that a subject must know: "stall_playhead" (playout stops before the end of a clip of one second) and "marks_burst"
(a clear returns every outstanding mark), "no_cleared" (the player's own report after a clear is left to the test)."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import pytest

from easyv2v._clock import now as loop_now
from easyv2v.models.protocol import AudioOut
from easyv2v.playback.player import Player, PumpReport
from easyv2v.testing import vox
from easyv2v.transports.protocol import CallerAudio, Played, Playhead, TransportClosed
from tests.contract import base
from tests.support import make_clip, make_row
from tests.support.build import BIDI

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.playback.player import Cut
    from easyv2v.transports.protocol import Transport, TransportEvent

FRAME_S = 0.02


class Desk:
    """The session's side: reads the events, and ticks a real Player every 20 ms while run() is awaited."""
    def __init__(self, transport: Transport, inject: Callable[[Playhead], None]) -> None:
        self.transport, self.inject = transport, inject
        self.fmt: AudioFormat = transport.info.output_formats[0]
        self.player = Player(transport, make_row(BIDI), model_format=self.fmt, transport_format=self.fmt, hold_ms=300)
        self.events: list[TransportEvent] = []
        self.amended: list[Cut] = []
        self.reports: list[PumpReport] = []
        self.most_ahead = 0                                # samples written beyond the playhead, at its worst
        self._due = loop_now()

    @property
    def played(self) -> list[Playhead]:
        return [event.head for event in self.events if isinstance(event, Played)]

    async def read(self) -> None:
        async for event in self.transport.events():
            self.events.append(event)
            if isinstance(event, Played) and (cut := self.player.on_played(event.head)):
                self.amended.append(cut)

    async def run(self, seconds: float) -> None:
        self._due = max(self._due, loop_now())
        for _ in range(round(seconds / FRAME_S)):
            self.reports.append(self.player.tick(loop_now()))
            head = self.transport.playhead()
            self.most_ahead = max(self.most_ahead, self.player.ledger._written - head.cursor)
            self._due += FRAME_S
            await asyncio.sleep(self._due - loop_now())

    def say(self, words: str, generation: str = "g1") -> None:
        """The model sends all of it at once."""
        pcm, size = vox.encode(words, self.fmt), self.fmt.bytes_for(20)
        for at in range(0, len(pcm), size):
            frame = pcm[at:at + size]
            self.player.on_audio(AudioOut(frame, len(frame) // self.fmt.sample_width, 0.25, generation), loop_now())

    def samples(self, pcm: bytes) -> int:
        return len(pcm) // self.fmt.sample_width


@pytest.mark.virtual_time
class TransportContract(base.TransportContract):
    amends: ClassVar[bool] = True                          # False: the remote player cannot say where a clear stopped it
    trip_s: ClassVar[float] = 0.0                          # one way to the player; it plays on for this long after a clear

    def heard(self) -> bytes:
        """Every byte that came out at the caller's end so far."""
        raise NotImplementedError(f"{type(self).__name__} must implement heard()")

    @asynccontextmanager
    async def desk(self, *faults: str) -> AsyncIterator[Desk]:
        transport, inject = await self.make(faults=faults)
        desk = Desk(transport, inject)
        reader = asyncio.create_task(desk.read())
        try:
            yield desk
        finally:
            await transport.close()
            await asyncio.wait_for(reader, 5)

    # ---- positions ----
    async def test_cursor_is_monotone_within_an_epoch_and_never_past_what_was_written(self) -> None:
        rng = random.Random(7)
        async with self.desk() as desk:
            transport, fmt = desk.transport, desk.fmt
            written = epoch = last = 0
            for step in range(1_200):
                dice = rng.random()
                if dice < 0.02:
                    final = transport.clear()
                    assert final.epoch == epoch and last <= final.cursor <= written
                    written, last, epoch = 0, 0, epoch + 1
                elif dice < 0.7 and written - last < fmt.rate // 5:
                    frame = vox.encode("word", fmt)[:fmt.bytes_for(rng.choice([10, 20, 40]))]
                    written += desk.samples(frame)
                    assert transport.write(frame, mark=f"m{step}" if dice < 0.1 else None) == written
                await asyncio.sleep(rng.choice([0, 0.005, 0.01, 0.02]))
                head = transport.playhead()
                assert head.epoch == epoch and last <= head.cursor <= written, step
                last = head.cursor
            assert epoch > 5
            furthest: dict[int, int] = {}
            for head in desk.played:
                assert head.epoch <= epoch
                if head.confirmed:
                    assert head.cursor >= furthest.get(head.epoch, 0)
                    furthest[head.epoch] = head.cursor

    async def test_a_marked_frame_yields_a_confirmed_report(self) -> None:
        async with self.desk() as desk:
            pcm, size = vox.encode("one", desk.fmt), desk.fmt.bytes_for(20)
            for at in range(0, len(pcm), size):
                cursor = desk.transport.write(pcm[at:at + size], mark="end" if at + size >= len(pcm) else None)
            length = len(pcm) / desk.fmt.bytes_for(1000)
            await asyncio.sleep(length - 0.04)
            assert not [head for head in desk.played if head.cursor >= cursor]
            await asyncio.sleep(0.5)
            done = [head for head in desk.played if head.cursor >= cursor and head.confirmed]
            assert done and done[0].cursor == cursor and done[0].epoch == 0
            assert self.heard()[:len(pcm)] == pcm

    # ---- clear ----
    async def test_nothing_plays_after_a_clear(self) -> None:
        async with self.desk() as desk:
            old = vox.encode("never mind this", desk.fmt)
            desk.transport.write(old)
            await asyncio.sleep(0.2 + self.trip_s)
            before = len(self.heard())
            head = desk.transport.clear()
            await asyncio.sleep(1.0)
            heard = self.heard()
            assert 0 < before <= len(heard) <= before + desk.fmt.bytes_for(round(self.trip_s * 1000) + 20)
            assert old.startswith(heard)
            assert abs(desk.samples(heard) - head.cursor) <= desk.fmt.rate * (0.05 + self.trip_s)

    async def test_writing_resumes_at_once_after_a_clear(self) -> None:
        async with self.desk() as desk:
            transport, frame = desk.transport, vox.encode("old", desk.fmt)
            transport.write(frame)
            await asyncio.sleep(0.1)
            before = transport.clear()
            head = transport.playhead()
            assert (before.epoch, head.epoch, head.cursor) == (0, 1, 0)
            new = vox.encode("new", desk.fmt)
            assert transport.write(new) == desk.samples(new)
            await asyncio.sleep(1.0)
            assert self.heard().endswith(new)
            assert transport.playhead().cursor == desk.samples(new)
            assert transport.clear().epoch == 1

    async def test_two_clears_in_a_row(self) -> None:
        async with self.desk() as desk:
            desk.transport.write(vox.encode("old", desk.fmt))
            first, second = desk.transport.clear(), desk.transport.clear()
            assert (first.epoch, second.epoch, second.cursor) == (0, 1, 0)
            assert desk.transport.playhead().epoch == 2

    @pytest.mark.parametrize("off_ms", [-40, 40])
    async def test_a_late_report_amends_only_the_ended_epoch(self, off_ms: int) -> None:
        """Earlier than the estimate of clear(), and later."""
        async with self.desk("no_cleared") as desk:
            desk.say("one two three four five")
            await desk.run(0.7)
            cut = desk.player.cut("barge_in", loop_now())
            await desk.run(0.3)
            desk.say("six seven", "g2")
            await desk.run(0.2)
            live, count = desk.transport.playhead(), len(desk.played)
            exact = cut.head.cursor + desk.fmt.rate * off_ms // 1000
            desk.inject(Playhead(exact, loop_now(), desk.transport.info.precision, 0))
            await asyncio.sleep(self.trip_s + 0.001)
            late = [head for head in desk.played[count:] if head.epoch == 0]
            if self.amends:                                # nobody can take back what an earlier report has proven
                known = max((head.cursor for head in desk.played[:count] if head.epoch == 0), default=0)
                exact = max(exact, known) if self.trip_s else exact
                assert exact != cut.head.cursor
                assert [(head.cursor, head.confirmed) for head in late] == [(exact, True)]
            else:
                assert late == []
            after = desk.transport.playhead()
            assert after.epoch == live.epoch == 1 and live.cursor <= after.cursor
            assert after.cursor - live.cursor <= desk.fmt.rate * (self.trip_s + 0.03)

    async def test_a_stale_epoch_report_never_moves_the_live_head(self) -> None:
        async with self.desk() as desk:
            desk.transport.write(vox.encode("a long old sentence", desk.fmt))
            await asyncio.sleep(0.1)
            desk.transport.clear()
            desk.transport.write(vox.encode("new", desk.fmt)[:desk.fmt.bytes_for(20)])
            desk.inject(Playhead(20_000, loop_now(), desk.transport.info.precision, 0))
            await asyncio.sleep(self.trip_s + 0.001)
            assert desk.transport.playhead().epoch == 1
            assert desk.transport.playhead().cursor <= desk.fmt.rate // 50
            assert all(head.cursor <= desk.fmt.rate // 50 for head in desk.played if head.epoch == 1)

    async def test_marks_from_before_a_clear_do_not_count(self) -> None:
        async with self.desk("marks_burst") as desk:
            pcm = vox.encode("this is not played", desk.fmt)
            cursor = desk.transport.write(pcm, mark="end")
            await asyncio.sleep(0.2)
            desk.transport.clear()
            desk.transport.write(vox.encode("new", desk.fmt)[:desk.fmt.bytes_for(20)])
            await asyncio.sleep(1.0)
            assert not [head for head in desk.played if head.epoch == 0 and head.cursor >= cursor]
            assert all(head.cursor <= desk.fmt.rate // 50 for head in desk.played if head.epoch == 1)

    # ---- with the player ----
    async def test_a_stalled_playhead_never_confirms_a_clip(self) -> None:
        async with self.desk("stall_playhead") as desk:
            clip = make_clip("this call is", fmt=desk.fmt, id="notice")
            desk.player.play_clip(clip, "say:r1", loop_now())
            await desk.run(clip.seconds + 8)
            assert not [report for report in desk.reports if report.clip_done]
            assert [report.clip_stalled for report in desk.reports if report.clip_stalled] == ["notice"]
            assert not desk.player.ledger.clip_confirmed("notice")
            assert len(self.heard()) < len(clip.pcm)

    @pytest.mark.parametrize("ms", [10, 20, 50, 90, 250])
    async def test_short_clips_still_play(self, ms: int) -> None:
        async with self.desk() as desk:
            whole = make_clip("beep", fmt=desk.fmt, id="beep")
            clip = replace(whole, pcm=whole.pcm[:desk.fmt.bytes_for(ms)])
            desk.player.play_clip(clip, "say:r1", loop_now())
            await desk.run(1.0)
            assert [report.clip_done for report in desk.reports if report.clip_done] == ["beep"]
            assert self.heard() == clip.pcm

    async def test_a_60_s_burst_stays_bounded(self) -> None:
        async with self.desk() as desk:
            words = " ".join(f"word{index}" for index in range(200))       # 300 ms each
            desk.say(words)
            await desk.run(10.0)
            lead = desk.fmt.rate * (desk.transport.info.lead_ms + 20) // 1000
            assert desk.most_ahead <= lead
            heard = self.heard()
            assert desk.samples(heard) > desk.fmt.rate * 9.5               # and the caller's end never ran dry
            assert vox.encode(words, desk.fmt).startswith(heard)
            cut = desk.player.cut("silence", loop_now())
            assert cut.discarded_ms > 45_000
            await desk.run(1.0)
            assert len(self.heard()) - len(heard) <= desk.fmt.bytes_for(round(self.trip_s * 1000) + 40)

    # ---- the end ----
    async def test_close_ends_the_events_and_is_idempotent(self) -> None:
        async with self.desk() as desk:
            desk.transport.write(vox.encode("bye", desk.fmt))
            await asyncio.sleep(0.1)
            await desk.transport.close()
            await desk.transport.close()
            await asyncio.sleep(0)
            assert desk.events[-1] == TransportClosed("closed")
            count = len(self.heard())
            desk.transport.write(vox.encode("more", desk.fmt), mark="x")
            desk.transport.clear()
            await asyncio.sleep(1.0)
            assert len(self.heard()) - count <= desk.fmt.bytes_for(round(self.trip_s * 1000) + 20)
            assert [event for event in desk.events if not isinstance(event, Played | CallerAudio)] == [
                TransportClosed("closed")]

