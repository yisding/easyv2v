"""A Transport whose playhead moves only when the test says so."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from easyv2v.errors import error
from easyv2v.testing import vox
from easyv2v.transports.protocol import CallerAudio, KeyPressed, Played, Playhead, TransportClosed
from tests.support.build import make_transport_info

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.transports.protocol import TransportEvent, TransportInfo


@dataclass
class Epoch:
    """What was written between two clear() calls, and how much of it was played."""
    pcm: bytearray = field(default_factory=bytearray)
    played: int = 0                                        # samples
    marks: dict[str, int] = field(default_factory=dict)    # mark -> the cursor it confirms


class FakeTransport:
    """Implements Transport. Nothing plays by itself: `play(ms)` moves the playhead and reports it.

    `late` is what an ended epoch turns out to have played beyond the head clear() returned: see `report_late()`."""
    def __init__(self, info: TransportInfo | None = None, *, output_format: AudioFormat | None = None) -> None:
        self._info = info or make_transport_info()
        self.input_format = self._info.input_formats[0]
        self.output_format = output_format or self._info.output_formats[0]
        self.now = 0.0                                     # stamped on every playhead; a test sets it
        self.opened = False
        self.closed = False
        self.epochs: list[Epoch] = [Epoch()]
        self.clears: list[Playhead] = []
        self.performed: list[tuple[str, dict[str, Any]]] = []
        self._events: asyncio.Queue[TransportEvent] = asyncio.Queue()

    # ---- what a test does ----
    def play(self, ms: int, *, confirmed: bool = True, report: bool = True) -> Playhead:
        """Play up to `ms` more of what was written. The report is queued as Played and returned."""
        return self.play_to(self._now_playing.played + self.output_format.rate * ms // 1000, confirmed=confirmed,
                            report=report)

    def play_all(self) -> Playhead:
        return self.play_to(self.written)

    def play_to(self, cursor: int, *, confirmed: bool = True, report: bool = True) -> Playhead:
        """Move the playhead to a sample position, never backwards and never past what was written."""
        epoch = self._now_playing
        epoch.played = max(epoch.played, min(cursor, self.written))
        head = self._head(len(self.epochs) - 1, confirmed)
        if report:
            self.feed(Played(head))
        return head

    def report_late(self, cursor: int, *, epoch: int = -1) -> Playhead:
        """The more exact report that arrives after clear(): an ended epoch had played up to `cursor`."""
        index = len(self.epochs) - 2 if epoch < 0 else epoch
        if not 0 <= index < len(self.epochs) - 1:
            raise ValueError("report_late() is about an epoch that clear() has ended")
        self.epochs[index].played = min(cursor, self._samples(self.epochs[index]))
        head = self._head(index, True)
        self.feed(Played(head))
        return head

    def hear(self, pcm: bytes) -> None:
        """The caller's microphone."""
        self.feed(CallerAudio(pcm, self.now))

    def press(self, key: str) -> None:
        self.feed(KeyPressed(key))

    def hang_up(self) -> None:
        self.feed(TransportClosed("caller_left"))

    def feed(self, event: TransportEvent) -> None:
        self._events.put_nowait(event)

    @property
    def written(self) -> int:
        """Samples written in the current epoch."""
        return self._samples(self._now_playing)

    @property
    def played_pcm(self) -> bytes:
        """Every byte the caller has heard, across epochs."""
        width = self.output_format.sample_width
        return b"".join(bytes(epoch.pcm[:epoch.played * width]) for epoch in self.epochs)

    def ground_truth(self) -> str:
        """The words in what was played. Works for vox audio."""
        return vox.decode(self.played_pcm, self.output_format)

    # ---- Transport ----
    @property
    def info(self) -> TransportInfo:
        return self._info

    async def open(self, input_format: AudioFormat, output_format: AudioFormat) -> None:
        if input_format not in self._info.input_formats or output_format not in self._info.output_formats:
            raise error("E103", message=f"{self._info.name} cannot carry {input_format} in and {output_format} out")
        self.input_format, self.output_format = input_format, output_format
        self.opened = True

    async def events(self) -> AsyncIterator[TransportEvent]:
        """Ends after TransportClosed."""
        while True:
            event = await self._events.get()
            yield event
            if isinstance(event, TransportClosed):
                return

    def write(self, pcm: bytes, *, mark: str | None = None) -> int:
        if len(pcm) % self.output_format.sample_width:
            raise ValueError("a frame must hold whole samples")
        if not self.closed:
            self._now_playing.pcm += pcm
            if mark is not None:
                self._now_playing.marks[mark] = self.written
        return self.written

    def playhead(self) -> Playhead:
        return self._head(len(self.epochs) - 1, False)

    def clear(self) -> Playhead:
        head = self._head(len(self.epochs) - 1, True)
        self.clears.append(head)
        self.epochs.append(Epoch())
        return head

    async def perform(self, action: str, **args: Any) -> None:
        if action not in self._info.actions:
            raise ValueError(f"{self._info.name} cannot {action}")
        self.performed.append((action, args))

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.feed(TransportClosed("closed"))

    @property
    def _now_playing(self) -> Epoch:
        return self.epochs[-1]

    def _samples(self, epoch: Epoch) -> int:
        return len(epoch.pcm) // self.output_format.sample_width

    def _head(self, index: int, confirmed: bool) -> Playhead:
        return Playhead(self.epochs[index].played, self.now, self._info.precision, index, confirmed)
