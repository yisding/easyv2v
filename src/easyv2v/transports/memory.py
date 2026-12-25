"""An in-process transport with a virtual playout clock."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from easyv2v._clock import now as loop_now
from easyv2v.audio.formats import AudioFormat
from easyv2v.errors import error
from easyv2v.transports.protocol import CallerAudio, Played, Playhead, TransportClosed, TransportInfo

if TYPE_CHECKING:
    from easyv2v.transports.protocol import Echo, Precision, TransportEvent

PCM24, PCM16 = AudioFormat("pcm16", 24_000), AudioFormat("pcm16", 16_000)
KEYS = frozenset("0123456789*#")
REPORT_S = 0.1                                             # between two progress reports, on every remote player
LATE_S = 0.06                                              # late_cleared: how long the player goes on after a clear
STALE_S, CLEARED_S = 0.05, 0.1                             # after a clear: an old report arrives, then the exact one
_PAUSE_S = 0.2                                             # a longer gap separates two stretches of speech
_EPS = 1e-3                                                # samples: hides the rounding of float seconds


# ---- shared by the transports of this package ---------------------------------------------------------------

class EventQueue:
    """The events of one transport, for its one reader. Iteration ends after TransportClosed."""
    def __init__(self) -> None:
        self._queue: asyncio.Queue[TransportEvent] = asyncio.Queue()
        self._last: TransportClosed | None = None
        self._ended = asyncio.Event()

    @property
    def closed(self) -> bool:
        return self._last is not None

    def put(self, event: TransportEvent) -> None:
        if not self.closed:
            self._queue.put_nowait(event)
            if isinstance(event, TransportClosed):
                self._last = event
                self._ended.set()

    def close(self, reason: Literal["caller_left", "error", "closed"]) -> None:
        self.put(TransportClosed(reason))

    async def gone(self) -> TransportClosed:
        """Returns when TransportClosed has come, whether or not anybody reads."""
        await self._ended.wait()
        assert self._last is not None
        return self._last

    def forget_audio(self, before: float) -> None:
        """Drop the audio that came before this time, and nothing else."""
        waiting = [self._queue.get_nowait() for _ in range(self._queue.qsize())]
        for event in waiting:
            if not isinstance(event, CallerAudio) or event.at >= before:
                self._queue.put_nowait(event)

    async def read(self) -> AsyncIterator[TransportEvent]:
        while not (self.closed and self._queue.empty()):
            yield await self._queue.get()


def check_formats(info: TransportInfo, input_format: AudioFormat, output_format: AudioFormat) -> None:
    if input_format not in info.input_formats or output_format not in info.output_formats:
        raise error("E103", message=f"{info.name} cannot carry {input_format} in and {output_format} out",
                    fix="open it with formats that its info lists")


# ---- the transport ----------------------------------------------------------------------------------------------

@dataclass
class Run:
    """Audio played without a gap: `pcm` starts at sample `start` of its epoch, at loop time `at`."""
    epoch: int; start: int; at: float
    pcm: bytearray = field(default_factory=bytearray)


class MemoryTransport:
    """Implements Transport in process: a virtual playout clock, scriptable faults and a ground-truth record.

    decoder: turns the audio that was played into its words, for ground_truth(). network_ms: how long events take from the
    caller to us. faults, by name:
      late_cleared       after a clear the player goes on for 60 ms, and says so 100 ms after the clear
      old_epoch_report   50 ms after a clear, the last progress report from before it arrives
      stall_playhead     playout stops where a marked frame begins, until the next clear
      marks_burst        a clear returns every outstanding mark at once, as Twilio does"""
    def __init__(self, *, precision: Precision = "device", phone: bool = False, echo: Echo = "headset",
                 decoder: Callable[[bytes, AudioFormat], str] | None = None, faults: Sequence[str] = (),
                 network_ms: int = 0) -> None:
        self._info = TransportInfo("memory", (PCM24, PCM16), (PCM24,), precision, 20, echo, phone,
                                   frozenset({"hangup"} if phone else ()), "+15550100" if phone else None)
        self.input_format, self.output_format = PCM24, PCM24
        self.opened = asyncio.Event()
        self.performed: list[tuple[str, dict[str, Any]]] = []
        self.runs: list[Run] = []                          # everything played; only the last may hold unplayed audio
        self._decoder, self._faults, self._network_s = decoder, frozenset(faults), network_ms / 1000
        self._events = EventQueue()
        self._in_transit: deque[TransportEvent] = deque()
        self._epoch = self._written = self._reported = 0
        self._marks: deque[int] = deque()                  # cursors of this epoch, in the order written
        self._stalled_at: int | None = None                # cursor beyond which nothing plays
        self._busy_until = 0.0                             # the player is still finishing the epoch before
        self._timer: asyncio.TimerHandle | None = None
        self._closed_at: float | None = None
        self._seen = 0.0

    # ---- what the caller's side does ----
    def feed(self, event: TransportEvent) -> None:
        """An event from the caller, on its way to us."""
        if self._closed_at is not None:
            return
        self._in_transit.append(event)
        if self._network_s:
            asyncio.get_running_loop().call_later(self._network_s, self._arrive)
        else:
            self._arrive()

    def _arrive(self) -> None:
        event = self._in_transit.popleft()
        if isinstance(event, CallerAudio):
            event = CallerAudio(event.pcm, loop_now())
        self._events.put(event)

    @property
    def closed(self) -> bool:
        return self._closed_at is not None

    def played_runs(self, first: int = 0) -> Iterator[tuple[Run, bytes, bool]]:
        """From run number `first`: (run, the bytes of it that were played, whether it begins a new stretch of speech)."""
        for index in range(first, len(self.runs)):
            run, before = self.runs[index], self.runs[index - 1] if index else None
            if index < len(self.runs) - 1 or run.epoch != self._epoch:
                pcm = bytes(run.pcm)
            else:
                pcm = bytes(run.pcm[:max(0, self._played(self._now()) - run.start) * self.output_format.sample_width])
            yield run, pcm, before is None or run.epoch != before.epoch or run.at - self._end(before) >= _PAUSE_S

    def ground_truth(self) -> str | None:
        # the words decoded from the samples that were played
        """None without a decoder."""
        if self._decoder is None:
            return None
        stretches: list[bytearray] = []
        for _, pcm, begins in self.played_runs():
            if begins:
                stretches.append(bytearray())
            stretches[-1] += pcm
        words = (self._decoder(bytes(pcm), self.output_format) for pcm in stretches)
        return " ".join(text for text in words if text)

    # ---- Transport ----
    @property
    def info(self) -> TransportInfo:
        return self._info

    async def open(self, input_format: AudioFormat, output_format: AudioFormat) -> None:
        check_formats(self._info, input_format, output_format)
        self.input_format, self.output_format = input_format, output_format
        self.opened.set()

    async def gone(self) -> TransportClosed:
        return await self._events.gone()

    def events(self) -> AsyncIterator[TransportEvent]:
        return self._events.read()

    def write(self, pcm: bytes, *, mark: str | None = None) -> int:
        if self._closed_at is not None or not pcm:
            return self._written
        now, start = self._now(), self._written
        run = self.runs[-1] if self.runs else None
        begins = max(now, self._busy_until)
        if run is None or run.epoch != self._epoch or (self._played(now) >= start and begins - self._end(run) > 1e-3):
            run = Run(self._epoch, start, begins)
            self.runs.append(run)
        run.pcm += pcm
        self._written += len(pcm) // self.output_format.sample_width
        if mark is not None:
            self._marks.append(self._written)
            if "stall_playhead" in self._faults and self._stalled_at is None:
                self._stalled_at = start
        self._wake(now)
        return self._written

    def playhead(self) -> Playhead:
        now = self._now()
        return self._head(self._played(now), now)

    def clear(self) -> Playhead:
        now = self._now()
        head = self._head(self._played(now), now)
        final, epoch, reported = head.cursor, self._epoch, self._reported
        if "late_cleared" in self._faults and self._stalled_at is None and self._closed_at is None:
            final = min(self._written, self._played(now + LATE_S))
            self._busy_until = now + LATE_S if final > head.cursor else now
        if self.runs and self.runs[-1].epoch == epoch:
            run = self.runs[-1]
            del run.pcm[max(0, final - run.start) * self.output_format.sample_width:]
        self._epoch, self._written, self._reported, self._stalled_at = epoch + 1, 0, 0, None
        if "marks_burst" in self._faults:
            for cursor in self._marks:
                asyncio.get_running_loop().call_soon(self._mark_returned, cursor, epoch)
        self._marks.clear()
        if "old_epoch_report" in self._faults:
            self._report_later(STALE_S, reported, epoch)
        if "late_cleared" in self._faults:
            self._report_later(CLEARED_S, final, epoch)
        return head

    async def perform(self, action: str, **args: Any) -> None:
        """hangup: the call is over for both sides."""
        if action not in self._info.actions:
            raise ValueError(f"{self._info.name} cannot {action}")
        self.performed.append((action, args))
        await self.close()

    async def close(self) -> None:
        if self._closed_at is None:
            self._closed_at = self._now()
            if self._timer:
                self._timer.cancel()
            self._events.close("closed")

    # ---- the playout clock ----
    def _now(self) -> float:
        """Where no loop runs any more, the last time that was seen."""
        if self._closed_at is not None:
            return self._closed_at
        try:
            self._seen = loop_now()
        except RuntimeError:
            pass
        return self._seen

    def _end(self, run: Run) -> float:
        return run.at + len(run.pcm) / self.output_format.sample_width / self.output_format.rate

    def _played(self, now: float) -> int:
        run = self.runs[-1] if self.runs else None
        if run is None or run.epoch != self._epoch:
            return 0
        cursor = run.start + max(0, int((now - run.at) * self.output_format.rate + _EPS))
        return min(cursor, self._written if self._stalled_at is None else self._stalled_at)

    def _head(self, cursor: int, now: float) -> Playhead:
        sure = self._info.precision == "device" or (self._info.precision != "clock" and cursor == self._reported)
        return Playhead(cursor, now, self._info.precision, self._epoch, sure)

    # ---- reports: every 100 ms while something plays, and at every mark ----
    def _wake(self, now: float) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None
        rate, played = self.output_format.rate, self._played(now)
        if self._stalled_at == played or self._reported >= self._written:
            return
        due = min([self._reported + round(REPORT_S * rate), *list(self._marks)[:1]])
        if due <= self._written:                           # the rest of a sentence waits for the next audio or mark
            run = self.runs[-1]
            wait = max(0.0, run.at + (due - run.start) / rate - now)
            self._timer = asyncio.get_running_loop().call_later(wait, self._report)

    def _report(self) -> None:
        now = self._now()
        self._timer = None
        played = self._played(now)
        while self._marks and self._marks[0] <= played:
            self._mark_returned(self._marks.popleft(), self._epoch)
        if played > self._reported:
            self._reported = played
            self._send(played, self._epoch)
        self._wake(now)

    def _mark_returned(self, cursor: int, epoch: int) -> None:
        """A mark from before a clear also comes back when it was not played, so it says nothing."""
        if epoch == self._epoch:
            self._reported = cursor
            self._send(cursor, epoch)

    def _report_later(self, delay_s: float, cursor: int, epoch: int) -> None:
        asyncio.get_running_loop().call_later(delay_s, self._send, cursor, epoch)

    def _send(self, cursor: int, epoch: int) -> None:
        confirmed = self._info.precision != "clock"
        self.feed(Played(Playhead(cursor, self._now(), self._info.precision, epoch, confirmed)))
