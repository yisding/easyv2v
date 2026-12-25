"""A browser page over a WebSocket.

The wire. Binary frames up: microphone, PCM16. Binary frames down: a 4-byte little-endian playback epoch, then PCM16.
JSON down: format{input, output}, ready, clear{epoch} (the epoch that begins), mark{name, epoch, samples}.
JSON up: config{echo}, played{samples, epoch}, cleared{samples, epoch}, mark{name}, key{name}."""

from __future__ import annotations

import asyncio
import json
import logging
import struct
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol

from websockets.exceptions import ConnectionClosed

from easyv2v._clock import now as loop_now
from easyv2v.transports.memory import KEYS, PCM16, PCM24, EventQueue, check_formats
from easyv2v.transports.protocol import CallerAudio, KeyPressed, Played, Playhead, TransportInfo

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.transports.protocol import Precision, TransportClosed, TransportEvent

CONFIG_TIMEOUT_S = 10.0
_EARLY_S = 1.0                                             # what the caller said this long before open() still counts
_FLUSH_S = 1.0                                             # for frames still queued when we close
_STALL_S = 0.6                                             # no report for this long: the player has stopped
_FIRST_DELAY_S = 0.04                                      # one way, until a report has told more
_MOST_DELAY_S = 0.06                                       # assumed one way: with more, the remote buffer would run dry
_DRIFT_S = 0.005                                           # a delay that shrinks by less is clock drift

_log = logging.getLogger(__name__)


# ---- shared by the transports whose player is at the other end of a socket ----------------------------------

class Socket(Protocol):
    """What is needed of websockets' ServerConnection. A closed one raises ConnectionClosed."""
    async def send(self, message: str | bytes, /) -> None: ...
    async def recv(self) -> str | bytes: ...
    async def close(self, code: int = 1000, reason: str = "") -> None: ...


@dataclass(frozen=True, slots=True)
class _Ended:
    written: int; reported: int; head: int


class RemotePlayout:
    """Where a remote player is, from what was written and what it reports.

    A run is audio written without letting the player run dry. The first sample of a run is taken to play at once; the
    shortest delay seen between that clock and a report is the round trip, and any longer delay is a stall. Half the round
    trip is subtracted, so the estimate is what the caller hears now."""
    def __init__(self, rate: int, precision: Precision) -> None:
        self.epoch = self.written = 0
        self._rate, self._precision = rate, precision
        self._reported = self._shown = 0
        self._run_start, self._run_at = 0, 0.0
        self._cursor, self._at, self._news_at = 0.0, 0.0, 0.0      # the clock of the player: this sample, at this time
        self._round_trip: float | None = None
        self._ended: dict[int, _Ended] = {}

    def write(self, samples: int, now: float) -> int:
        if self._clock(now) >= self.written:
            self._run_start, self._run_at = self.written, now
            self._cursor, self._at, self._news_at = self.written, now, now
        self.written += samples
        return self.written

    def head(self, now: float) -> Playhead:
        delay = _FIRST_DELAY_S if self._round_trip is None else min(self._round_trip / 2, _MOST_DELAY_S)
        guess = int(self._clock(now) - delay * self._rate + 1e-3)          # the rounding of float seconds
        self._shown = max(self._shown, self._reported, min(guess, self.written))
        return Playhead(self._shown, now, self._precision, self.epoch, self._shown == self._reported)

    def clear(self, now: float) -> Playhead:
        head = self.head(now)
        self._ended[self.epoch] = _Ended(self.written, self._reported, head.cursor)
        self.epoch += 1
        self.written = self._reported = self._shown = 0
        self._cursor, self._at, self._news_at = 0.0, now, now
        return head

    def report(self, cursor: int, epoch: int, now: float, *, final: bool = False) -> Playhead | None:
        """The player says that it has played this much. None: nothing new. `final`: the exact end of an ended epoch;
        any other report about one is only a lower bound."""
        if epoch != self.epoch:
            ended = self._ended.get(epoch)
            if ended is None:
                return None
            cursor = max(ended.reported, min(cursor, ended.written))
            if not final and cursor <= ended.head:
                return None
            self._ended[epoch] = replace(ended, reported=cursor, head=cursor)
            return Playhead(cursor, now, self._precision, epoch)
        cursor = max(self._reported, min(cursor, self.written))
        if cursor > self._reported:
            clock = max(self._clock(now), float(cursor))
            if self._run_start < cursor < self.written:
                delay = max(0.0, now - self._run_at - (cursor - self._run_start) / self._rate)
                if self._round_trip is None or delay < self._round_trip - _DRIFT_S:
                    self._round_trip = delay
                elif delay < self._round_trip:             # the player's sample clock is a little faster than ours
                    self._run_at -= self._round_trip - delay
                clock = cursor + self._round_trip * self._rate
            self._cursor, self._at, self._news_at = clock, now, now
            self._reported = cursor
            return Playhead(cursor, now, self._precision, epoch)
        return None

    def _clock(self, now: float) -> float:
        return self._cursor + max(0.0, min(now, self._news_at + _STALL_S) - self._at) * self._rate


class SocketTransport(ABC):
    """The part of Transport that does not depend on the message format. Two tasks: one reads, one writes."""
    def __init__(self, socket: Socket, info: TransportInfo) -> None:
        self._socket, self._info = socket, info
        self._input, self._output = info.input_formats[0], info.output_formats[0]
        self._playout = RemotePlayout(self._output.rate, info.precision)
        self._events = EventQueue()
        self._out: deque[tuple[str | bytes, bool]] = deque()       # (message, whether a clear drops it)
        self._wake, self._sent = asyncio.Event(), asyncio.Event()
        self._sent.set()
        self._reader: asyncio.Task[None] | None = None
        self._writer: asyncio.Task[None] | None = None
        self._closing = False

    # ---- the message format ----
    def _opening(self) -> None:
        """Queue what the other side must know first."""

    @abstractmethod
    def _on_message(self, message: str | bytes) -> None:
        """One message from the other side."""

    @abstractmethod
    def _send_audio(self, pcm: bytes, mark: str | None) -> None:
        """Queue one frame, and what asks for a report when it has played."""

    @abstractmethod
    def _send_clear(self) -> None:
        """Queue the order to drop what has not played."""

    # ---- Transport ----
    @property
    def info(self) -> TransportInfo:
        return self._info

    async def open(self, input_format: AudioFormat, output_format: AudioFormat) -> None:
        check_formats(self._info, input_format, output_format)
        self._input, self._output = input_format, output_format
        self._playout = RemotePlayout(output_format.rate, self._info.precision)
        self._events.forget_audio(loop_now() - _EARLY_S)
        self._opening()
        self._start_reading()
        self._writer = asyncio.create_task(self._write(), name=f"{self._info.name}:write")

    async def gone(self) -> TransportClosed:
        """From here on the socket is read, also before open(): only a reader learns that the caller has left."""
        self._start_reading()
        return await self._events.gone()

    def _start_reading(self) -> None:
        if self._reader is None:
            self._reader = asyncio.create_task(self._read(), name=f"{self._info.name}:read")

    def events(self) -> AsyncIterator[TransportEvent]:
        return self._events.read()

    def write(self, pcm: bytes, *, mark: str | None = None) -> int:
        if self._gone or not pcm:
            return self._playout.written
        self._playout.write(len(pcm) // self._output.sample_width, loop_now())
        self._send_audio(pcm, mark)
        return self._playout.written

    def playhead(self) -> Playhead:
        return self._playout.head(loop_now())

    def clear(self) -> Playhead:
        head = self._playout.clear(loop_now())
        self._out = deque(item for item in self._out if not item[1])       # what has not left never plays
        if not self._gone:
            self._send_clear()
        return head

    async def perform(self, action: str, **args: Any) -> None:
        """hangup: the call is over for both sides."""
        if action not in self._info.actions:
            raise ValueError(f"{self._info.name} cannot {action}")
        await self.close()

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        try:
            async with asyncio.timeout(_FLUSH_S):
                if self._writer is not None and not self._writer.done():
                    await self._sent.wait()
        except TimeoutError:
            pass
        finally:
            self._events.close("closed")
            tasks = [task for task in (self._reader, self._writer) if task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._socket.close(1000, "the call is over")

    # ---- the socket ----
    @property
    def _gone(self) -> bool:
        return self._closing or self._events.closed

    def _queue(self, message: str | bytes, *, droppable: bool = False) -> None:
        self._out.append((message, droppable))
        self._sent.clear()
        self._wake.set()

    def _queue_json(self, message: Mapping[str, Any], *, droppable: bool = False) -> None:
        self._queue(json.dumps(message, separators=(",", ":")), droppable=droppable)

    def _reported(self, cursor: int, epoch: int, *, final: bool = False) -> None:
        head = self._playout.report(cursor, epoch, loop_now(), final=final)
        if head is not None:
            self._events.put(Played(head))

    async def _write(self) -> None:
        try:
            while True:
                while self._out:
                    await self._socket.send(self._out.popleft()[0])
                self._sent.set()
                self._wake.clear()
                await self._wake.wait()
        except ConnectionClosed:                           # the reader sees it too, and says so
            pass
        except Exception:
            _log.exception("%s: writing to the socket failed", self._info.name)
            self._events.close("error")
        finally:
            self._out.clear()
            self._sent.set()

    async def _read(self) -> None:
        try:
            while not self._events.closed:
                self._on_message(await self._socket.recv())
        except ConnectionClosed:
            self._events.close("caller_left")
        except Exception:
            _log.exception("%s: reading from the socket failed", self._info.name)
            self._events.close("error")


def parsed(message: str | bytes) -> Mapping[str, Any]:
    """A JSON object from the other side; an empty one when it is anything else."""
    try:
        found = json.loads(message)
    except (ValueError, RecursionError):
        return {}
    return found if isinstance(found, dict) else {}


# ---- the browser ------------------------------------------------------------------------------------------------

class BrowserTransport(SocketTransport):
    """Implements Transport over the playground page's WebSocket. The server builds one per call."""
    def __init__(self, socket: Socket) -> None:
        super().__init__(socket, TransportInfo("browser", (PCM24, PCM16), (PCM24,), "client", 120, "aec"))
        self._marks: dict[str, tuple[int, int]] = {}       # id on the wire -> (epoch, cursor)
        self._last_mark = 0

    async def configure(self) -> bool:
        """Wait for the page's first message, which says how the caller listens. False: it is not our page."""
        try:
            async with asyncio.timeout(CONFIG_TIMEOUT_S):
                config = parsed(await self._socket.recv())
        except (TimeoutError, ConnectionClosed):
            return False
        echo: dict[Any, Literal["headset", "aec", "open"]] = {"headset": "headset", "aec": "aec", "open": "open"}
        if config.get("type") != "config":
            return False
        choice = config.get("echo", "aec")
        self._info = replace(self._info, echo=echo.get(choice, "aec") if isinstance(choice, str) else "aec")
        return True

    def _opening(self) -> None:
        shapes = {name: {"encoding": fmt.encoding, "rate": fmt.rate}
                  for name, fmt in (("input", self._input), ("output", self._output))}
        self._queue_json({"type": "format", **shapes})
        self._queue_json({"type": "ready"})

    def _send_audio(self, pcm: bytes, mark: str | None) -> None:
        epoch, cursor = self._playout.epoch, self._playout.written
        self._queue(struct.pack("<I", epoch) + pcm, droppable=True)
        if mark is not None:
            self._last_mark += 1
            name = f"{self._last_mark}:{mark}"
            self._marks[name] = (epoch, cursor)
            self._queue_json({"type": "mark", "name": name, "epoch": epoch, "samples": cursor}, droppable=True)

    def _send_clear(self) -> None:
        self._queue_json({"type": "clear", "epoch": self._playout.epoch})

    def _on_message(self, message: str | bytes) -> None:
        """Nothing here is trusted: positions are clamped, unknown names are ignored."""
        if isinstance(message, bytes):
            if message and len(message) % self._input.sample_width == 0:
                self._events.put(CallerAudio(message, loop_now()))
            return
        said = parsed(message)
        samples, epoch, name = said.get("samples"), said.get("epoch"), said.get("name")
        match said.get("type"):
            case "played" | "cleared" as kind:
                if type(samples) is int and type(epoch) is int:
                    self._reported(samples, epoch, final=kind == "cleared")
            case "mark":
                if isinstance(name, str) and name in self._marks:
                    epoch, cursor = self._marks.pop(name)
                    self._reported(cursor, epoch)
            case "key":
                if isinstance(name, str) and (name in KEYS or name == "interrupt"):
                    self._events.put(KeyPressed(name))
