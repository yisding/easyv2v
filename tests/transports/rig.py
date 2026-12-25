"""The other ends of the transports, on the loop's clock: a page, a phone line, and an audio device."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
from collections import deque
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from websockets.exceptions import ConnectionClosedOK
from websockets.frames import Close

from easyv2v._clock import now as loop_now
from easyv2v.audio.formats import AudioFormat
from easyv2v.transports.browser import BrowserTransport
from easyv2v.transports.memory import PCM24
from easyv2v.transports.twilio import MULAW8, TwilioTransport

BLOCK_S = 0.005


class FakeSocket:
    """The server's end of a socket. What it sends reaches `received()` after `trip_s`, and answers take as long."""
    def __init__(self, trip_s: float = 0.0) -> None:
        self.trip_s = trip_s
        self.sent: list[str | bytes] = []
        self.closed: tuple[int, str] | None = None
        self._inbox: asyncio.Queue[str | bytes | Exception] = asyncio.Queue()
        self._down: deque[str | bytes] = deque()
        self._up: deque[str | bytes] = deque()

    # ---- what the transport uses ----
    async def send(self, message: str | bytes, /) -> None:
        if self.closed:
            raise self._gone()
        self.sent.append(message)
        self._down.append(message)
        asyncio.get_running_loop().call_later(self.trip_s, lambda: self.received(self._down.popleft()))

    async def recv(self) -> str | bytes:
        item = await self._inbox.get()
        if isinstance(item, Exception):
            self._inbox.put_nowait(item)
            raise item
        return item

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self.closed is None:
            self.closed = (code, reason)
            self._inbox.put_nowait(self._gone())
            asyncio.get_running_loop().call_later(self.trip_s, self.hung_up)

    # ---- what a test uses ----
    def answer(self, message: str | bytes | dict[str, Any]) -> None:
        self._up.append(json.dumps(message) if isinstance(message, dict) else message)
        asyncio.get_running_loop().call_later(self.trip_s, lambda: self._inbox.put_nowait(self._up.popleft()))

    def leave(self) -> None:
        """The other side closes."""
        self.closed = (1001, "")
        self._inbox.put_nowait(self._gone())

    def fail(self) -> None:
        self._inbox.put_nowait(OSError("broken"))

    def json_sent(self) -> list[dict[str, Any]]:
        return [json.loads(message) for message in self.sent if isinstance(message, str)]

    def received(self, message: str | bytes) -> None:
        """At the other side."""

    def hung_up(self) -> None:
        """The other side notices the close: it plays nothing more."""

    @staticmethod
    def _gone() -> Exception:
        return ConnectionClosedOK(Close(1000, ""), None)


class Speaker:
    """Plays a buffer in real time, in blocks of 5 ms."""
    def __init__(self, fmt: AudioFormat, *, stall_after_ms: int | None = None) -> None:
        self.fmt = fmt
        self.heard = bytearray()
        self.buffer = bytearray()
        self.taken = 0                                     # samples of the current epoch
        self.on_block: Callable[[], None] = lambda: None
        self._left = None if stall_after_ms is None else fmt.bytes_for(stall_after_ms)

    async def run(self) -> None:
        due, size = loop_now(), self.fmt.bytes_for(5)
        while True:
            due += BLOCK_S
            await asyncio.sleep(due - loop_now())
            if self._left is not None:
                self._left -= min(size, len(self.buffer))
                if self._left <= 0:
                    continue
            block = self.buffer[:size]
            del self.buffer[:size]
            self.heard += block
            self.taken += len(block) // self.fmt.sample_width
            self.on_block()

    def flush(self) -> None:
        self.buffer.clear()
        self.taken = 0


class FakePage(FakeSocket):
    """The playground page: tagged frames, a report every 100 ms, `cleared`, marks."""
    def __init__(self, trip_s: float = 0.03, *, stall_after_ms: int | None = None) -> None:
        super().__init__(trip_s)
        self.speaker = Speaker(PCM24, stall_after_ms=stall_after_ms)
        self.speaker.on_block = self._report
        self.epoch = 0
        self._marks: deque[tuple[int, str]] = deque()
        self._said, self._blocks = 0, 0
        self.says_cleared = True

    def hung_up(self) -> None:
        self.speaker.flush()

    def received(self, message: str | bytes) -> None:
        if isinstance(message, bytes):
            if struct.unpack_from("<I", message)[0] == self.epoch:
                self.speaker.buffer += message[4:]
            return
        order = json.loads(message)
        if order["type"] == "clear":
            if self.says_cleared:
                self.answer({"type": "cleared", "samples": self.speaker.taken, "epoch": self.epoch})
            self.epoch, self._said = order["epoch"], 0
            self.speaker.flush()
            self._marks.clear()
        elif order["type"] == "mark" and order["epoch"] == self.epoch:
            self._marks.append((order["samples"], order["name"]))

    def _report(self) -> None:
        while self._marks and self._marks[0][0] <= self.speaker.taken:
            self.answer({"type": "mark", "name": self._marks.popleft()[1]})
        self._blocks += 1
        if self._blocks % 20 == 0 and self.speaker.taken > self._said:
            self._said = self.speaker.taken
            self.answer({"type": "played", "samples": self._said, "epoch": self.epoch})


class FakePhone(FakeSocket):
    """Twilio: plays media in order, returns a mark when it is reached, and returns all of them on a clear."""
    def __init__(self, trip_s: float = 0.05, *, stall_after_ms: int | None = None) -> None:
        super().__init__(trip_s)
        self.speaker = Speaker(MULAW8, stall_after_ms=stall_after_ms)
        self.speaker.on_block = self._report
        self._queued = 0
        self._marks: deque[tuple[int, str]] = deque()

    def hung_up(self) -> None:
        self.speaker.flush()

    def received(self, message: str | bytes) -> None:
        order = json.loads(message)
        assert order["streamSid"] == "MZ1"
        if order["event"] == "media":
            pcm = base64.b64decode(order["media"]["payload"])
            self.speaker.buffer += pcm
            self._queued += len(pcm)
        elif order["event"] == "mark":
            self._marks.append((self._queued, order["mark"]["name"]))
        elif order["event"] == "clear":
            self.speaker.flush()
            self._queued = 0
            while self._marks:
                self._return_mark()

    def _report(self) -> None:
        while self._marks and self._marks[0][0] <= self.speaker.taken:
            self._return_mark()

    def _return_mark(self) -> None:
        self.answer({"event": "mark", "streamSid": "MZ1", "mark": {"name": self._marks.popleft()[1]}})


class PortAudioError(Exception):
    pass


class FakeDevice:
    """Stands in for the module sounddevice. Its two streams call back every block, on the loop's thread."""
    PortAudioError = PortAudioError

    def __init__(self, *, latency_s: float = 0.02, stall_after_ms: int | None = None, missing: bool = False) -> None:
        self.latency_s, self.missing = latency_s, missing
        self.taken = bytearray()                           # every sample the output callback has given, silence dropped
        self.streams: list[SimpleNamespace] = []
        self.microphone: deque[bytes] = deque()
        self._blocks_left = None if stall_after_ms is None else stall_after_ms // 10

    def RawOutputStream(self, **options: Any) -> SimpleNamespace:
        def block(size: int) -> None:
            if self._blocks_left is not None:
                self._blocks_left -= 1
                if self._blocks_left < 0:
                    return
            out = bytearray(size)
            options["callback"](memoryview(out), size // 2, None, None)
            if any(out):
                self.taken += out.rstrip(b"\0") + b"\0" * (len(out.rstrip(b"\0")) % 2)
        return self._stream("output", options, block)

    def RawInputStream(self, **options: Any) -> SimpleNamespace:
        def block(size: int) -> None:
            pcm = self.microphone.popleft() if self.microphone else bytes(size)
            options["callback"](memoryview(pcm), size // 2, None, None)
        return self._stream("input", options, block)

    def _stream(self, kind: str, options: dict[str, Any], block: Callable[[int], None]) -> SimpleNamespace:
        if self.missing:
            raise PortAudioError("Error querying device -1")
        assert (options["channels"], options["dtype"]) == (1, "int16")
        tasks: list[asyncio.Task[None]] = []

        async def run() -> None:
            due = loop_now()
            while True:
                block(options["blocksize"] * 2)
                due += options["blocksize"] / options["samplerate"]
                await asyncio.sleep(due - loop_now())

        def stop() -> None:
            for task in tasks:
                task.cancel()
            stream.stopped = True
        stream = SimpleNamespace(kind=kind, options=options, latency=self.latency_s, stopped=False,
                                 start=lambda: tasks.append(asyncio.create_task(run())), abort=stop, close=lambda: None)
        self.streams.append(stream)
        return stream


async def open_page(page: FakePage) -> BrowserTransport:
    transport = BrowserTransport(page)
    await transport.open(PCM24, PCM24)
    return transport


async def open_phone(phone: FakePhone) -> TwilioTransport:
    transport = TwilioTransport(phone, "MZ1", caller_id="+15550100")
    await transport.open(MULAW8, MULAW8)
    return transport
