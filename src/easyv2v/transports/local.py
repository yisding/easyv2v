"""Microphone and speaker of this computer."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import logging
import sys
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any

from easyv2v._clock import now as loop_now
from easyv2v.errors import add_extras, error
from easyv2v.transports.memory import KEYS, PCM16, PCM24, EventQueue, check_formats
from easyv2v.transports.protocol import CallerAudio, KeyPressed, Played, Playhead, TransportInfo

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.transports.protocol import Echo, TransportEvent

_BLOCK_MS = 10                                             # what the echo canceller takes at a time
HALF_DUPLEX = ("easyv2v: half duplex: the voice does not hear you while it speaks. Press Enter to interrupt it. With "
               "headphones use LocalTransport(echo=\"headset\"); for echo cancellation: ")          # and the command

_log = logging.getLogger(__name__)


class LocalTransport:
    """Implements Transport over the default audio devices.

    echo: "headset" is full duplex, "aec" cancels the echo of the speaker, "open" is half duplex. The callbacks run on the
    audio library's thread and share the playout state under a lock. Enter on the terminal is KeyPressed("interrupt")."""
    def __init__(self, *, echo: Echo | None = None) -> None:
        # None: "aec" with the `aec` extra installed, else "open"
        self._explain = False
        if echo is None:
            found = importlib.util.find_spec("livekit") and importlib.util.find_spec("livekit.rtc")
            echo = "aec" if found else "open"
            self._explain = echo == "open"
        self._info = TransportInfo("local", (PCM24, PCM16), (PCM24,), "device", 60, echo)
        self._output = PCM24
        self._events = EventQueue()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._streams: list[Any] = []
        self._canceller: _EchoCanceller | None = None
        self._closed = self._reads_keys = False
        self._lock = threading.Lock()                      # everything below, from both threads
        self._pcm = bytearray()                            # written, not yet taken by the device
        self._epoch = self._written = self._taken = 0      # samples, of this epoch
        self._shown = 0
        self._quiet = 0                                    # samples of silence given to the device since the last audio
        self._latency = 0                                  # samples between the callback and the ear
        self._marks: deque[int] = deque()

    @property
    def info(self) -> TransportInfo:
        return self._info

    async def open(self, input_format: AudioFormat, output_format: AudioFormat) -> None:
        check_formats(self._info, input_format, output_format)
        self._output = output_format
        try:
            device = importlib.import_module("sounddevice")
        except ImportError as why:
            raise error("E202", message="the microphone and speaker need the package sounddevice",
                        fix=add_extras("local")) from why
        except OSError as why:                             # the package is there, the system library is not
            raise error("E203", message=f"no audio on this computer: {why}",
                        fix='install PortAudio (Debian: apt install libportaudio2), or use app.run("browser")') from why
        if self._info.echo == "aec":
            self._canceller = _EchoCanceller(input_format.rate, output_format.rate)
        self._loop = asyncio.get_running_loop()
        try:
            for kind, fmt, callback in (("RawOutputStream", output_format, self._on_output),
                                        ("RawInputStream", input_format, self._on_input)):
                stream = getattr(device, kind)(samplerate=fmt.rate, blocksize=fmt.rate * _BLOCK_MS // 1000, channels=1,
                                               dtype="int16", latency="low", callback=callback)
                self._streams.append(stream)
                if kind == "RawOutputStream":
                    self._latency = int(stream.latency * fmt.rate)
                stream.start()
        except (device.PortAudioError, ValueError) as why:
            self._stop()
            raise error("E203", message=f"the audio device cannot be opened: {why}") from why
        if self._canceller:
            self._canceller.set_delay(sum(stream.latency for stream in self._streams))
        self._watch_keys()
        if self._explain:
            print(HALF_DUPLEX + add_extras("local", "aec"), file=sys.stderr)

    def events(self) -> AsyncIterator[TransportEvent]:
        return self._events.read()

    def write(self, pcm: bytes, *, mark: str | None = None) -> int:
        with self._lock:
            if not self._closed:
                self._pcm += pcm
                self._written += len(pcm) // self._output.sample_width
                if mark is not None:
                    self._marks.append(self._written)
            return self._written

    def playhead(self) -> Playhead:
        with self._lock:
            return Playhead(self._played(), loop_now(), "device", self._epoch)

    def clear(self) -> Playhead:
        """What the device has taken can no longer be stopped and will be heard, so it is part of the final head."""
        with self._lock:
            head = Playhead(self._taken, loop_now(), "device", self._epoch)
            self._pcm.clear()
            self._marks.clear()
            self._epoch += 1
            self._written = self._taken = self._shown = 0
        return head

    async def perform(self, action: str, **args: Any) -> None:
        raise ValueError(f"{self._info.name} cannot {action}")

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._reads_keys and self._loop:
            self._loop.remove_reader(sys.stdin.fileno())
        self._events.close("closed")
        await asyncio.to_thread(self._stop)

    def _stop(self) -> None:
        streams, self._streams = self._streams, []
        for stream in streams:
            stream.abort()
            stream.close()

    # ---- playout; the lock is held ----
    def _played(self) -> int:
        """The last samples taken are still on their way to the ear, unless silence has pushed them out."""
        self._shown = max(self._shown, self._taken - max(0, self._latency - self._quiet))
        return self._shown

    # ---- on the audio thread ----
    def _on_output(self, out: Any, frames: int, time: Any, status: Any) -> None:
        width = self._output.sample_width
        with self._lock:
            pcm = bytes(self._pcm[:frames * width])
            del self._pcm[:len(pcm)]
            taken = len(pcm) // width
            self._taken += taken
            self._quiet = frames - taken if taken else self._quiet + frames
            played, epoch, marked = self._played(), self._epoch, False
            while self._marks and self._marks[0] <= played:
                self._marks.popleft()
                marked = True
        pcm += bytes(frames * width - len(pcm))
        out[:] = pcm
        if self._canceller:
            self._canceller.played(pcm)
        if marked:
            self._post(lambda: self._events.put(Played(Playhead(played, loop_now(), "device", epoch))))

    def _on_input(self, data: Any, frames: int, time: Any, status: Any) -> None:
        pcm = bytes(data)
        if self._canceller:
            pcm = self._canceller.cleaned(pcm)
        self._post(lambda: self._events.put(CallerAudio(pcm, loop_now())))

    def _post(self, step: Callable[[], None]) -> None:
        if self._closed or self._loop is None:
            return
        try:
            self._loop.call_soon_threadsafe(step)
        except RuntimeError:                               # the loop has ended
            pass

    # ---- the terminal ----
    def _watch_keys(self) -> None:
        if self._loop is None or sys.stdin is None or not sys.stdin.isatty():
            return
        try:
            self._loop.add_reader(sys.stdin.fileno(), lambda: self._on_line(sys.stdin.readline()))
            self._reads_keys = True
        except NotImplementedError:                        # Windows: only a thread can wait for the terminal
            threading.Thread(target=self._read_lines, daemon=True, name="local:keys").start()

    def _read_lines(self) -> None:
        while not self._closed:
            line = sys.stdin.readline()
            self._post(lambda line=line: self._on_line(line))              # type: ignore[misc]
            if not line:
                return

    def _on_line(self, line: str) -> None:
        if not line:                                       # the end of the input
            if self._reads_keys and self._loop:
                self._loop.remove_reader(sys.stdin.fileno())
                self._reads_keys = False
        elif not line.strip():
            self._events.put(KeyPressed("interrupt"))
        for key in line.strip():
            if key in KEYS:
                self._events.put(KeyPressed(key))


class _EchoCanceller:
    """WebRTC audio processing from the `aec` extra. It takes blocks of exactly 10 ms, on the audio thread."""
    def __init__(self, input_rate: int, output_rate: int) -> None:
        try:
            self._rtc = importlib.import_module("livekit.rtc")
            module = importlib.import_module("livekit.rtc.apm").AudioProcessingModule
        except ImportError as why:
            raise error("E202", message='echo="aec" needs the package livekit', fix=add_extras("aec")) from why
        self._input_rate, self._output_rate = input_rate, output_rate
        self._delay_ms = 0
        self._failed = False
        self._module = module(echo_cancellation=True, noise_suppression=True, high_pass_filter=True)

    def set_delay(self, seconds: float) -> None:
        self._delay_ms = round(seconds * 1000)

    def played(self, pcm: bytes) -> None:
        try:
            self._module.process_reverse_stream(self._rtc.AudioFrame(pcm, self._output_rate, 1, len(pcm) // 2))
        except RuntimeError:
            self._complain()

    def cleaned(self, pcm: bytes) -> bytes:
        frame = self._rtc.AudioFrame(pcm, self._input_rate, 1, len(pcm) // 2)
        try:
            self._module.set_stream_delay_ms(self._delay_ms)
            self._module.process_stream(frame)
        except RuntimeError:
            self._complain()
            return pcm
        return bytes(frame.data)

    def _complain(self) -> None:
        if not self._failed:
            self._failed = True
            _log.exception("echo cancellation failed; the microphone is passed on as it is")
