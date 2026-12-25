"""The caller's side of the probes: a live voice reads each line once, and the audio is kept for every later run."""

from __future__ import annotations

import asyncio
import hashlib
import wave
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from easyv2v._clock import now
from easyv2v.audio.pcm import rms, silence
from easyv2v.errors import EasyV2VError, error
from easyv2v.transports.memory import PCM24, MemoryTransport
from easyv2v.transports.protocol import CallerAudio

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.session.session import Session

FLOOR = 0.003                                              # audio energy above this is speech
TRIES = 3                                                  # a line that is not read word for word is read again
IDLE_CLOSE_S = 20.0                                        # the reader hangs up: open time is billed
READER = ("You lend your voice to a caller in a test. When you are given a line, read exactly that line aloud, once, in a natural "
          "voice. Say nothing else, and never answer it.")


class CallerSpeech:
    """`line(text)` is the PCM24 audio of a caller line. One live session, opened at the first line that is not in the cache,
    reads all that are missing; it closes when none has been asked for in a while."""
    def __init__(self, folder: Path, voice: str, open_reader: Callable[[MemoryTransport], Session]) -> None:
        self.read = 0                                      # lines read live
        self._folder, self._voice, self._open = folder, voice, open_reader
        self._one_at_a_time = asyncio.Lock()
        self._session: Session | None = None
        self._ended: asyncio.Task[object] | None = None
        self._microphone: asyncio.Task[None] | None = None

    def path(self, text: str) -> Path:
        return self._folder / f"{hashlib.sha256(f'{self._voice}|{text}'.encode()).hexdigest()[:20]}.wav"

    async def line(self, text: str) -> bytes:
        async with self._one_at_a_time:
            path = self.path(text)
            if not path.exists():
                self._keep(path, await self._read_aloud(text))
            with wave.open(str(path), "rb") as recording:
                return recording.readframes(recording.getnframes())

    async def aclose(self) -> None:
        """Hang up, if the reader is there."""
        session, self._session = self._session, None
        tasks = [task for task in (self._microphone, self._ended) if task is not None]
        self._microphone = self._ended = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks)
        if session is not None:
            await session.stop()

    # ---- the live session ----
    async def _read_aloud(self, text: str) -> bytes:
        failure: EasyV2VError | None = None
        for _ in range(TRIES):
            session, line = await self._reader()
            before = sum(len(pcm) for _, pcm, _ in line.played_runs())
            receipt = await session.steer.say(text, exact="checked", key="line")
            await _quiet(line)
            pcm = b"".join(pcm for _, pcm, _ in line.played_runs())[before:]
            if receipt.proven and (spoken := trimmed(pcm)):
                self.read += 1
                return spoken
            failure = error("E409", message=f"the voice did not read {text!r} word for word: {receipt.why}")
        assert failure is not None
        raise failure

    async def _reader(self) -> tuple[Session, MemoryTransport]:
        if self._session is None or self._ended is None or self._ended.done():
            await self.aclose()
            self._line = line = MemoryTransport()
            self._session = session = self._open(line)
            await session.start()
            self._ended = asyncio.create_task(session.wait_closed())
            self._microphone = asyncio.create_task(_listen(line))
        return self._session, self._line

    def _keep(self, path: Path, pcm: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".part")
        with wave.open(str(unfinished), "wb") as recording:
            recording.setnchannels(1)
            recording.setsampwidth(PCM24.sample_width)
            recording.setframerate(PCM24.rate)
            recording.writeframes(pcm)
        unfinished.replace(path)


def loud(pcm: bytes, fmt: AudioFormat = PCM24) -> list[int]:
    """Where the 20 ms frames begin that hold speech."""
    size = fmt.bytes_for(20)
    return [at for at in range(0, len(pcm) - size + 1, size) if rms(pcm[at:at + size], fmt) > FLOOR]


def trimmed(pcm: bytes) -> bytes:
    """Without the quiet at both ends."""
    found = loud(pcm)
    return pcm[found[0]:found[-1] + PCM24.bytes_for(20)] if found else b""


async def _listen(line: MemoryTransport) -> None:
    """A caller who says nothing. The provider's clock advances only with audio."""
    due, quiet = now(), silence(PCM24, 20)
    while True:
        line.feed(CallerAudio(quiet))
        due += 0.02
        await asyncio.sleep(max(0.0, due - now()))


async def _quiet(line: MemoryTransport, for_s: float = 0.6, limit_s: float = 20.0) -> None:
    """Until no new speech has been played for this long: a receipt can be final before the last word is."""
    end, seen, since = now() + limit_s, -1, now()
    while now() < end and now() - since < for_s:
        played = sum(len(loud(pcm)) for _, pcm, _ in line.played_runs())
        if played != seen:
            seen, since = played, now()
        await asyncio.sleep(0.05)
