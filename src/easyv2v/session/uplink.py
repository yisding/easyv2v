"""Clocked caller audio on its way to the model."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from easyv2v._clock import now as loop_now
from easyv2v.audio.pcm import silence
from easyv2v.audio.resample import Resampler
from easyv2v.audio.vad import EnergyVad
from easyv2v.session.ports import CallerVoice

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.session.ports import Input
    from easyv2v.transports.protocol import Echo

FRAME_MS = 20
_FRAME_S = FRAME_MS / 1000
BACKLOG_FRAMES = 200 // FRAME_MS                 # most caller audio that may wait here
_REPAY_ABOVE = 40 // FRAME_MS                    # a longer backlog is worked off by dropping frames without speech
_EARLY_S = 1.0                                   # caller audio from before the start that is still worth sending
_LATE_FRAMES = 10                                # further behind the clock than this: skip ahead instead of catching up


@dataclass(frozen=True, slots=True)
class _Frame:
    pcm: bytes; at: float; voiced: bool


class Uplink:
    """Every 20 ms writes exactly one frame to `push`: caller audio if there is some, silence if not.

    source, target: the transport's input format and the model's. push: LinkSupervisor.push_audio. post: Core.post.
    feed_silence: read at every frame; True while the model must not hear the caller (muted, half duplex while the voice is
    audible, a non-interruptible clip). deaf: read at every frame; True while the local VAD must not hear the caller either
    (muted, half duplex). By default that is feed_silence on a transport with echo "open". A clip feeds silence without
    deafness, so that the caller's speech during it is still noticed. voice_audible: raises the VAD threshold on "aec"."""
    def __init__(self, *, source: AudioFormat, target: AudioFormat, echo: Echo, push: Callable[[bytes], None],
                 post: Callable[[Input], None], feed_silence: Callable[[], bool], deaf: Callable[[], bool] | None = None,
                 voice_audible: Callable[[], bool] = lambda: False) -> None:
        self._push, self._post = push, post
        self._feed_silence, self._voice_audible = feed_silence, voice_audible
        self._deaf = deaf or (lambda: echo == "open" and feed_silence())
        self._resampler = Resampler(source, target)
        self._silence = silence(source, FRAME_MS)
        self._frame_bytes = source.bytes_for(FRAME_MS)
        self._vad = EnergyVad(source)
        self._raised = EnergyVad(source, raised=True) if echo == "aec" else None
        self._hears = [False, False]                     # what each of the two detectors reports now
        self._speaking = False
        self._heard_at: deque[float] = deque(maxlen=250)          # when the last frames fed to the detectors arrived
        self._fed = 0
        self._partial = b""
        self._backlog: deque[_Frame] = deque()
        self._limit = int(_EARLY_S / _FRAME_S)           # before the start; afterwards it falls to BACKLOG_FRAMES
        self._running = False
        # counts since the start, in ms, for audio_second and for tests
        self.received_ms = 0                             # caller audio that arrived
        self.sent_ms = 0                                 # frames written to the model, silence included
        self.inserted_ms = 0                             # silence written because no caller audio was there
        self.dropped_ms = 0                              # caller audio dropped: backlog, repayment, stale

    @property
    def backlog_ms(self) -> int:
        return len(self._backlog) * FRAME_MS

    @property
    def last_voiced_at(self) -> float | None:
        """When the last frame with speech arrived, for the detector in use; the edge at its end comes 200 ms later. None
        before any speech, and when it is more than 5 s ago."""
        return self._arrival(self._detector().last_voiced_frame)

    def on_audio(self, pcm: bytes, now: float) -> None:
        """Caller audio, in the transport's input format, in chunks of any size."""
        data = self._partial + pcm
        whole = len(data) - len(data) % self._frame_bytes
        self._partial = data[whole:]
        for start in range(0, whole, self._frame_bytes):
            frame = data[start:start + self._frame_bytes]
            self.received_ms += FRAME_MS
            self._backlog.append(_Frame(frame, now, self._listen(frame, now)))
        while len(self._backlog) > self._limit:
            self._drop(0)

    def step(self, now: float) -> None:
        """Write one frame. run() calls this on its clock."""
        if not self._running:                            # the first frame: audio from before the start may be old
            self._running = True
            while self._backlog and now - self._backlog[0].at > _EARLY_S:
                self._drop(0)
        self._repay()
        self._limit = max(BACKLOG_FRAMES, min(self._limit, len(self._backlog)))
        if self._backlog:
            frame = self._backlog.popleft().pcm
        else:
            frame = self._silence
            self.inserted_ms += FRAME_MS
            self._listen(frame, now)                     # a transport that sends nothing while the caller is quiet
        self.sent_ms += FRAME_MS
        self._push(self._resampler.feed(self._silence if self._feed_silence() else frame))

    async def run(self) -> None:
        """The clock. Deadlines accumulate, so a late wake-up does not slow the stream down."""
        due = loop_now()
        while True:
            now = loop_now()
            if now - due > _LATE_FRAMES * _FRAME_S:
                due = now
            self.step(now)
            due += _FRAME_S
            await asyncio.sleep(max(0.0, due - loop_now()))

    # ---- backlog ----
    def _repay(self) -> None:
        """Silence inserted during jitter would stay behind as delay. Drop frames without speech until it is gone."""
        index = 0
        while len(self._backlog) > _REPAY_ABOVE and index < len(self._backlog):
            if self._backlog[index].voiced:
                index += 1
            else:
                self._drop(index)

    def _drop(self, index: int) -> None:
        del self._backlog[index]
        self.dropped_ms += FRAME_MS

    # ---- caller voice activity ----
    def _listen(self, frame: bytes, now: float) -> bool:
        """Feed the detectors, post an edge, and say whether this frame holds speech."""
        if self._deaf():
            frame = self._silence
        self._heard_at.append(now)
        self._fed += 1
        self._hears[0] = self._after(self._vad.feed(frame), self._hears[0])
        if self._raised is not None:
            self._hears[1] = self._after(self._raised.feed(frame), self._hears[1])
        detector = self._detector()
        hears = self._hears[detector is self._raised]
        if hears != self._speaking:
            self._speaking = hears
            self._post(CallerVoice(at=now, speaking=self._speaking, last_voiced_at=self._arrival(detector.last_voiced_frame)))
        return detector.last_voiced_frame == self._fed - 1

    def _detector(self) -> EnergyVad:
        return self._raised if self._raised is not None and self._voice_audible() else self._vad

    @staticmethod
    def _after(edge: bool | None, before: bool) -> bool:
        return before if edge is None else edge

    def _arrival(self, index: int) -> float | None:
        """When frame number `index` reached us."""
        back = self._fed - index
        return self._heard_at[-back] if 0 <= index and 0 < back <= len(self._heard_at) else None
