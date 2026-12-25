"""Energy-based voice activity detection for caller audio."""

from __future__ import annotations

from typing import TYPE_CHECKING

from easyv2v.audio.pcm import rms

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat

_ONSET_FRAMES = 3                                          # 60 ms of voice in a row
_OFFSET_FRAMES = 10                                        # 200 ms without it
_MIN_LEVEL = 0.01                                          # linear RMS; nothing below it is ever voice
_RAISED = 3.0                                              # about 10 dB, for echo that the canceller left over
_ABOVE_NOISE = 3.0                                         # voice is this far above the noise floor
_STAY = 0.6                                                # once speaking, this share of the level is enough
_FALL, _RISE = 0.5, 0.01                                   # per frame: the floor drops at once and climbs in seconds
_MAX_NOISE = 0.02                                          # a long loud sentence is never taken for noise


class EnergyVad:
    """One 20 ms frame per feed()."""
    def __init__(self, fmt: AudioFormat, *, raised: bool = False) -> None:
        # raised: the higher threshold used with echo="aec"
        self._fmt = fmt
        self._least = _MIN_LEVEL * (_RAISED if raised else 1.0)
        self._noise = 0.0                                  # adaptive floor, linear RMS
        self._speaking = False
        self._run = 0                                      # frames in a row that disagree with `_speaking`
        self._frames = 0
        self._last_voiced = -1

    def feed(self, frame: bytes) -> bool | None:
        # True: onset (three voiced frames). False: offset. None: no edge
        level = rms(frame, self._fmt)
        needed = max(self._least, self._noise * _ABOVE_NOISE) * (_STAY if self._speaking else 1.0)
        voiced = level > needed
        self._noise += (level - self._noise) * (_FALL if level < self._noise else _RISE)
        self._noise = min(self._noise, _MAX_NOISE)
        if voiced:
            self._last_voiced = self._frames
        self._frames += 1
        self._run = self._run + 1 if voiced != self._speaking else 0
        if self._run < (_OFFSET_FRAMES if self._speaking else _ONSET_FRAMES):
            return None
        self._speaking, self._run = voiced, 0
        return voiced

    @property
    def last_voiced_frame(self) -> int:
        # index of the last voiced 20 ms frame fed
        """Counted from 0; -1 before any voice."""
        return self._last_voiced
