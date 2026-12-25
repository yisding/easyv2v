"""Stand-ins for easyv2v.audio (pcm, resample, vad), deliberately plain: enough for the tests of other packages.

Use the `simple_audio` fixture (tests/conftest.py). It fills only what is still a stub. Samples are handled as PCM16;
G.711 is only produced as silence. Do not test audio quality against these; tests/audio does that against the real code."""

from __future__ import annotations

import array
import math
import sys
from typing import TYPE_CHECKING

import pytest

from tests.support.stand_in import fill_all

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat

_G711_SILENCE = {"mulaw": b"\xff", "alaw": b"\xd5"}


def _samples(pcm: bytes, fmt: AudioFormat) -> array.array[int]:
    if fmt.encoding != "pcm16":
        raise NotImplementedError(f"the audio stand-ins read PCM16 only, not {fmt.encoding}")
    samples = array.array("h", pcm[:len(pcm) - len(pcm) % 2])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def _pcm(samples: array.array[int]) -> bytes:
    if sys.byteorder == "big":
        samples = array.array("h", samples)
        samples.byteswap()
    return samples.tobytes()


def rms(pcm: bytes, fmt: AudioFormat) -> float:
    samples = _samples(pcm, fmt)
    return math.sqrt(sum(value * value for value in samples) / len(samples)) / 32768 if samples else 0.0


def silence(fmt: AudioFormat, ms: int) -> bytes:
    return _G711_SILENCE.get(fmt.encoding, b"\x00") * fmt.bytes_for(ms)


def to_pcm16(pcm: bytes, fmt: AudioFormat) -> bytes:
    return _pcm(_samples(pcm, fmt))


def from_pcm16(pcm: bytes, fmt: AudioFormat) -> bytes:
    return _pcm(_samples(pcm, fmt))


def apply_gain(pcm: bytes, fmt: AudioFormat, from_db: float, to_db: float) -> bytes:
    samples = _samples(pcm, fmt)
    last = max(len(samples) - 1, 1)
    for index, value in enumerate(samples):
        gain = 10 ** ((from_db + (to_db - from_db) * index / last) / 20)
        samples[index] = max(-32768, min(32767, round(value * gain)))
    return _pcm(samples)


def _convertible(src: AudioFormat, dst: AudioFormat) -> bool:
    return src == dst or (src.encoding == "pcm16" and dst.encoding == "pcm16")


class Resampler:
    """Identity for equal formats; otherwise PCM16 at another rate by picking the nearest earlier sample."""
    def __init__(self, src: AudioFormat, dst: AudioFormat) -> None:
        if not _convertible(src, dst):
            raise NotImplementedError(f"the Resampler stand-in converts PCM16 rates only, not {src} to {dst}")
        self.src, self.dst = src, dst
        self._taken = 0                                    # source samples consumed
        self._given = 0                                    # output samples produced

    def feed(self, pcm: bytes) -> bytes:
        if self.src == self.dst:
            return pcm
        samples = _samples(pcm, self.src)
        out = array.array("h")
        while self._given * self.src.rate // self.dst.rate < self._taken + len(samples):
            out.append(samples[self._given * self.src.rate // self.dst.rate - self._taken])
            self._given += 1
        self._taken += len(samples)
        return _pcm(out)


class EnergyVad:
    """Onset after three voiced frames, offset after ten quiet ones. A frame is voiced above a fixed RMS."""
    def __init__(self, fmt: AudioFormat, *, raised: bool = False) -> None:
        self._fmt = fmt
        self._threshold = 0.03 if raised else 0.01
        self._speaking = False
        self._run = 0                                      # frames in a row that disagree with `_speaking`
        self._frames = 0
        self._last_voiced = -1

    def feed(self, frame: bytes) -> bool | None:
        voiced = rms(frame, self._fmt) > self._threshold
        if voiced:
            self._last_voiced = self._frames
        self._frames += 1
        self._run = self._run + 1 if voiced != self._speaking else 0
        if self._run >= (10 if self._speaking else 3):
            self._speaking, self._run = voiced, 0
            return voiced
        return None

    @property
    def last_voiced_frame(self) -> int:
        return self._last_voiced


def install(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fill what is still a stub, for one test. Returns the names that were filled."""
    return [
        *fill_all(monkeypatch, "easyv2v.audio.pcm", {"rms": rms, "silence": silence, "to_pcm16": to_pcm16,
                                                     "from_pcm16": from_pcm16, "apply_gain": apply_gain}),
        *fill_all(monkeypatch, "easyv2v.audio.resample", {"Resampler": Resampler}),
        *fill_all(monkeypatch, "easyv2v.audio.vad", {"EnergyVad": EnergyVad}),
    ]
