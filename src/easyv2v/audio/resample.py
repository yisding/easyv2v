"""Streaming conversion between audio formats."""

from __future__ import annotations

import array
import functools
import importlib
import math
import sys
from collections.abc import Callable, Sequence
from operator import mul
from typing import TYPE_CHECKING, Any, Protocol

from easyv2v.audio.pcm import from_pcm16, to_pcm16
from easyv2v.errors import error

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat

PATHS = frozenset({(24_000, 8_000), (24_000, 16_000), (48_000, 24_000), (8_000, 16_000), (16_000, 24_000)})

_TAPS = 24                                                 # filter length, in samples of the lower of the two rates
_CUTOFF = 0.95                                             # of the lower Nyquist frequency
_BETA = 6.0                                                # Kaiser window: about 60 dB of stop-band rejection


class _Rate(Protocol):
    def feed(self, pcm: bytes) -> bytes: ...
    def drain(self) -> bytes: ...


class Resampler:
    """Streaming, stateful, one per direction. Converts encoding and rate; identity when src == dst."""
    def __init__(self, src: AudioFormat, dst: AudioFormat) -> None:
        # raises EASYV2V_E103 when there is no path
        if not can_convert(src, dst):
            raise error("E103", message=f"there is no conversion from {src.encoding} {src.rate} Hz to "
                                        f"{dst.encoding} {dst.rate} Hz",
                        fix=f"supply audio at {dst.rate} Hz", src=src, dst=dst)
        self._src, self._dst = src, dst
        self._rate: _Rate | None = None if src.rate == dst.rate else _rate_converter(src.rate, dst.rate)
        self._odd = b""                                    # half a PCM16 sample left over from the last chunk

    def feed(self, pcm: bytes) -> bytes:
        if self._src.encoding == "pcm16":
            pcm = self._odd + pcm
            whole = len(pcm) & ~1
            pcm, self._odd = pcm[:whole], pcm[whole:]
        if self._src == self._dst:
            return pcm
        linear = to_pcm16(pcm, self._src)
        return from_pcm16(self._rate.feed(linear) if self._rate else linear, self._dst)

    def _drain(self) -> bytes:
        """The end of a stretch of speech that is still inside the filter. The next feed() starts a new stretch."""
        self._odd = b""
        return from_pcm16(self._rate.drain(), self._dst) if self._rate else b""


def can_convert(src: AudioFormat, dst: AudioFormat) -> bool:
    """Any encoding to any other at one rate, and the rate pairs in PATHS."""
    return src.rate == dst.rate or (src.rate, dst.rate) in PATHS


def _rate_converter(src: int, dst: int) -> _Rate:
    try:
        return _Soxr(importlib.import_module("soxr"), importlib.import_module("numpy"), src, dst)
    except ImportError:
        return _Fir(src, dst)


class _Fir:
    """A polyphase windowed-sinc filter on little-endian PCM16. Output n is taken at input time n * down / up."""
    def __init__(self, src: int, dst: int) -> None:
        common = math.gcd(src, dst)
        self._up, self._down = dst // common, src // common
        self._phases = _phases(self._up, self._down)
        self._length = len(self._phases[0])
        self._reset()

    def _reset(self) -> None:
        self._kept: list[int] = [0] * (self._length - 1)   # the input samples before the next one
        self._at = 0                                       # time of the next output, in 1/up input samples after them

    def feed(self, pcm: bytes) -> bytes:
        samples = array.array("h", pcm)
        if sys.byteorder == "big":
            samples.byteswap()
        line = self._kept + samples.tolist()
        end = len(samples) * self._up
        out = array.array("h")
        for at in range(self._at, end, self._down):
            start, phase = divmod(at, self._up)
            value = round(sum(map(mul, self._phases[phase], line[start:start + self._length])))
            out.append(max(-32_768, min(32_767, value)))
        self._at += len(out) * self._down - end
        self._kept = line[len(samples):]
        if sys.byteorder == "big":
            out.byteswap()
        return out.tobytes()

    def drain(self) -> bytes:
        tail = self.feed(bytes(2 * (self._length // 2)))
        self._reset()
        return tail


@functools.cache
def _phases(up: int, down: int) -> Sequence[Sequence[float]]:
    """One filter per output phase, reversed so that it lines up with the oldest input sample first."""
    length = _TAPS * max(up, down)                         # at the common rate, src * up
    length += -length % up
    width = max(up, down) / _CUTOFF                        # distance between two zeros of the sinc
    middle = (length - 1) / 2
    window = [_bessel(_BETA * math.sqrt(1 - ((n - middle) / middle) ** 2)) for n in range(length)]
    taps = [_sinc((n - middle) / width) * window[n] for n in range(length)]
    phases = []
    for phase in range(up):
        one = taps[phase::up][::-1]
        phases.append(tuple(tap / sum(one) for tap in one))                # every phase passes a constant unchanged
    return tuple(phases)


def _sinc(x: float) -> float:
    return math.sin(math.pi * x) / (math.pi * x) if x else 1.0


def _bessel(x: float) -> float:
    """The modified Bessel function I0, which shapes a Kaiser window."""
    total = term = 1.0
    for k in range(1, 30):
        term *= (x / (2 * k)) ** 2
        total += term
    return total


class _Soxr:
    """The same through soxr (the `audio` extra). It gives back samples in blocks of its own size."""
    def __init__(self, soxr: Any, numpy: Any, src: int, dst: int) -> None:
        self._numpy = numpy
        self._new: Callable[[], Any] = lambda: soxr.ResampleStream(src, dst, 1, dtype="int16", quality="MQ")
        self._stream = self._new()

    def feed(self, pcm: bytes, last: bool = False) -> bytes:
        chunk = self._numpy.frombuffer(pcm, dtype="<i2").astype("int16")
        return bytes(self._stream.resample_chunk(chunk, last=last).astype("<i2").tobytes())

    def drain(self) -> bytes:
        tail = self.feed(b"", last=True)
        self._stream = self._new()
        return tail
