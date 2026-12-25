from __future__ import annotations

import math
import random
import sys
import types
from typing import Any

import pytest

from easyv2v.audio.formats import AudioFormat
from easyv2v.audio.pcm import from_pcm16, rms, to_pcm16
from easyv2v.audio.resample import PATHS, Resampler, can_convert
from easyv2v.errors import EasyV2VError
from easyv2v.testing import vox
from tests.support.build import MULAW8, PCM24

ALL_PATHS = sorted(PATHS)


def tone(hz: float, rate: int, seconds: float = 0.5, level: int = 16_000) -> bytes:
    return b"".join(round(level * math.sin(2 * math.pi * hz * n / rate)).to_bytes(2, "little", signed=True)
                    for n in range(int(rate * seconds)))


def snr_db(pcm: bytes, hz: float, rate: int) -> tuple[float, float]:
    """(level of the tone against 16000 in dB, tone against everything else in dB), after the filter has settled."""
    values = [int.from_bytes(pcm[at:at + 2], "little", signed=True) for at in range(400, len(pcm), 2)]
    step, count = 2 * math.pi * hz / rate, len(values)
    cos = sum(v * math.cos(step * n) for n, v in enumerate(values)) * 2 / count
    sin = sum(v * math.sin(step * n) for n, v in enumerate(values)) * 2 / count
    noise = sum((v - cos * math.cos(step * n) - sin * math.sin(step * n)) ** 2 for n, v in enumerate(values)) / count
    level = math.hypot(cos, sin)
    return 20 * math.log10(level / 16_000), 10 * math.log10(level ** 2 / 2 / max(noise, 1e-9))


@pytest.fixture(autouse=True)
def _built_in_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "soxr", None)         # as if the extra were not installed


@pytest.mark.parametrize(("src", "dst"), ALL_PATHS)
def test_resample_snr_and_streaming_continuity(src: int, dst: int) -> None:
    a, b = AudioFormat("pcm16", src), AudioFormat("pcm16", dst)
    for hz in (300, 1_000, 3_000):
        whole = Resampler(a, b).feed(tone(hz, src))
        level, snr = snr_db(whole, hz, dst)
        assert abs(level) < 0.1 and snr > 50, (hz, level, snr)
        assert len(whole) // 2 == dst // 2                 # half a second in, half a second out
    source, rng, parts, at = tone(1_000, src), random.Random(7), Resampler(a, b), 0
    joined = b""
    while at < len(source):                                # chunks of any size, half samples included
        size = rng.randrange(1, 1_500)
        joined += parts.feed(source[at:at + size])
        at += size
    assert joined == Resampler(a, b).feed(source)


@pytest.mark.parametrize(("src", "dst"), [path for path in ALL_PATHS if path[0] > path[1]])
def test_downsampling_does_not_alias(src: int, dst: int) -> None:
    a, b = AudioFormat("pcm16", src), AudioFormat("pcm16", dst)
    assert rms(Resampler(a, b).feed(tone(dst / 2 * 1.2, src))[400:], b) < 0.001


def test_drain_returns_the_end_and_starts_afresh() -> None:
    down = Resampler(PCM24, AudioFormat("pcm16", 8_000))
    first = down.feed(tone(500, 24_000, 0.1)) + down._drain()
    assert len(first) // 2 == 800 + 12                     # the filter's own delay: 1.5 ms
    assert down.feed(tone(500, 24_000, 0.1)) + down._drain() == first


def test_encodings_and_identity() -> None:
    speech = vox.encode("hello there", PCM24)
    assert Resampler(PCM24, PCM24).feed(speech) == speech
    law = vox.encode("hello there", MULAW8)
    pcm8 = AudioFormat("pcm16", 8_000)
    assert Resampler(MULAW8, pcm8).feed(law) == to_pcm16(law, MULAW8)
    assert Resampler(pcm8, MULAW8).feed(to_pcm16(law, MULAW8)) == law
    assert Resampler(MULAW8, AudioFormat("alaw", 8_000)).feed(law) == from_pcm16(to_pcm16(law, MULAW8),
                                                                                 AudioFormat("alaw", 8_000))
    up = Resampler(MULAW8, AudioFormat("pcm16", 16_000)).feed(from_pcm16(tone(1_000, 8_000), MULAW8))
    assert len(up) // 2 == 8_000 and snr_db(up, 1_000, 16_000)[1] > 30             # as good as mu-law gets


def test_no_path_is_e103() -> None:
    odd = AudioFormat("pcm16", 44_100)
    assert not can_convert(odd, PCM24)
    with pytest.raises(EasyV2VError, match="E103"):
        Resampler(odd, PCM24)


def test_soxr_is_used_when_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Against a double of soxr and numpy: neither is installed here."""
    streams: list[tuple[Any, ...]] = []

    class Array(bytearray):
        def astype(self, kind: str) -> Array:
            return self

        def tobytes(self) -> bytes:
            return bytes(self)

    class Stream:
        def __init__(self, src: int, dst: int, channels: int, *, dtype: str, quality: str) -> None:
            streams.append((src, dst, channels, dtype))
            self.held = b""

        def resample_chunk(self, chunk: Array, last: bool = False) -> Array:
            ready, self.held = (self.held + chunk, b"") if last else (self.held, bytes(chunk))
            return Array(ready)

    soxr, numpy = types.ModuleType("soxr"), types.ModuleType("numpy")
    soxr.ResampleStream = Stream                           # type: ignore[attr-defined]
    numpy.frombuffer = lambda data, dtype: Array(data)     # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "soxr", soxr)
    monkeypatch.setitem(sys.modules, "numpy", numpy)
    down = Resampler(PCM24, AudioFormat("pcm16", 8_000))
    assert down.feed(b"abcd") == b"" and down.feed(b"efgh") == b"abcd" and down._drain() == b"efgh"
    assert streams == [(24_000, 8_000, 1, "int16")] * 2
