from __future__ import annotations

import random

from easyv2v.audio.formats import AudioFormat
from easyv2v.audio.pcm import from_pcm16, rms, silence
from easyv2v.audio.vad import EnergyVad
from easyv2v.testing import vox
from tests.support.build import MULAW8, PCM16


def noise(level: float, fmt: AudioFormat = PCM16, seed: int = 1) -> bytes:
    """20 ms of noise at about this RMS."""
    rng, peak = random.Random(seed), level * 32_768 * 3 ** 0.5
    pcm = b"".join(round(rng.uniform(-peak, peak)).to_bytes(2, "little", signed=True) for _ in range(fmt.rate // 50))
    return from_pcm16(pcm, fmt)


def test_vad_hysteresis() -> None:
    vad = EnergyVad(PCM16)
    assert vad.last_voiced_frame == -1
    still, loud, soft = silence(PCM16, 20), noise(0.1), noise(0.008)
    assert [vad.feed(still) for _ in range(50)] == [None] * 50
    assert [vad.feed(loud), vad.feed(loud), vad.feed(still), vad.feed(loud), vad.feed(loud)] == [None] * 5   # a click
    assert vad.feed(loud) is True and vad.last_voiced_frame == 55                  # three in a row: 60 ms
    assert vad.feed(soft) is None and vad.last_voiced_frame == 56                  # too soft to start, enough to go on
    assert [vad.feed(still) for _ in range(9)] == [None] * 9                       # a pause between words
    assert vad.feed(loud) is None and vad.last_voiced_frame == 66
    assert [vad.feed(still) for _ in range(10)] == [None] * 9 + [False]
    assert vad.last_voiced_frame == 66
    assert [vad.feed(soft) for _ in range(20)] == [None] * 20


def test_raised_threshold_ignores_residual_echo() -> None:
    echo, voice = noise(0.02), noise(0.1)
    plain, raised = EnergyVad(PCM16), EnergyVad(PCM16, raised=True)
    assert True in [plain.feed(echo) for _ in range(5)]
    assert not any(raised.feed(echo) for _ in range(100))
    assert True in [raised.feed(voice) for _ in range(5)]


def test_floor_adapts_to_noise_but_not_to_speech() -> None:
    vad, hum = EnergyVad(PCM16), noise(0.015)
    edges = [vad.feed(hum) for _ in range(250)]
    assert edges[-100:] == [None] * 100 and edges.count(True) == edges.count(False) <= 1
    assert True in [vad.feed(noise(0.1)) for _ in range(5)]                        # voice is still heard above it
    vad, speech = EnergyVad(PCM16), vox.encode("one two", PCM16)[:PCM16.bytes_for(20)]
    assert [vad.feed(speech) for _ in range(1_500)].count(False) == 0              # half a minute without a pause


def test_vad_on_mulaw() -> None:
    vad = EnergyVad(MULAW8)
    assert rms(noise(0.1, MULAW8), MULAW8) > 0.05
    assert [vad.feed(silence(MULAW8, 20)) for _ in range(20)] == [None] * 20
    assert [vad.feed(noise(0.1, MULAW8)) for _ in range(3)] == [None, None, True]
