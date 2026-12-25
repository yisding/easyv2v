from __future__ import annotations

import array
import math
import wave
from pathlib import Path
from typing import Literal

import pytest

from easyv2v.audio.formats import AudioFormat, Clip
from easyv2v.audio.pcm import apply_gain, from_pcm16, read_wav, rms, silence, to_pcm16
from easyv2v.errors import EasyV2VError
from easyv2v.testing import vox
from tests.support.build import MULAW8, PCM24

ALAW8, PCM8 = AudioFormat("alaw", 8_000), AudioFormat("pcm16", 8_000)
Law = Literal["mulaw", "alaw"]


def pcm(*samples: int) -> bytes:
    return b"".join(sample.to_bytes(2, "little", signed=True) for sample in samples)


def samples(data: bytes) -> list[int]:
    return [int.from_bytes(data[at:at + 2], "little", signed=True) for at in range(0, len(data), 2)]


def sine(level: int, count: int = 800) -> bytes:
    return pcm(*(round(level * math.sin(2 * math.pi * n / 40)) for n in range(count)))


@pytest.mark.parametrize("law", ["mulaw", "alaw"])
def test_g711_roundtrip(law: Law) -> None:
    fmt = AudioFormat(law, 8_000)
    codes = bytes(range(256))
    again = from_pcm16(to_pcm16(codes, fmt), fmt)
    # Every code survives, except the second mu-law zero (0x7F, "minus zero"), which becomes the first.
    assert [(a, b) for a, b in zip(codes, again, strict=True) if a != b] == ([(0x7F, 0xFF)] if law == "mulaw" else [])
    wide = list(range(-32_768, 32_768, 7))
    back = samples(to_pcm16(from_pcm16(pcm(*wide), fmt), fmt))
    assert all(abs(a - b) <= max(16, abs(a) / 16) for a, b in zip(wide, back, strict=True) if abs(a) < 32_000)
    assert all((a >= 0) == (b >= 0) for a, b in zip(wide, back, strict=True) if abs(a) > 16)


def test_g711_reference_values() -> None:
    """Published points of G.711, scaled to 16 bits."""
    assert to_pcm16(b"\x00\x80\xff\x0f", MULAW8) == pcm(-32_124, 32_124, 0, -16_764)
    assert to_pcm16(b"\xd5\x55\xaa\x2a", ALAW8) == pcm(8, -8, 32_256, -32_256)
    assert from_pcm16(pcm(0, 1_000, -1_000, 32_767, -32_768), MULAW8) == b"\xff\xce\x4e\x80\x00"
    assert from_pcm16(pcm(0, 1_000, -1_000, 32_767, -32_768), ALAW8) == b"\xd5\xfa\x7a\xaa\x2a"


def test_rms_of_mulaw() -> None:
    tone = sine(16_000)
    linear = rms(tone, PCM8)
    assert linear == pytest.approx(16_000 / math.sqrt(2) / 32_768, rel=0.01)
    for fmt in (MULAW8, ALAW8):
        assert rms(from_pcm16(tone, fmt), fmt) == pytest.approx(linear, rel=0.03)
        assert rms(silence(fmt, 20), fmt) < 0.0005         # below every silence floor of the model table
    assert rms(b"", MULAW8) == rms(b"", PCM8) == 0.0


def test_silence_and_identity() -> None:
    assert silence(PCM24, 20) == bytes(960)
    assert silence(MULAW8, 20) == b"\xff" * 160 and silence(ALAW8, 20) == b"\xd5" * 160
    assert to_pcm16(sine(100), PCM8) == from_pcm16(sine(100), PCM8) == sine(100)


def test_gain_is_a_linear_ramp() -> None:
    flat = pcm(*[10_000] * 480)
    down = samples(apply_gain(flat, PCM24, 0.0, -20.0))
    steps = [a - b for a, b in zip(down, down[1:], strict=False)]
    assert down[-1] == 1_000 and min(steps) >= 18 and max(steps) <= 19             # 9000 / 480 = 18.75 per sample
    assert set(samples(apply_gain(flat, PCM24, -20.0, -20.0))) == {1_000}
    assert apply_gain(flat, PCM24, 0.0, 0.0) == flat
    assert max(samples(apply_gain(flat, PCM24, 20.0, 20.0))) == 32_767             # clipped, never wrapped
    quiet = apply_gain(from_pcm16(flat, MULAW8), MULAW8, -20.0, -20.0)
    assert len(quiet) == 480 and samples(to_pcm16(quiet, MULAW8))[0] == pytest.approx(1_000, rel=0.05)


@pytest.mark.parametrize("fmt", [PCM24, MULAW8, ALAW8])
def test_gain_keeps_vox_words(fmt: AudioFormat) -> None:
    speech = vox.encode("we open at nine", fmt)
    assert vox.decode(apply_gain(speech, fmt, 0.0, -18.0), fmt) == "we open at nine"


def write_wav(path: Path, data: bytes, *, channels: int = 1, width: int = 2, rate: int = 24_000) -> Path:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(width)
        file.setframerate(rate)
        file.writeframes(data)
    return path


def test_read_wav(tmp_path: Path) -> None:
    speech = vox.encode("this call is recorded", PCM24)
    assert read_wav(write_wav(tmp_path / "mono.wav", speech)) == (speech, PCM24)
    stereo = write_wav(tmp_path / "stereo.wav", pcm(100, 300, -50, -150), channels=2, rate=8_000)
    assert read_wav(stereo) == (pcm(200, -100), PCM8)
    assert read_wav(write_wav(tmp_path / "eight.wav", bytes([128, 255, 0]), width=1))[0] == pcm(0, 127 << 8, -32_768)
    deep = array.array("b", [0, 0, 1, 0, 0, -1]).tobytes()
    assert read_wav(write_wav(tmp_path / "deep.wav", deep, width=3))[0] == pcm(256, -256)
    clip = Clip.from_wav(tmp_path / "mono.wav", text="this call is recorded")
    assert (clip.pcm, clip.format) == (speech, PCM24)


def test_read_wav_refuses_other_files(tmp_path: Path) -> None:
    (tmp_path / "song.wav").write_bytes(b"ID3 not a wav file at all")
    with pytest.raises(EasyV2VError, match="E103") as failed:
        read_wav(tmp_path / "song.wav")
    assert "ffmpeg" in failed.value.fix
