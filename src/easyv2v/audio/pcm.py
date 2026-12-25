"""PCM16 and G.711 helpers. All pure."""

from __future__ import annotations

import array
import math
import sys
import wave
from operator import mul
from pathlib import Path

from easyv2v.audio.formats import AudioFormat
from easyv2v.errors import error

# ---- G.711 companding tables. The mu-law and A-law curves are ported from EasyCat (see NOTICE); each magnitude table is
# joined from its 128 quantisation steps, which gives the same bytes as the per-sample formulas and costs nothing at import.
_BIAS = 0x84                                               # mu-law: added to the magnitude before the segment is found
_SILENCE = {"pcm16": b"\x00\x00", "mulaw": b"\xff", "alaw": b"\xd5"}


def _mulaw_value(byte: int) -> int:
    code = ~byte & 0x7F
    size = ((((code & 0x0F) << 3) + _BIAS) << (code >> 4)) - _BIAS
    return size if byte & 0x80 else -size


def _alaw_value(byte: int) -> int:
    code = (byte ^ 0x55) & 0x7F
    exponent, mantissa = code >> 4, (code & 0x0F) << 4
    size = mantissa + 8 if exponent == 0 else (mantissa + 0x108) << (exponent - 1)
    return size if byte & 0x80 else -size


def _mulaw_encoder() -> bytes:
    """The mu-law byte of every sample, indexed by the sample as an unsigned 16-bit number."""
    steps = b"".join(bytes([code]) * (8 << (code >> 4)) for code in range(128))
    sizes = steps[_BIAS - 128:].ljust(32_769, b"\x7f")                        # index: magnitude 0..32768, clipped at the top
    return bytes(~code & 0xFF for code in sizes[:32_768]) + bytes(~code & 0x7F for code in sizes[:0:-1])


def _alaw_encoder() -> bytes:
    sizes = b"".join(bytes([code]) * (16 << max(0, (code >> 4) - 1)) for code in range(128))   # magnitude 0..32767
    return bytes(code ^ 0xD5 for code in sizes) + bytes(code ^ 0x55 for code in reversed(sizes))


_DECODE = {"mulaw": tuple(map(_mulaw_value, range(256))), "alaw": tuple(map(_alaw_value, range(256)))}
_ENCODE = {"mulaw": _mulaw_encoder(), "alaw": _alaw_encoder()}


def _native(samples: array.array[int]) -> array.array[int]:
    """Little-endian samples in the byte order of this machine, and back."""
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def _samples(pcm: bytes, fmt: AudioFormat) -> array.array[int]:
    if fmt.encoding != "pcm16":
        return array.array("h", map(_DECODE[fmt.encoding].__getitem__, pcm))
    return _native(array.array("h", pcm[:len(pcm) & ~1]))


def _clip(value: float) -> int:
    return max(-32_768, min(32_767, round(value)))


# ---- the helpers ----------------------------------------------------------------------------------------

def rms(pcm: bytes, fmt: AudioFormat) -> float:
    # linear 0..1; G.711 is decoded first
    samples = _samples(pcm, fmt)
    return math.sqrt(sum(map(mul, samples, samples)) / len(samples)) / 32_768 if samples else 0.0


def silence(fmt: AudioFormat, ms: int) -> bytes:
    return _SILENCE[fmt.encoding] * (fmt.bytes_for(ms) // fmt.sample_width)


def to_pcm16(pcm: bytes, fmt: AudioFormat) -> bytes:
    # same rate; decodes mu-law / A-law
    return _native(_samples(pcm, fmt)).tobytes()


def from_pcm16(pcm: bytes, fmt: AudioFormat) -> bytes:
    whole = pcm[:len(pcm) & ~1]
    if fmt.encoding == "pcm16":
        return whole
    return bytes(map(_ENCODE[fmt.encoding].__getitem__, _native(array.array("H", whole))))


def apply_gain(pcm: bytes, fmt: AudioFormat, from_db: float, to_db: float) -> bytes:
    # a linear ramp across the frame
    """The last sample is at `to_db`, so frames written one after another join without a step."""
    if from_db == to_db == 0.0:
        return pcm
    samples = _samples(pcm, fmt)
    first, last = 10 ** (from_db / 20), 10 ** (to_db / 20)
    step = (last - first) / max(1, len(samples))
    scaled = array.array("h", (_clip(value * (first + step * index)) for index, value in enumerate(samples, 1)))
    return from_pcm16(_native(scaled).tobytes(), fmt)


def read_wav(path: str | Path) -> tuple[bytes, AudioFormat]:
    """A PCM WAV file as mono PCM16 at its own rate. Several channels are averaged."""
    try:
        with wave.open(str(path), "rb") as file:
            channels, width, rate = file.getnchannels(), file.getsampwidth(), file.getframerate()
            data = file.readframes(file.getnframes())
    except (wave.Error, EOFError) as why:
        raise error("E103", message=f"{path} is not a PCM WAV file ({why})", path=str(path),
                    fix=f"convert it: ffmpeg -i {path} -ac 1 -ar 24000 -c:a pcm_s16le out.wav") from why
    fmt = AudioFormat("pcm16", rate)
    if width == 1:                                         # unsigned
        samples = array.array("h", ((byte - 128) << 8 for byte in data))
    else:                                                  # the two most significant bytes of each little-endian sample
        top = bytearray(len(data) // width * 2)
        top[0::2], top[1::2] = data[width - 2::width], data[width - 1::width]
        samples = _samples(bytes(top), fmt)
    if channels > 1:
        lanes = [samples[lane::channels] for lane in range(channels)]
        samples = array.array("h", (sum(frame) // channels for frame in zip(*lanes, strict=False)))
    return _native(samples).tobytes(), fmt
