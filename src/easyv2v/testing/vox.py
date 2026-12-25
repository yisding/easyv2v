"""Synthetic speech whose words can be decoded from the samples that were played."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat

_FRAME_MS = 20
_RUN = 8                                       # samples per id bit: 16 bits in the first 128 samples of a frame
_CODED = 16 * _RUN
_TOGGLE = 0x8000                               # alternates from word to word, so "very very" is two words
_LAST_ID = 0x7FFE                              # 0 and 0x7FFF are never used: no frame may have only one sign
_LEVEL = 8000                                  # peak of the synthetic voice; 18 dB less is still far above silence
_AUDIBLE = 64                                  # smallest magnitude read as a coded sample


class Vocabulary:
    """Word <-> id table shared by one test run."""
    def __init__(self) -> None:
        self._ids: dict[str, int] = {}
        self._words: list[str] = [""]

    def id_of(self, word: str) -> int:
        """The id of a word, adding it when it is new."""
        known = self._ids.get(word)
        if known is not None:
            return known
        if len(self._words) > _LAST_ID:
            raise ValueError("vox: the vocabulary is full")
        self._ids[word] = len(self._words)
        self._words.append(word)
        return self._ids[word]

    def word_of(self, word_id: int) -> str | None:
        return self._words[word_id] if 0 < word_id < len(self._words) else None


VOCABULARY = Vocabulary()


def encode(text: str, fmt: AudioFormat, *, ms_per_word: int = 300) -> bytes:
    """Speech in which every 20 ms frame carries the id of its word in the signs of its first 128 samples."""
    plus, minus = _levels(fmt)
    samples = fmt.rate * _FRAME_MS // 1000
    if samples < _CODED:
        raise ValueError(f"vox: {fmt.rate} Hz is too low; a 20 ms frame must hold {_CODED} samples")
    frames = max(1, -(-ms_per_word // _FRAME_MS))
    out = bytearray()
    for index, word in enumerate(text.split()):
        code = VOCABULARY.id_of(word) | (_TOGGLE if index % 2 else 0)
        bits = [bool(code >> (15 - n) & 1) for n in range(16)]
        frame = b"".join((plus if bit else minus) * _RUN for bit in bits)
        # The rest of the frame alternates, starting against the last bit: a misaligned window can never look coded.
        first, second = (minus, plus) if bits[-1] else (plus, minus)
        rest = samples - _CODED
        frame += (first + second) * (rest // 2) + first * (rest % 2)
        out += frame * frames
    return bytes(out)


def decode(pcm: bytes, fmt: AudioFormat) -> str:
    """The words of vox speech, in order; silence and other audio are skipped. A word cut short still counts."""
    samples = _samples(pcm, fmt)
    step = fmt.rate * _FRAME_MS // 1000
    words: list[str] = []
    last, at = -1, 0
    while at + _CODED <= len(samples):
        code = _read(samples, at)
        word = None if code is None else VOCABULARY.word_of(code & ~_TOGGLE)
        if code is None or word is None:
            at += 1
            continue
        if code != last:
            words.append(word)
        last = code
        at += step
    return " ".join(words)


def _read(samples: Sequence[int], at: int) -> int | None:
    code = 0
    for start in range(at, at + _CODED, _RUN):
        run = samples[start:start + _RUN]
        if min(run) >= _AUDIBLE:
            code = code << 1 | 1
        elif max(run) <= -_AUDIBLE:
            code <<= 1
        else:
            return None
    return code


def _levels(fmt: AudioFormat) -> tuple[bytes, bytes]:
    """One sample of +_LEVEL and one of -_LEVEL in this encoding."""
    if fmt.encoding == "mulaw":
        return b"\xa0", b"\x20"
    if fmt.encoding == "alaw":
        return b"\x8a", b"\x0a"
    return _LEVEL.to_bytes(2, "little", signed=True), (-_LEVEL).to_bytes(2, "little", signed=True)


def _samples(pcm: bytes, fmt: AudioFormat) -> Sequence[int]:
    if fmt.encoding == "pcm16":
        whole = pcm[:len(pcm) // 2 * 2]
        return struct.unpack(f"<{len(whole) // 2}h", whole)
    expand = _mulaw_sample if fmt.encoding == "mulaw" else _alaw_sample
    table = [expand(byte) for byte in range(256)]
    return [table[byte] for byte in pcm]


def _mulaw_sample(byte: int) -> int:
    code = ~byte & 0x7F
    size = ((((code & 0x0F) << 3) + 0x84) << (code >> 4)) - 0x84
    return size if byte & 0x80 else -size


def _alaw_sample(byte: int) -> int:
    code = (byte ^ 0x55) & 0x7F
    exponent, mantissa = code >> 4, (code & 0x0F) << 4
    size = mantissa + 8 if exponent == 0 else (mantissa + 0x108) << (exponent - 1)
    return size if byte & 0x80 else -size
