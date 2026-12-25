"""Synthetic speech whose words can be decoded from the samples that were played."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from easyv2v.audio.pcm import _samples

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
    return " ".join(word for word, _ in Decoder().feed(pcm, fmt))


class Decoder:
    """decode() for speech that comes in pieces, wherever the frames of the speech lie in them."""
    def __init__(self) -> None:
        self._rest: list[int] = []                 # samples that hold no whole code yet
        self._skip = 0                             # samples still to come of a frame that has been decoded
        self._last = -1

    def feed(self, pcm: bytes, fmt: AudioFormat) -> list[tuple[str, int]]:
        """The words that begin here, each with the number of samples from its beginning to the end of `pcm`."""
        held = [*self._rest, *_samples(pcm, fmt)]
        words: list[tuple[str, int]] = []
        at = self._skip
        while at + _CODED <= len(held):
            code = _read(held, at)
            word = None if code is None else VOCABULARY.word_of(code & ~_TOGGLE)
            if code is None or word is None:
                at += 1 if any(held[at:at + _CODED]) else _CODED
                continue
            if code != self._last:
                words.append((word, len(held) - at))
            self._last = code
            at += fmt.rate * _FRAME_MS // 1000
        self._rest, self._skip = held[at:], max(0, at - len(held))
        return words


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
