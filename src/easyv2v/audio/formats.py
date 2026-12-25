"""Audio formats, sample arithmetic, and clips of recorded speech."""

from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True, slots=True)
class AudioFormat:
    encoding: Literal["pcm16", "mulaw", "alaw"] = "pcm16"     # mono always
    rate: int = 24_000

    @property
    def sample_width(self) -> int:
        """Bytes per sample."""
        return 2 if self.encoding == "pcm16" else 1

    def bytes_for(self, ms: int) -> int:
        """Whole samples covering `ms`, in bytes."""
        return self.rate * ms // 1000 * self.sample_width

    def ms_for(self, n_bytes: int) -> int:
        """Whole milliseconds in `n_bytes`."""
        return n_bytes // self.sample_width * 1000 // self.rate


@dataclass(frozen=True, slots=True)
class Clip:
    """Exact words plus the audio that says them. `text` is mandatory: the model and the ledger must know what was said."""
    text: str
    pcm: bytes = field(repr=False, default=b"")
    format: AudioFormat = AudioFormat()
    id: str = ""                                    # stable name for "was this heard?"; "" = hash of text
    trusted: bool = True                            # False: the words came from an agent, a tool or another model

    def __post_init__(self) -> None:
        if not self.id:
            object.__setattr__(self, "id", "clip_" + hashlib.sha256(self.text.encode()).hexdigest()[:12])

    @classmethod
    def from_wav(cls, path: str | Path, *, text: str, id: str = "") -> Clip:
        from easyv2v.audio.pcm import read_wav

        pcm, fmt = read_wav(path)
        return cls(text, pcm, fmt, id)

    @property
    def seconds(self) -> float:
        return len(self.pcm) // self.format.sample_width / self.format.rate


Speaker = Callable[[str], Awaitable[Clip]]          # optional text-to-speech for exact lines; easyv2v ships none
