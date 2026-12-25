"""PCM16 and G.711 helpers. All pure."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat


def rms(pcm: bytes, fmt: AudioFormat) -> float:
    # linear 0..1; G.711 is decoded first
    raise NotImplementedError("WP1")


def silence(fmt: AudioFormat, ms: int) -> bytes:
    raise NotImplementedError("WP1")


def to_pcm16(pcm: bytes, fmt: AudioFormat) -> bytes:
    # same rate; decodes mu-law / A-law
    raise NotImplementedError("WP1")


def from_pcm16(pcm: bytes, fmt: AudioFormat) -> bytes:
    raise NotImplementedError("WP1")


def apply_gain(pcm: bytes, fmt: AudioFormat, from_db: float, to_db: float) -> bytes:
    # a linear ramp across the frame
    raise NotImplementedError("WP1")


def read_wav(path: str | Path) -> tuple[bytes, AudioFormat]:
    raise NotImplementedError("WP1")
