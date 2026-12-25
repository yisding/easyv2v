"""Streaming conversion between audio formats."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat

PATHS = frozenset({(24_000, 8_000), (24_000, 16_000), (48_000, 24_000), (8_000, 16_000), (16_000, 24_000)})


class Resampler:
    """Streaming, stateful, one per direction. Converts encoding and rate; identity when src == dst."""
    def __init__(self, src: AudioFormat, dst: AudioFormat) -> None:
        # raises EASYV2V_E103 when there is no path
        raise NotImplementedError("WP1")

    def feed(self, pcm: bytes) -> bytes:
        raise NotImplementedError("WP1")


def can_convert(src: AudioFormat, dst: AudioFormat) -> bool:
    """Any encoding to any other at one rate, and the rate pairs in PATHS."""
    return src.rate == dst.rate or (src.rate, dst.rate) in PATHS
