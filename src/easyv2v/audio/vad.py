"""Energy-based voice activity detection for caller audio."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat


class EnergyVad:
    def __init__(self, fmt: AudioFormat, *, raised: bool = False) -> None:
        # raised: the higher threshold used with echo="aec"
        raise NotImplementedError("WP1")

    def feed(self, frame: bytes) -> bool | None:
        # True: onset (three voiced frames). False: offset. None: no edge
        raise NotImplementedError("WP1")

    @property
    def last_voiced_frame(self) -> int:
        # index of the last voiced 20 ms frame fed
        raise NotImplementedError("WP1")
