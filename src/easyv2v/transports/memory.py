"""An in-process transport with a virtual playout clock."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.transports.protocol import Echo, Playhead, Precision, TransportEvent, TransportInfo


class MemoryTransport:
    """Implements Transport in process: a virtual playout clock, scriptable faults and a ground-truth record."""
    def __init__(self, *, precision: Precision = "device", phone: bool = False, echo: Echo = "headset") -> None:
        raise NotImplementedError("WP1")

    @property
    def info(self) -> TransportInfo:
        raise NotImplementedError("WP1")

    async def open(self, input_format: AudioFormat, output_format: AudioFormat) -> None:
        raise NotImplementedError("WP1")

    def events(self) -> AsyncIterator[TransportEvent]:
        raise NotImplementedError("WP1")

    def write(self, pcm: bytes, *, mark: str | None = None) -> int:
        raise NotImplementedError("WP1")

    def playhead(self) -> Playhead:
        raise NotImplementedError("WP1")

    def clear(self) -> Playhead:
        raise NotImplementedError("WP1")

    async def perform(self, action: str, **args: Any) -> None:
        raise NotImplementedError("WP1")

    async def close(self) -> None:
        raise NotImplementedError("WP1")

    def ground_truth(self) -> str | None:
        # the words decoded from the samples that were played
        raise NotImplementedError("WP1")
