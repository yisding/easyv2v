"""Microphone and speaker of this computer."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.transports.protocol import Echo, Playhead, TransportEvent, TransportInfo


class LocalTransport:
    """Implements Transport over the default audio devices."""
    def __init__(self, *, echo: Echo | None = None) -> None:
        # None: "aec" with the `aec` extra installed, else "open"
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
