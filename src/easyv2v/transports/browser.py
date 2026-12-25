"""A browser page over a WebSocket."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.transports.protocol import Playhead, TransportEvent, TransportInfo


class BrowserTransport:
    """Implements Transport over the playground page's WebSocket. The server builds one per call."""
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
