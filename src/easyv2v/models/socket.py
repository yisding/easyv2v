"""The JSON WebSocket engine under every adapter."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from easyv2v.models.protocol import WireTap


class JsonSocket(Protocol):
    async def send(self, frame: Mapping[str, Any]) -> None: ...
    async def recv(self) -> Mapping[str, Any]: ...            # text or binary UTF-8 JSON; raises SocketClosed
    async def close(self, code: int = 1000) -> None: ...


class SocketClosed(Exception):
    code: int | None; reason: str

    def __init__(self, code: int | None = None, reason: str = "") -> None:
        super().__init__(f"socket closed: {code} {reason}".rstrip())
        self.code = code
        self.reason = reason


class Connector(Protocol):
    """The seam fakes plug into. The default opens a real websocket; tests pass an in-memory pair."""
    async def __call__(self, url: str, headers: Mapping[str, str]) -> JsonSocket: ...


async def open_websocket(url: str, headers: Mapping[str, str]) -> JsonSocket:
    # the default Connector: a real websocket whose text and binary frames are UTF-8 JSON.
    # An adapter given connector=None calls this one
    raise NotImplementedError("WP0b")


class WireEngine:
    """Reader task plus the only writer task: a control lane that goes first and a bounded audio lane."""
    def __init__(self, sock: JsonSocket, *, tap: WireTap, audio_lane_ms: int = 200) -> None:
        raise NotImplementedError("WP0b")

    def send_control(self, frame: Mapping[str, Any]) -> None:
        # never blocks; FIFO
        raise NotImplementedError("WP0b")

    def send_audio(self, frame: Mapping[str, Any], ms: int) -> None:
        # never blocks; drops the oldest beyond the lane
        raise NotImplementedError("WP0b")

    def frames(self) -> AsyncIterator[Mapping[str, Any]]:
        # ends when the socket closes
        raise NotImplementedError("WP0b")

    @property
    def closed(self) -> SocketClosed | None:
        raise NotImplementedError("WP0b")

    async def close(self, code: int = 1000) -> None:
        raise NotImplementedError("WP0b")
