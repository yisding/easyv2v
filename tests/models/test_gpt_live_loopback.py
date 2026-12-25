"""The GPT-Live adapter over a real websocket on this machine, on the real clock."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from websockets.asyncio.server import ServerConnection, serve as serve_websocket
from websockets.exceptions import ConnectionClosed

from easyv2v.models import protocol as p
from easyv2v.models.gpt_live import GPTLive
from easyv2v.models.socket import SocketClosed
from tests.fakes.gpt_live_server import GPTLiveServer, Line
from tests.support import make_setup


class _WebSocketEnd:
    def __init__(self, connection: ServerConnection) -> None:
        self._connection = connection

    async def send(self, frame: Mapping[str, Any]) -> None:
        try:
            await self._connection.send(json.dumps(frame))
        except ConnectionClosed as closed:
            raise SocketClosed(1006) from closed

    async def recv(self) -> Mapping[str, Any]:
        try:
            raw = await self._connection.recv()
        except ConnectionClosed as closed:
            raise SocketClosed(1000) from closed
        assert isinstance(raw, str)                                        # text frames only
        frame: Mapping[str, Any] = json.loads(raw)
        return frame

    async def close(self, code: int = 1000) -> None:
        await self._connection.close(code)

    def drop(self, code: int | None = 1006, reason: str = "") -> None:
        self._connection.transport.abort()


async def test_loopback_smoke() -> None:
    server = GPTLiveServer()

    async def handle(connection: ServerConnection) -> None:
        assert connection.request is not None and connection.request.path == "/v1/live/sessions"
        assert connection.request.headers["Authorization"] == "Bearer test"
        await server.serve(_WebSocketEnd(connection))
    async with serve_websocket(handle, "127.0.0.1", 0) as listening:
        port = listening.sockets[0].getsockname()[1]
        model = GPTLive(api_key="test", base_url=f"ws://127.0.0.1:{port}/v1")
        line = Line(await model.connect(make_setup(), tap=lambda direction, frame: None, conn=1))
        line.link.submit(p.AppendFact("op_1", "x"))
        await line.next(p.OpAcked, timeout_s=10)
        await line.link.close()
        last = await line.next(p.Disconnected, timeout_s=10)
        assert last.usage_confirmed and line.of(p.AudioOut)
        await line.aclose()


