"""An in-memory JSON socket pair, and the Connector that hands one end to an adapter and the other to a fake server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from easyv2v.models.socket import SocketClosed


class MemorySocket:
    """One end of a pair; implements JsonSocket. Frames pass through JSON text, so what is not JSON fails here too."""
    def __init__(self) -> None:
        self.sent: list[Mapping[str, Any]] = []            # every frame this end has sent, in order
        self._peer: MemorySocket = self
        self._inbox: asyncio.Queue[str | SocketClosed] = asyncio.Queue()
        self._closed: SocketClosed | None = None           # why this end can no longer send
        self._writable = asyncio.Event()
        self._writable.set()

    @property
    def closed(self) -> SocketClosed | None:
        return self._closed

    async def send(self, frame: Mapping[str, Any]) -> None:
        await self._writable.wait()
        if self._closed is not None:
            raise self._closed
        text = json.dumps(frame, allow_nan=False)
        self.sent.append(json.loads(text))
        self._peer._inbox.put_nowait(text)

    async def recv(self) -> Mapping[str, Any]:
        """The next frame. Frames sent before the close are still delivered; then every call raises SocketClosed."""
        item = await self._inbox.get()
        if isinstance(item, SocketClosed):
            self._inbox.put_nowait(item)
            raise item
        frame: Mapping[str, Any] = json.loads(item)
        return frame

    async def close(self, code: int = 1000, reason: str = "") -> None:
        """An orderly close: both ends see `code` and `reason`."""
        self._end(code, reason)

    def drop(self, code: int | None = 1006, reason: str = "") -> None:
        """The connection dies without a close frame. Synchronous, so that a test can place it exactly."""
        self._end(code, reason)

    def stall(self) -> None:
        """From here on send() blocks, as on a full network buffer, until unstall() or a close."""
        self._writable.clear()

    def unstall(self) -> None:
        self._writable.set()

    def _end(self, code: int | None, reason: str) -> None:
        for end in (self, self._peer):
            if end._closed is None:
                end._closed = SocketClosed(code, reason)
                end._inbox.put_nowait(end._closed)
                end._writable.set()


def socket_pair() -> tuple[MemorySocket, MemorySocket]:
    """(client end, server end)."""
    client, server = MemorySocket(), MemorySocket()
    client._peer, server._peer = server, client
    return client, server


@dataclass
class MemoryConnector:
    """Implements Connector. Each connection runs `serve` on the server end, in a task of its own.

        connector = MemoryConnector(server.serve)
        link = await GPTLive(api_key="test", connector=connector).connect(setup, tap=tap, conn=1)
        ...
        await connector.aclose()                   # raises what a server task raised
    """
    serve: Callable[[MemorySocket], Awaitable[None]]
    refuse: list[Exception] = field(default_factory=list)          # raised by the next connection attempts, in order
    calls: list[tuple[str, dict[str, str]]] = field(default_factory=list)      # (url, headers) of every attempt
    clients: list[MemorySocket] = field(default_factory=list)
    servers: list[MemorySocket] = field(default_factory=list)
    _tasks: list[asyncio.Task[None]] = field(default_factory=list)

    async def __call__(self, url: str, headers: Mapping[str, str]) -> MemorySocket:
        self.calls.append((url, dict(headers)))
        if self.refuse:
            raise self.refuse.pop(0)
        client, server = socket_pair()
        self.clients.append(client)
        self.servers.append(server)
        self._tasks.append(asyncio.create_task(self._run(server), name=f"fake-server:{len(self.servers)}"))
        return client

    async def _run(self, server: MemorySocket) -> None:
        try:
            await self.serve(server)
        except SocketClosed:
            pass                                               # the client left; a server that cares catches this itself
        except Exception:
            server.drop(1011, "the fake server failed")        # so that the client under test does not wait forever
            raise

    async def aclose(self) -> None:
        """Close every connection, stop the servers, and raise the first error one of them ended with."""
        for server in self.servers:
            server.drop(1001, "the test is over")
        tasks, self._tasks = self._tasks, []
        done = [task for task in tasks if task.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for task in done:
            task.result()
