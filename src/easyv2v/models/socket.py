"""The JSON WebSocket engine under every adapter."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import deque
from collections.abc import AsyncIterator, Mapping
from typing import TYPE_CHECKING, Any, Literal, Protocol

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidHeader, InvalidStatus, WebSocketException

from easyv2v.errors import error

if TYPE_CHECKING:
    from easyv2v.models.protocol import WireTap

_log = logging.getLogger("easyv2v")
_websockets_log = logging.getLogger("easyv2v.websockets.client")
_websockets_log.setLevel(logging.INFO)            # at DEBUG, websockets writes every handshake header, and the key with them
_OPEN_TIMEOUT_S = 15.0                            # a backstop: an adapter's own start timeout (12 s, E301) comes first
_CLOSE_TIMEOUT_S = 2.0                            # how long the peer may take to confirm our close
_FLUSH_S = 1.0                                    # how long close() waits for control frames that are still queued
_BASE64 = re.compile(r"[A-Za-z0-9+/_-]+={0,2}")
_LONG = 64                                        # base64 this long is audio, whatever the fields around it say


class JsonSocket(Protocol):
    async def send(self, frame: Mapping[str, Any]) -> None: ...
    async def recv(self) -> Mapping[str, Any]: ...            # text or binary UTF-8 JSON; raises SocketClosed
    async def close(self, code: int = 1000) -> None: ...


class SocketClosed(Exception):
    """Why there is no connection. `code` tells the classes of failure apart: 1000-4999 is a WebSocket close code (1006:
    the connection dropped without a close frame); 100-599 is the HTTP status of a refused upgrade, such as 401 or 429;
    None: it never opened (DNS, TLS, refused, timed out), or a frame could not be written."""
    code: int | None; reason: str

    def __init__(self, code: int | None = None, reason: str = "") -> None:
        super().__init__(f"socket closed: {code} {reason}".rstrip())
        self.code = code
        self.reason = reason


class Connector(Protocol):
    """The seam fakes plug into. The default opens a real websocket; tests pass an in-memory pair."""
    async def __call__(self, url: str, headers: Mapping[str, str]) -> JsonSocket: ...


class _WebSocket:
    """A JsonSocket over a real websocket. Sends text frames; receives text or binary ones."""
    def __init__(self, connection: ClientConnection) -> None:
        self._connection = connection

    async def send(self, frame: Mapping[str, Any]) -> None:
        text = json.dumps(frame, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        try:
            await self._connection.send(text)
        except ConnectionClosed as closed:
            raise _closed(closed) from closed

    async def recv(self) -> Mapping[str, Any]:
        while True:
            try:
                raw = await self._connection.recv()
            except ConnectionClosed as closed:
                raise _closed(closed) from closed
            try:
                frame = json.loads(raw)                    # bytes are decoded as UTF-8
            except ValueError:
                frame = None
            if isinstance(frame, dict):
                return frame
            _log.warning("ignored a frame of %d %s that is not a JSON object", len(raw),
                         "characters" if isinstance(raw, str) else "bytes")

    async def close(self, code: int = 1000) -> None:
        await self._connection.close(code)


def _closed(error: ConnectionClosed) -> SocketClosed:
    if error.rcvd is not None:
        return SocketClosed(error.rcvd.code, error.rcvd.reason)
    return SocketClosed(1006, error.sent.reason if error.sent else "the connection was lost")   # ours: "keepalive ..."


class _Direct(connect):
    """Follows no redirect: websockets would send the key along to the other host. No provider uses one."""
    def process_redirect(self, exc: Exception) -> Exception | str:
        return exc


async def open_websocket(url: str, headers: Mapping[str, str]) -> JsonSocket:
    """The default Connector: a real websocket whose text and binary frames are UTF-8 JSON, without a size limit or
    compression. An adapter given connector=None calls this one. Every failure to open raises SocketClosed, a redirect
    included; its text never holds the value of a header."""
    for name, value in headers.items():                    # websockets before 17 sends any value, a line break included
        if not (value.isascii() and value.isprintable()):
            raise SocketClosed(None, f"InvalidHeader: the header {name}")
    try:
        return _WebSocket(await _Direct(url, additional_headers=dict(headers), max_size=None, compression=None,
                                        open_timeout=_OPEN_TIMEOUT_S, close_timeout=_CLOSE_TIMEOUT_S, logger=_websockets_log))
    except InvalidStatus as refused:
        body = bytes(refused.response.body or b"").decode("utf-8", "replace").strip()
        raise SocketClosed(refused.response.status_code, body[:300] or refused.response.reason_phrase) from refused
    except InvalidHeader as invalid:                       # its text holds the value, which can be the key
        raise SocketClosed(None, f"{type(invalid).__name__}: the header {invalid.name}") from None
    except (OSError, WebSocketException) as failed:        # TimeoutError is an OSError
        raise SocketClosed(None, f"{type(failed).__name__}: {failed}".rstrip(": ")) from failed


def checked_key(key: str, name: str) -> str:
    """The provider key, or E201 when no header can carry it. The message does not show it."""
    if key.isascii() and key.isprintable() and " " not in key:
        return key
    raise error("E201", missing=name, message=f"the value of {name} (or api_key=) is no key: it holds a space, a line break or a "
                "character that is not ASCII, such as a typographic quote", fix=f"copy the key again, and nothing else, into {name}")


def _elided(value: Any) -> Any:
    """A copy for the wire tap in which base64 audio is "<N bytes>"."""
    if isinstance(value, list | tuple):
        return [_elided(item) for item in value]
    if not isinstance(value, Mapping):
        return value
    about = " ".join(item for name, item in value.items() if isinstance(item, str) and name in _KINDS)
    named_audio = "audio" in about and "transcript" not in about
    return {name: f"<{len(item.rstrip('=')) * 3 // 4} bytes>"
            if name in _PAYLOADS and isinstance(item, str) and (named_audio or len(item) >= _LONG) and _BASE64.fullmatch(item)
            else _elided(item) for name, item in value.items()}


_PAYLOADS = frozenset({"audio", "data", "delta"})                              # the fields that carry audio on the wires
_KINDS = frozenset({"type", "event_type", "mimeType", "mime_type"})            # the fields that say what the others hold


class WireEngine:
    """Reader task plus the only writer task: a control lane that goes first and a bounded audio lane.

    Must be made while the event loop runs. Every frame passes the tap in wire order: a sent one just before it is
    written, a received one before frames() yields it. Dropped audio never reaches the tap."""
    def __init__(self, sock: JsonSocket, *, tap: WireTap, audio_lane_ms: int = 200) -> None:
        self._sock = sock
        self._tap: WireTap | None = tap
        self._lane_ms = audio_lane_ms
        self._control: deque[Mapping[str, Any]] = deque()
        self._audio: deque[tuple[Mapping[str, Any], int]] = deque()
        self._audio_ms = 0
        self._wake = asyncio.Event()                       # something to write
        self._idle = asyncio.Event()                       # the control lane is empty and written
        self._idle.set()
        self._inbox: asyncio.Queue[Mapping[str, Any] | None] = asyncio.Queue()       # None: the end
        self._closed: SocketClosed | None = None
        self._tasks = (asyncio.create_task(self._read(), name="wire:reader"),
                       asyncio.create_task(self._write(), name="wire:writer"))

    def send_control(self, frame: Mapping[str, Any]) -> None:
        """Queue a frame that must arrive. Never blocks; first in, first out; ahead of all waiting audio. After the
        connection has ended it does nothing."""
        if self._closed is None:
            self._control.append(frame)
            self._idle.clear()
            self._wake.set()

    def send_audio(self, frame: Mapping[str, Any], ms: int) -> None:
        """Queue `ms` of audio. Never blocks; drops the oldest beyond the lane, but never this frame."""
        if self._closed is not None:
            return
        self._audio.append((frame, ms))
        self._audio_ms += ms
        while self._audio_ms > self._lane_ms and len(self._audio) > 1:
            self._audio_ms -= self._audio.popleft()[1]
        self._wake.set()

    def frames(self) -> AsyncIterator[Mapping[str, Any]]:
        """Received frames in order. Ends when the socket closes, after everything that arrived before the close; then
        `closed` says why."""
        return self._stream()

    async def _stream(self) -> AsyncIterator[Mapping[str, Any]]:
        while (frame := await self._inbox.get()) is not None:
            yield frame
        self._inbox.put_nowait(None)                       # a later call ends too

    @property
    def closed(self) -> SocketClosed | None:
        return self._closed

    async def close(self, code: int = 1000) -> None:
        """Drop waiting audio, write the control frames still queued (1 s at most), close the socket, end both tasks."""
        self._audio.clear()
        self._audio_ms = 0
        try:
            if self._closed is None:
                await _within(_FLUSH_S, self._idle.wait())
            await _within(_CLOSE_TIMEOUT_S + 1.0, self._sock.close(code))
            await _within(_FLUSH_S, asyncio.wait({self._tasks[0]}))            # it reads up to the close
        finally:
            self._end(SocketClosed(code, "closed by this side"))
            for task in self._tasks:
                task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _read(self) -> None:
        try:
            while True:
                frame = await self._sock.recv()
                self._show("in", frame)
                self._inbox.put_nowait(frame)
        except SocketClosed as closed:
            self._end(closed)
        except Exception as crash:                         # a socket that breaks its contract; the stream still ends
            _log.exception("the wire reader failed")
            self._end(SocketClosed(None, f"{type(crash).__name__}: {crash}"))
            await _within(_CLOSE_TIMEOUT_S + 1.0, self._sock.close(1011))

    async def _write(self) -> None:
        try:
            while self._closed is None:
                if self._control:
                    frame = self._control.popleft()
                elif self._audio:
                    frame, ms = self._audio.popleft()
                    self._audio_ms -= ms
                else:
                    self._idle.set()
                    self._wake.clear()
                    await self._wake.wait()
                    continue
                self._show("out", frame)
                await self._sock.send(frame)
        except SocketClosed as closed:
            await self._sock_gone(closed)
        except Exception as crash:                         # a frame that is not JSON: a bug in an adapter
            _log.exception("the wire writer failed")
            await self._sock_gone(SocketClosed(None, f"{type(crash).__name__}: {crash}"))

    async def _sock_gone(self, closed: SocketClosed) -> None:
        """The writer cannot go on. The reader ends the stream, once it has read what had already arrived."""
        if closed.code is None:
            self._closed = self._closed or closed
        self._idle.set()
        await _within(_CLOSE_TIMEOUT_S + 1.0, self._sock.close(1011 if closed.code is None else 1000))
        await _within(_FLUSH_S, asyncio.wait({self._tasks[0]}))
        if not self._tasks[0].done():                      # a socket whose recv() outlives its close(): end it here
            self._tasks[0].cancel()
            self._end(closed)

    def _end(self, closed: SocketClosed) -> None:
        self._closed = self._closed or closed
        self._control.clear()
        self._audio.clear()
        self._idle.set()
        self._wake.set()
        self._inbox.put_nowait(None)

    def _show(self, direction: Literal["out", "in"], frame: Mapping[str, Any]) -> None:
        if self._tap is None:
            return
        try:
            self._tap(direction, _elided(frame))
        except Exception:                                  # tracing must not end a call
            _log.exception("the wire tap failed and is off for this connection")
            self._tap = None


async def _within(seconds: float, waiting: Any) -> None:
    """Wait that long at most. Closing must not fail, so what the socket raises meanwhile is only logged."""
    try:
        async with asyncio.timeout(seconds):
            await waiting
    except (TimeoutError, SocketClosed):
        pass
    except Exception:
        _log.debug("closing the socket failed", exc_info=True)
