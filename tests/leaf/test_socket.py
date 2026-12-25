"""easyv2v.models.socket: the engine over the in-memory pair, and open_websocket against a server on this machine."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Any

import pytest
from websockets.asyncio.server import ServerConnection, serve
from websockets.http11 import Request, Response

from easyv2v.models.socket import SocketClosed, WireEngine, open_websocket
from tests.fakes.memory_socket import MemorySocket, socket_pair

AUDIO = base64.b64encode(bytes(320)).decode()
Traced = list[tuple[str, Mapping[str, Any]]]


def _no_tap(direction: str, frame: Mapping[str, Any]) -> None:
    pass


async def _settle() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


@asynccontextmanager
async def _server(handler: Callable[[ServerConnection], Awaitable[None]], **options: Any) -> AsyncIterator[str]:
    async with serve(handler, "127.0.0.1", 0, **options) as server:
        yield f"ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}"


# ---- the engine -------------------------------------------------------------------------------------------

@pytest.mark.virtual_time
async def test_socket_two_lanes_control_first() -> None:
    client, server = socket_pair()
    engine = WireEngine(client, tap=_no_tap, audio_lane_ms=60)
    client.stall()
    engine.send_audio({"a": 0}, 20)
    await _settle()                                         # frame 0 is being written and cannot be recalled
    for number in range(1, 7):
        engine.send_audio({"a": number}, 20)
    engine.send_control({"c": 1})
    engine.send_control({"c": 2})
    client.unstall()
    await _settle()
    assert client.sent == [{"a": 0}, {"c": 1}, {"c": 2}, {"a": 4}, {"a": 5}, {"a": 6}]     # 60 ms, the newest

    engine.send_audio({"a": 7}, 500)                        # one frame longer than the lane still goes out
    engine.send_control({"c": 3})
    await _settle()
    assert client.sent[-2:] == [{"c": 3}, {"a": 7}]
    assert [await server.recv() for _ in range(8)] == client.sent
    await engine.close()


@pytest.mark.virtual_time
async def test_socket_frames_end_with_the_connection() -> None:
    client, server = socket_pair()
    engine = WireEngine(client, tap=_no_tap)
    await server.send({"n": 1})
    await server.send({"n": 2})
    await server.close(1008, "client inactivity")
    assert [frame async for frame in engine.frames()] == [{"n": 1}, {"n": 2}]
    assert engine.closed is not None and (engine.closed.code, engine.closed.reason) == (1008, "client inactivity")
    assert [frame async for frame in engine.frames()] == []                # it stays ended
    engine.send_control({"late": 1})                        # nothing to do, and nothing raises
    engine.send_audio({"late": 2}, 20)
    await engine.close()
    assert client.sent == [] and engine.closed.code == 1008


@pytest.mark.virtual_time
async def test_socket_close_flushes_control_and_leaves_no_task() -> None:
    before = asyncio.all_tasks()
    client, server = socket_pair()
    engine = WireEngine(client, tap=_no_tap)
    engine.send_audio({"a": 1}, 20)
    engine.send_control({"type": "session.close"})
    await engine.close(1000)
    await engine.close()                                    # twice is harmless
    assert client.sent == [{"type": "session.close"}]
    assert engine.closed is not None and engine.closed.code == 1000 and asyncio.all_tasks() == before
    assert await server.recv() == {"type": "session.close"}
    with pytest.raises(SocketClosed):
        await server.recv()

    stuck, _ = socket_pair()
    engine = WireEngine(stuck, tap=_no_tap)
    stuck.stall()
    engine.send_control({"c": 1})
    started = asyncio.get_running_loop().time()             # noqa: TID251
    await engine.close()
    assert asyncio.get_running_loop().time() - started <= 5.0 and asyncio.all_tasks() == before        # noqa: TID251


@pytest.mark.virtual_time
async def test_socket_tap_elides_audio() -> None:
    client, server = socket_pair()
    traced: Traced = []
    engine = WireEngine(client, tap=lambda direction, frame: traced.append((direction, frame)))
    sent: list[Mapping[str, Any]] = [
        {"type": "session.input_audio.append", "audio": AUDIO},
        {"type": "session.input_audio.append", "audio": "AACA"},
        {"realtimeInput": {"audio": {"data": AUDIO, "mimeType": "audio/pcm;rate=16000"}}},
        {"type": "session.thinking.append", "event_id": "op_1", "content": "Friday is free"}]
    received: list[Mapping[str, Any]] = [
        {"type": "session.output_audio.delta", "delta": "AACAAA=="},
        {"type": "session.output_transcript.delta", "delta": "Friday"},
        {"type": "x.output_audio_transcript.delta", "delta": "Friday"},
        {"serverContent": {"modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm", "data": AUDIO}}]}}},
        {"status": "done", "data": "Friday"}]
    for frame in sent:
        engine.send_control(frame)
    for frame in received:
        await server.send(frame)
    await _settle()
    assert [frame for direction, frame in traced if direction == "out"] == [
        {"type": "session.input_audio.append", "audio": "<320 bytes>"},
        {"type": "session.input_audio.append", "audio": "<3 bytes>"},
        {"realtimeInput": {"audio": {"data": "<320 bytes>", "mimeType": "audio/pcm;rate=16000"}}}, sent[3]]
    assert [frame for direction, frame in traced if direction == "in"] == [
        {"type": "session.output_audio.delta", "delta": "<4 bytes>"}, received[1], received[2],
        {"serverContent": {"modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "<320 bytes>"}}]}}},
        received[4]]
    assert client.sent == sent                              # the wire itself carries the audio
    stream = engine.frames()
    assert [await anext(stream) for _ in received] == received
    await engine.close()


@pytest.mark.virtual_time
async def test_a_failing_tap_does_not_end_the_call() -> None:
    client, server = socket_pair()

    def broken(direction: str, frame: Mapping[str, Any]) -> None:
        raise OSError("disk full")

    engine = WireEngine(client, tap=broken)
    engine.send_control({"c": 1})
    await server.send({"n": 1})
    assert await anext(engine.frames()) == {"n": 1} and await server.recv() == {"c": 1} and engine.closed is None
    await engine.close()


@pytest.mark.virtual_time
async def test_engine_keeps_the_newest_audio_frame_and_only_audio_displaces_audio() -> None:
    """An adapter sends its close message as audio of 0 ms, so that it leaves after the audio that already waits."""
    client, _server_end = socket_pair()
    engine = WireEngine(client, tap=_no_tap, audio_lane_ms=60)
    last = {"type": "close"}
    client.stall()
    engine.send_control({"c": 0})
    await _settle()                                         # this one is being written
    for number in range(6):
        engine.send_audio({"a": number}, 20)                # 120 ms: 0 to 2 are dropped
    engine.send_audio(last, 0)
    for number in range(1, 20):
        engine.send_control({"c": number})
    client.unstall()
    await _settle()
    control = [{"c": number} for number in range(20)]
    assert client.sent == [*control, {"a": 3}, {"a": 4}, {"a": 5}, last]

    client.stall()
    engine.send_control({"c": 20})
    await _settle()
    engine.send_audio({"a": 6}, 500)                        # alone over the lane, so the next frame displaces it
    engine.send_control({"c": 21})
    engine.send_audio(last, 0)
    client.unstall()
    await _settle()
    assert client.sent[len(control) + 4:] == [{"c": 20}, {"c": 21}, last]
    await engine.close()


@pytest.mark.virtual_time
async def test_socket_random_lanes_keep_control_order_and_newest_audio() -> None:
    rng = random.Random(11)
    for _ in range(60):
        client, _server_end = socket_pair()
        traced: Traced = []
        lane = rng.choice([40, 100, 200])
        engine = WireEngine(client, tap=lambda direction, frame: traced.append((direction, frame)), audio_lane_ms=lane)
        client.stall()
        engine.send_control({"c": "first"})
        await _settle()                                     # this one is being written
        control: list[Mapping[str, Any]] = []
        audio: list[tuple[Mapping[str, Any], int]] = []
        for number in range(rng.randrange(1, 40)):
            if rng.random() < 0.3:
                control.append({"c": number})
                engine.send_control(control[-1])
            else:
                audio.append(({"a": number}, rng.choice([10, 20, 60, 300])))
                engine.send_audio(*audio[-1])
        kept: list[Mapping[str, Any]] = []
        total = 0
        for frame, ms in reversed(audio):                   # the newest audio that fits the lane, and never none of it
            if kept and total + ms > lane:
                break
            kept.insert(0, frame)
            total += ms
        client.unstall()
        await _settle()
        assert client.sent == [{"c": "first"}, *control, *kept]                # every control frame, in order, first
        assert [frame for _, frame in traced] == client.sent                   # the tap sees the wire, not what was dropped
        await engine.close()


class _OddSocket:
    """A JsonSocket that breaks its contract in one way."""
    def __init__(self, *, recv: Exception | None = None, send: Exception | None = None, close: Exception | None = None) -> None:
        self._recv, self._send, self._close = recv, send, close
        self.closed_with: list[int] = []

    async def send(self, frame: Mapping[str, Any]) -> None:
        if self._send is not None:
            raise self._send

    async def recv(self) -> Mapping[str, Any]:
        if self._recv is not None:
            raise self._recv
        await asyncio.Event().wait()                        # nothing ever arrives, not even after close()
        return {}

    async def close(self, code: int = 1000) -> None:
        self.closed_with.append(code)
        if self._close is not None:
            raise self._close


@pytest.mark.virtual_time
async def test_socket_stream_ends_whatever_the_socket_does() -> None:
    before = asyncio.all_tasks()
    crashed = _OddSocket(recv=RuntimeError("boom"))
    engine = WireEngine(crashed, tap=_no_tap)
    assert [frame async for frame in engine.frames()] == []
    assert engine.closed is not None and engine.closed.code is None and "RuntimeError: boom" in engine.closed.reason
    await _settle()
    assert crashed.closed_with == [1011]                    # the reader gave up, so the socket is not left open
    await engine.close()

    deaf = _OddSocket(send=SocketClosed(1006, "reset"))     # the write fails, and recv() never notices
    engine = WireEngine(deaf, tap=_no_tap)
    engine.send_control({"c": 1})
    assert [frame async for frame in engine.frames()] == []                # and still the stream ends
    assert engine.closed is not None and (engine.closed.code, engine.closed.reason) == (1006, "reset")
    engine.send_control({"c": 2})
    await engine.close()

    stubborn = _OddSocket(close=OSError("already gone"))
    engine = WireEngine(stubborn, tap=_no_tap)
    engine.send_control({"c": 1})
    await engine.close(1001)                                # closing never fails
    assert engine.closed is not None and engine.closed.code == 1001 and stubborn.closed_with == [1001]
    assert [frame async for frame in engine.frames()] == [] and asyncio.all_tasks() == before


# ---- failures ---------------------------------------------------------------------------------------------

@pytest.mark.virtual_time
async def test_socket_classifies_failures() -> None:
    """A close code, a dropped connection and a frame that cannot be written each end the stream with their own code."""
    async def ended(how: Callable[[WireEngine, MemorySocket], Awaitable[None]]) -> tuple[int | None, str]:
        client, server = socket_pair()
        engine = WireEngine(client, tap=_no_tap)
        await server.send({"n": 1})
        await how(engine, server)
        assert [frame async for frame in engine.frames()] == [{"n": 1}]    # what had arrived is not lost
        assert engine.closed is not None
        await engine.close()
        return engine.closed.code, engine.closed.reason

    async def refused(engine: WireEngine, server: MemorySocket) -> None: await server.close(1007, "bad field")
    async def dropped(engine: WireEngine, server: MemorySocket) -> None: server.drop()
    async def not_json(engine: WireEngine, server: MemorySocket) -> None: engine.send_control({"x": object()})
    async def ours(engine: WireEngine, server: MemorySocket) -> None: await engine.close(1000)

    assert await ended(refused) == (1007, "bad field") and await ended(dropped) == (1006, "")
    assert (await ended(ours))[0] == 1000
    code, reason = await ended(not_json)
    assert code is None and "TypeError" in reason


async def test_open_websocket_classifies_failures() -> None:
    def refuse(connection: ServerConnection, request: Request) -> Response:
        return connection.respond(HTTPStatus.UNAUTHORIZED, "invalid key\n")

    async def closes(connection: ServerConnection) -> None:
        await connection.recv()
        await connection.close(1008, "client inactivity")

    async def vanishes(connection: ServerConnection) -> None:
        await connection.recv()
        connection.transport.abort()

    async with _server(closes, process_request=refuse) as url:
        with pytest.raises(SocketClosed) as raised:
            await open_websocket(url, {})
        assert (raised.value.code, raised.value.reason) == (401, "invalid key")
    with pytest.raises(SocketClosed) as raised:
        await open_websocket(url, {})                       # nobody listens there any more
    assert raised.value.code is None and raised.value.reason
    with pytest.raises(SocketClosed) as raised:
        await open_websocket("https://not-a-websocket", {})
    assert raised.value.code is None

    for handler, code in ((closes, 1008), (vanishes, 1006)):
        async with _server(handler) as url:
            socket = await open_websocket(url, {})
            await socket.send({"hello": 1})
            with pytest.raises(SocketClosed) as raised:
                await socket.recv()
            assert raised.value.code == code
            with pytest.raises(SocketClosed):
                await socket.send({"hello": 2})
            await socket.close()


async def test_a_redirect_is_not_followed_with_the_key() -> None:
    """websockets removes only the headers it knows when it changes the host, and x-goog-api-key is not one of them."""
    reached: list[Request] = []

    async def other(connection: ServerConnection) -> None:
        assert connection.request is not None
        reached.append(connection.request)

    async with _server(other) as elsewhere:
        def move(connection: ServerConnection, request: Request) -> Response:
            response = connection.respond(HTTPStatus.FOUND, "")
            response.headers["Location"] = elsewhere.replace("127.0.0.1", "localhost")
            return response

        async with _server(other, process_request=move) as url:
            with pytest.raises(SocketClosed) as raised:
                await open_websocket(url, {"x-goog-api-key": "s3cret"})
    assert raised.value.code == 302 and reached == []


async def test_a_header_that_cannot_be_sent_is_named_and_not_shown() -> None:
    async def nobody(connection: ServerConnection) -> None:
        await connection.wait_closed()

    key = f"sk-{'s3' + 'cret'}\u201d"                       # a traceback shows this line, too
    async with _server(nobody) as url:
        with pytest.raises(SocketClosed) as raised:
            await open_websocket(url, {"Authorization": f"Bearer {key}"})
    assert raised.value.code is None and "s3cret" not in "".join(traceback.format_exception(raised.value))


async def test_debug_logs_hold_no_key(caplog: pytest.LogCaptureFixture) -> None:
    async def nobody(connection: ServerConnection) -> None:
        await connection.wait_closed()

    caplog.set_level("DEBUG")
    async with _server(nobody, logger=logging.getLogger("elsewhere")) as url:
        await (await open_websocket(url, {"x-goog-api-key": "s3cret"})).close()
    assert not [record for record in caplog.records if record.name != "elsewhere" and "s3cret" in record.getMessage()]


async def test_socket_accepts_text_and_binary_json() -> None:
    got: list[Any] = []
    big = "x" * 2_000_000                                   # above the library's default limit of 1 MiB

    async def talk(connection: ServerConnection) -> None:
        assert connection.request is not None
        got.append(connection.request.headers["x-goog-api-key"])
        got.append(await connection.recv())
        await connection.send(json.dumps({"n": 1, "text": "caf\u00e9"}))
        await connection.send(json.dumps({"n": 2, "text": "caf\u00e9"}, ensure_ascii=False).encode())
        await connection.send("not json")
        await connection.send("[1]")
        await connection.send(b"\xff\xfe\x00")
        await connection.send(json.dumps({"n": 3, "text": big}))
        await connection.wait_closed()

    async with _server(talk) as url:
        engine = WireEngine(await open_websocket(url, {"x-goog-api-key": "k"}), tap=_no_tap)
        engine.send_control({"text": "ol\u00e9"})
        stream = engine.frames()
        frames = [await anext(stream) for _ in range(3)]
        await engine.close()
    assert frames == [{"n": 1, "text": "caf\u00e9"}, {"n": 2, "text": "caf\u00e9"}, {"n": 3, "text": big}]
    assert got == ["k", '{"text":"ol\u00e9"}']               # sent as one text frame
    assert engine.closed is not None and engine.closed.code == 1000
