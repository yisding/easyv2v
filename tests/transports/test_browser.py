"""The page's wire protocol. Nothing the page says is trusted."""

from __future__ import annotations

import asyncio
import json
import re
import struct
from importlib import resources
from typing import Any

import pytest

from easyv2v._clock import now as loop_now
from easyv2v.transports.browser import BrowserTransport
from easyv2v.transports.memory import PCM16, PCM24
from easyv2v.transports.protocol import CallerAudio, KeyPressed, Played, TransportClosed, TransportEvent
from tests.support import make_transport_info
from tests.transports.rig import FakeSocket

pytestmark = pytest.mark.virtual_time
READERS: list[asyncio.Task[None]] = []                     # each ends with its transport


async def dial() -> tuple[BrowserTransport, FakeSocket, list[TransportEvent]]:
    socket = FakeSocket()
    transport = BrowserTransport(socket)
    await transport.open(PCM16, PCM24)
    events: list[TransportEvent] = []

    async def read() -> None:
        async for event in transport.events():
            events.append(event)
    READERS.append(asyncio.create_task(read()))
    return transport, socket, events


async def test_wire_of_a_call() -> None:
    transport, socket, _ = await dial()
    assert transport.info == make_transport_info("browser")
    transport.write(b"\1\0" * 480)
    assert transport.write(b"\2\0" * 480, mark="clip1") == 960
    await asyncio.sleep(0.01)
    transport.clear()
    transport.write(b"\3\0" * 480)
    await asyncio.sleep(0.01)
    assert [json.loads(message) if isinstance(message, str) else message for message in socket.sent] == [
        {"type": "format", "input": {"encoding": "pcm16", "rate": 16_000}, "output": {"encoding": "pcm16", "rate": 24_000}},
        {"type": "ready"},
        struct.pack("<I", 0) + b"\1\0" * 480,
        struct.pack("<I", 0) + b"\2\0" * 480,
        {"type": "mark", "name": "1:clip1", "epoch": 0, "samples": 960},
        {"type": "clear", "epoch": 1},
        struct.pack("<I", 1) + b"\3\0" * 480]
    await transport.close()
    assert socket.closed == (1000, "the call is over")


async def test_audio_that_has_not_left_is_dropped_by_a_clear() -> None:
    transport, socket, _ = await dial()
    await asyncio.sleep(0)
    count = len(socket.sent)
    transport.write(b"\1\0" * 480, mark="m")
    transport.clear()
    transport.write(b"\2\0" * 480)
    await asyncio.sleep(0.01)
    assert socket.sent[count:] == ['{"type":"clear","epoch":1}', struct.pack("<I", 1) + b"\2\0" * 480]
    await transport.close()


async def test_what_the_page_says() -> None:
    transport, socket, events = await dial()
    transport.write(b"\1\0" * 4_800, mark="m")
    for message in (b"\5\0" * 320, {"type": "played", "samples": 2_400, "epoch": 0}, {"type": "mark", "name": "1:m"},
                    {"type": "key", "name": "interrupt"}, {"type": "key", "name": "7"}):
        socket.answer(message)
    await asyncio.sleep(0.05)
    assert [event if not isinstance(event, Played) else (event.head.cursor, event.head.confirmed) for event in events] == [
        CallerAudio(b"\5\0" * 320, 0.0), (2_400, True), (4_800, True), KeyPressed("interrupt"), KeyPressed("7")]
    socket.leave()
    await asyncio.sleep(0.01)
    assert events[-1] == TransportClosed("caller_left")
    assert transport.write(b"\1\0" * 480) == 4_800         # nobody is there any more
    await transport.close()
    assert len(events) == 6


@pytest.mark.parametrize("message", [
    b"", b"\1\0\1", "", "nonsense", "[1]", "17", '"played"', "[" * 100_000, {"type": "played"}, {"type": "unknown"},
    {"type": "played", "samples": "9", "epoch": 0}, {"type": "played", "samples": True, "epoch": 0},
    {"type": "played", "samples": 1.5, "epoch": 0}, {"type": "played", "samples": -4, "epoch": 0},
    {"type": "played", "samples": 100, "epoch": 5}, {"type": "cleared", "samples": 100, "epoch": -1},
    {"type": "played", "samples": 100, "epoch": [0]}, {"type": "mark", "name": "2:x"}, {"type": "mark", "name": ["x"]},
    {"type": "mark"}, {"type": "key"}, {"type": "key", "name": "rm -rf"}, {"type": "key", "name": ["1"]},
    {"type": ["played"], "samples": 1, "epoch": 0}])
async def test_nonsense_is_ignored(message: str | bytes | dict[str, Any]) -> None:
    transport, socket, events = await dial()
    transport.write(b"\1\0" * 4_800)
    socket.answer(message)
    socket.answer({"type": "played", "samples": 10**30, "epoch": 0})
    await asyncio.sleep(0.01)
    assert [event.head.cursor for event in events if isinstance(event, Played)] == [4_800]           # clamped
    assert len(events) == 1
    await transport.close()


async def test_a_broken_socket_is_an_error() -> None:
    transport, socket, events = await dial()
    socket.fail()
    await asyncio.sleep(0.01)
    assert events == [TransportClosed("error")]
    await transport.close()


async def test_close_does_not_wait_for_a_stuck_network() -> None:
    class Stuck(FakeSocket):
        async def send(self, message: str | bytes, /) -> None:
            await asyncio.Event().wait()
    transport = BrowserTransport(Stuck())
    await transport.open(PCM24, PCM24)
    begun = loop_now()
    await transport.close()
    assert loop_now() - begun == pytest.approx(1.0)


@pytest.mark.parametrize("config, echo", [
    ({"type": "config", "echo": "headset"}, "headset"), ({"type": "config", "echo": "open"}, "open"),
    ({"type": "config", "echo": "loud"}, "aec"), ({"type": "config", "echo": ["open"]}, "aec"), ({"type": "config"}, "aec"),
    ({"type": "played"}, None), (b"\0\0", None), (None, None)])
async def test_the_first_message_says_how_the_caller_listens(config: Any, echo: str | None) -> None:
    socket = FakeSocket()
    transport = BrowserTransport(socket)
    if config is not None:
        socket.answer(config)
    assert await transport.configure() is (echo is not None)
    assert transport.info.echo == (echo or "aec")
    assert loop_now() <= 10.0


def page() -> str:
    return resources.files("easyv2v.transports").joinpath("playground.html").read_text(encoding="utf-8")


def test_the_page_speaks_the_same_protocol() -> None:
    """Every message type on either side is known to the page, and it loads nothing from anywhere."""
    text = page()
    for name in ("config", "played", "cleared", "mark", "key"):
        assert re.search(rf'type: "{name}"', text), name
    for name in ("format", "ready", "clear", "mark"):
        assert f'order.type === "{name}"' in text, name
    assert not re.search(r"""(src|href)=["']?(https?:)?//|@import|fetch\(""", text)
