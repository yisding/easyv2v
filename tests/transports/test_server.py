"""The one-port server, over real sockets on this machine."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from xml.etree import ElementTree

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from easyv2v.errors import EasyV2VError
from easyv2v.transports.protocol import CallerAudio, KeyPressed, Transport, TransportEvent
from easyv2v.transports.server import serve
from tests.transports.test_twilio import CONNECTED, _hmac, start


class Calls:
    """What an app does with a call: opens it, plays a frame, and records what comes until the caller leaves."""
    def __init__(self) -> None:
        self.transports: list[Transport] = []
        self.events: list[TransportEvent] = []
        self.ended = 0

    async def __call__(self, transport: Transport) -> None:
        self.transports.append(transport)
        await transport.open(transport.info.input_formats[0], transport.info.output_formats[0])
        transport.write(b"\1\0" * 480)
        async for event in transport.events():
            self.events.append(event)
        self.ended += 1

    async def until(self, ended: int) -> None:
        async with asyncio.timeout(5):
            while self.ended < ended:
                await asyncio.sleep(0.01)


@asynccontextmanager
async def running(mode: Any, on_call: Any, **options: Any) -> AsyncIterator[int]:
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port: int = probe.getsockname()[1]
    server = asyncio.create_task(serve(mode, on_call, port=port, **options))
    async with asyncio.timeout(5):
        while not server.done():
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", port)
            except OSError:
                await asyncio.sleep(0.01)
            else:
                writer.close()
                break
    try:
        yield port
    finally:
        server.cancel()
        with pytest.raises(asyncio.CancelledError):
            await server


async def http(port: int, path: str, *, method: str = "GET", **headers: str) -> tuple[int, dict[str, str], str]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    lines = [f"{method} {path} HTTP/1.1", *(f"{name.replace('_', '-')}: {value}" for name, value in headers.items())]
    if "Host" not in headers:
        lines.append(f"Host: 127.0.0.1:{port}")
    writer.write("\r\n".join([*lines, "", ""]).encode())
    async with asyncio.timeout(5):
        head, _, body = (await reader.read()).decode().partition("\r\n\r\n")
    writer.close()
    status, *fields = head.split("\r\n")
    if not status:
        return 0, {}, ""                                    # closed without an answer
    return int(status.split()[1]), {name.lower(): value for name, _, value in (line.partition(": ") for line in fields)}, body


def stream_token(xml: str) -> str:
    parameter = ElementTree.fromstring(xml.encode()).find("Connect/Stream/Parameter")
    assert parameter is not None
    return parameter.get("value", "")


async def test_one_port_serves_page_twiml_and_sockets() -> None:
    calls = Calls()
    async with running("browser", calls) as port:
        status, headers, body = await http(port, "/")
        assert (status, headers["content-type"]) == (200, "text/html; charset=utf-8") and "<title>easyv2v" in body
        status, headers, body = await http(port, "/health")
        assert (status, headers["content-type"]) == (200, "application/json")
        assert json.loads(body) == {"status": "ok", "mode": "browser", "calls": 0, "max_calls": 10}
        assert [(await http(port, path))[0] for path in ("/twiml", "/twilio", "/x", "/../server.py")] == [404] * 4
        async with connect(f"ws://127.0.0.1:{port}/ws", origin=f"http://127.0.0.1:{port}") as page:       # type: ignore[arg-type]
            await page.send(json.dumps({"type": "config", "echo": "headset"}))
            assert json.loads(await page.recv())["type"] == "format"
            assert json.loads(await page.recv()) == {"type": "ready"}
            assert await page.recv() == bytes(4) + b"\1\0" * 480
            assert json.loads((await http(port, "/health"))[2])["calls"] == 1
            await page.send(b"\2\0" * 480)
            await page.send(json.dumps({"type": "key", "name": "interrupt"}))
        await calls.until(1)
        assert calls.transports[0].info.echo == "headset"
        first, second, _ = calls.events
        assert isinstance(first, CallerAudio) and first.pcm == b"\2\0" * 480 and second == KeyPressed("interrupt")

    calls = Calls()
    async with running("twilio", calls, token="s3cret") as port:
        status, headers, body = await http(port, "/twiml?CallSid=CA1&From=%2B15550199&token=s3cret", Host="voice.example.com")
        assert (status, headers["content-type"]) == (200, "text/xml; charset=utf-8")
        assert 'url="wss://voice.example.com/twilio"' in body
        assert [(await http(port, path))[0] for path in ("/", "/ws")] == [404, 404]
        async with connect(f"ws://127.0.0.1:{port}/twilio") as phone:
            await phone.send(json.dumps(CONNECTED))
            await phone.send(json.dumps(start(stream_token(body))))
            assert json.loads(await phone.recv())["event"] == "media"
            assert calls.transports[0].info.caller_id == "+15550199"
        await calls.until(1)


async def test_only_get_is_answered() -> None:
    """Twilio's default is POST; it must not reach a call, and the answer says what to change."""
    async with running("twilio", Calls(), auth_token="12345") as port:
        status, _, body = await http(port, "/twiml", method="POST")
        assert (status >= 400 or status == 0) and "<Response>" not in body      # websockets before 17 only closes


async def test_non_loopback_bind_needs_token() -> None:
    for host in ("0.0.0.0", "::", "", "192.0.2.1", "voice.example.com"):
        for token in (None, ""):
            with pytest.raises(EasyV2VError) as refused:
                await serve("browser", Calls(), host=host, port=1, token=token)
            assert refused.value.code == "EASYV2V_E204"
    async with running("browser", Calls(), host="0.0.0.0", token="s3cret") as port:
        assert (await http(port, "/health"))[0] == 200


async def test_twilio_needs_a_secret_on_every_host() -> None:
    """Twilio reaches a loopback bind through a tunnel or a proxy, and so does everybody else."""
    for options in ({}, {"auth_token": None}, {"auth_token": ""}, {"public_url": "https://voice.example.com"}, {"token": ""}):
        with pytest.raises(EasyV2VError) as refused:
            await serve("twilio", Calls(), port=1, **options)      # type: ignore[arg-type]
        assert refused.value.code == "EASYV2V_E204" and "auth_token" in refused.value.fix


async def test_a_page_that_renames_this_computer_cannot_start_calls() -> None:
    """DNS rebinding: Origin and Host agree, and both name the other page. The page itself is not served either."""
    calls = Calls()
    async with running("browser", calls) as port:
        for host in (f"evil.example:{port}", "127.0.0.1.evil.example", "localhost.evil.example", "[::1", "192.0.2.1"):
            status, _, body = await http(port, "/ws", Host=host, Origin=f"http://{host}", Upgrade="websocket",
                                         Connection="Upgrade", Sec_WebSocket_Version="13", Sec_WebSocket_Key="AAAAAAAAAAAAAAAAAAAAAA==")
            assert status == 403 and "token=" in body, host
            assert (await http(port, "/", Host=host))[0] == 403
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", "LOCALHOST", f"[::1]:{port}"):
            assert (await http(port, "/", Host=host))[0] == 200, host
    assert calls.transports == []
    async with running("browser", calls, token="s3cret") as port:           # with a token any address will do
        assert (await http(port, "/", Host="voice.example.com"))[0] == 200


async def test_debug_logs_hold_no_token(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    async with running("browser", Calls(), token="s3cret") as port:
        async with connect(f"ws://127.0.0.1:{port}/ws?token=s3cret", logger=logging.getLogger("elsewhere")) as page:
            await page.close()
    assert not [record for record in caplog.records if record.name != "elsewhere" and "s3cret" in record.getMessage()]


async def test_the_token_guards_calls() -> None:
    calls = Calls()
    async with running("browser", calls, token="s3cret") as port:
        for query in ("", "?token=wrong", "?token=%C3%A9"):
            with pytest.raises(InvalidStatus) as refused:
                await connect(f"ws://127.0.0.1:{port}/ws{query}")
            assert refused.value.response.status_code == 401
        async with connect(f"ws://127.0.0.1:{port}/ws?token=s3cret") as page:
            await page.send('{"type":"config"}')
            await page.recv()
        await calls.until(1)
    async with running("twilio", calls, token="s3cret") as port:
        assert (await http(port, "/twiml?CallSid=CA1"))[0] == 403
        assert (await http(port, "/twiml?CallSid=CA1&token=s3cret"))[0] == 200


async def test_another_page_cannot_start_calls() -> None:
    async with running("browser", Calls()) as port:
        for origin in ("https://evil.example", "null", f"http://127.0.0.1:{port + 1}"):
            with pytest.raises(InvalidStatus) as refused:
                await connect(f"ws://127.0.0.1:{port}/ws", origin=origin)          # type: ignore[arg-type]
            assert refused.value.response.status_code == 403


async def test_the_webhook_signature_is_checked() -> None:
    options = {"auth_token": "12345", "public_url": "https://voice.example.com/"}
    path = "/twiml?CallSid=CA1&From=%2B15550199"
    async with running("twilio", Calls(), **options) as port:
        good = _hmac("12345", f"https://voice.example.com{path}")
        assert (await http(port, path))[0] == 403
        assert (await http(port, path, X_Twilio_Signature="AAAA"))[0] == 403
        assert (await http(port, path + "&x=1", X_Twilio_Signature=good))[0] == 403
        status, _, body = await http(port, path, X_Twilio_Signature=good)
        assert status == 200 and 'url="wss://voice.example.com/twilio"' in body


async def test_a_stream_without_a_token_never_reaches_the_app() -> None:
    calls = Calls()
    async with running("twilio", calls, auth_token="12345") as port:
        async with connect(f"ws://127.0.0.1:{port}/twilio") as phone:
            await phone.send(json.dumps(CONNECTED))
            await phone.send(json.dumps(start("guess")))
            with pytest.raises(ConnectionClosed) as closed:
                await phone.recv()
        assert closed.value.rcvd is not None and closed.value.rcvd.code == 1008
    assert calls.transports == []


async def test_calls_beyond_the_limit_are_refused() -> None:
    calls = Calls()
    async with running("browser", calls, max_calls=1) as port:
        async with connect(f"ws://127.0.0.1:{port}/ws") as page:
            await page.send('{"type":"config"}')
            await page.recv()
            with pytest.raises(InvalidStatus) as refused:
                await connect(f"ws://127.0.0.1:{port}/ws")
            assert refused.value.response.status_code == 503
        await calls.until(1)
        async with connect(f"ws://127.0.0.1:{port}/ws") as page:                   # the line is free again
            await page.send('{"type":"config"}')
            await page.recv()
        await calls.until(2)
    async with running("twilio", calls, max_calls=0, token="s3cret") as port:
        assert "<Reject" in (await http(port, "/twiml?token=s3cret"))[2]


async def test_an_app_that_fails_does_not_stop_the_server(caplog: pytest.LogCaptureFixture) -> None:
    async def broken(transport: Transport) -> None:
        raise RuntimeError("no model")
    async with running("browser", broken, max_calls=1) as port:
        for _ in range(2):
            async with connect(f"ws://127.0.0.1:{port}/ws") as page:
                await page.send('{"type":"config"}')
                with pytest.raises(ConnectionClosed):
                    await page.recv()
        assert json.loads((await http(port, "/health"))[2])["calls"] == 0
    assert "a call ended with an error" in caplog.text


async def test_wrong_options_are_errors_before_anything_is_bound() -> None:
    cases: list[tuple[Any, dict[str, Any]]] = [("sip", {}), ("browser", {"auth_token": "x"}), ("twilio", {"auth_tokn": "x"})]
    for case, options in cases:
        with pytest.raises(EasyV2VError) as refused:
            await serve(case, Calls(), **options)
        assert refused.value.code == "EASYV2V_E101"

