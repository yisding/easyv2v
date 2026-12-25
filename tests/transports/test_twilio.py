"""Media Streams: the wire, marks, stream tokens, and the webhook."""

from __future__ import annotations

import asyncio
import base64
import hashlib
from typing import Any
from xml.etree import ElementTree

import pytest

from easyv2v.transports import twilio
from easyv2v.transports.protocol import CallerAudio, KeyPressed, Played, TransportClosed, TransportEvent
from easyv2v.transports.twilio import MULAW8, StreamTokens, TwilioTransport
from tests.support import make_transport_info
from tests.transports.rig import FakePhone, FakeSocket

FRAME = b"\x7f" * 160
READERS: list[asyncio.Task[None]] = []                     # each ends with its transport


async def dial(socket: FakeSocket) -> tuple[TwilioTransport, list[TransportEvent]]:
    transport = TwilioTransport(socket, "MZ1", caller_id="+15550100")
    await transport.open(MULAW8, MULAW8)
    events: list[TransportEvent] = []

    async def read() -> None:
        async for event in transport.events():
            events.append(event)
    READERS.append(asyncio.create_task(read()))
    return transport, events


def heads(events: list[TransportEvent]) -> list[tuple[int, int, bool]]:
    return [(event.head.epoch, event.head.cursor, event.head.confirmed) for event in events if isinstance(event, Played)]


@pytest.mark.virtual_time
async def test_wire_of_a_call() -> None:
    """A mark every 100 ms and after a marked frame."""
    socket = FakeSocket()
    transport, events = await dial(socket)
    assert transport.info == make_transport_info("twilio")
    for index in range(7):
        transport.write(FRAME, mark="clip1" if index == 6 else None)
    await asyncio.sleep(0.01)
    media = {"event": "media", "streamSid": "MZ1", "media": {"payload": base64.b64encode(FRAME).decode()}}
    marks = [{"event": "mark", "streamSid": "MZ1", "mark": {"name": name}} for name in ("m1", "m2", "m3")]
    assert socket.json_sent() == [*[media] * 5, marks[0], *[media] * 2, marks[1]]
    assert transport.playhead().precision == "mark" and heads(events) == []
    socket.answer(marks[0])
    socket.answer(marks[1])
    await asyncio.sleep(0.01)
    assert heads(events) == [(0, 800, True), (0, 1_120, True)]
    transport.clear()
    for _ in range(5):
        transport.write(FRAME)
    await asyncio.sleep(0.01)
    assert socket.json_sent()[9:] == [{"event": "clear", "streamSid": "MZ1"}, *[media] * 5, marks[2]]
    await transport.perform("hangup")
    await asyncio.sleep(0)
    assert socket.closed is not None and events[-1] == TransportClosed("closed")


@pytest.mark.virtual_time
async def test_twilio_marks_after_clear_do_not_count() -> None:
    """T47: on a clear, Twilio returns every outstanding mark at once."""
    phone = FakePhone()
    speaker = asyncio.create_task(phone.speaker.run())
    transport, events = await dial(phone)
    for index in range(50):                                # one second
        transport.write(FRAME, mark="clip" if index == 49 else None)
    await asyncio.sleep(0.33)
    before = heads(events)
    final = transport.clear()
    transport.write(FRAME)
    assert before == [(0, 800, True), (0, 1_600, True)] and 1_600 <= final.cursor < 2_640
    await asyncio.sleep(0.1)
    names = [message["mark"]["name"] for message in phone.json_sent() if message["event"] == "mark"]
    assert len(names) == 10                                # all ten came back, eight of them after the clear
    assert not phone._marks
    assert heads(events) == before
    head = transport.playhead()
    assert (head.epoch, head.cursor, head.confirmed) == (1, 160, False)
    speaker.cancel()
    await transport.close()


@pytest.mark.virtual_time
async def test_what_twilio_says() -> None:
    socket = FakeSocket()
    transport, events = await dial(socket)
    payload = base64.b64encode(FRAME).decode()
    for message in ({"event": "media", "media": {"track": "inbound", "payload": payload}},
                    {"event": "media", "media": {"track": "outbound", "payload": payload}},
                    {"event": "media", "media": {"payload": "%%%"}}, {"event": "media", "media": {"payload": "\u00e9"}},
                    {"event": "media"}, {"event": "media", "media": 3}, {"event": "mark", "mark": {"name": "m9"}},
                    {"event": "dtmf", "dtmf": {"track": "inbound_track", "digit": "#"}}, {"event": "dtmf", "dtmf": {"digit": "A"}},
                    {"event": "dtmf", "dtmf": {"digit": ["1"]}}, {"event": "new"}, b"\0", "{", {"event": "stop"}):
        socket.answer(message)
    await asyncio.sleep(0.01)
    assert events == [CallerAudio(FRAME, 0.0), KeyPressed("#"), TransportClosed("caller_left")]
    await transport.close()


# ---- stream tokens ---------------------------------------------------------------------------------------------------

def start(token: Any, **changes: Any) -> dict[str, Any]:
    return {"event": "start", "streamSid": "MZ1", "start": {
        "streamSid": "MZ1", "callSid": "CA1", "tracks": ["inbound"], "customParameters": {"token": token},
        "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}, **changes}}


CONNECTED = {"event": "connected", "protocol": "Call", "version": "1.0.0"}


@pytest.mark.virtual_time
async def test_a_stream_needs_the_token_of_its_call() -> None:
    tokens = StreamTokens()
    good = tokens.issue("CA1", "+15550199")

    async def stream(*messages: dict[str, Any]) -> TwilioTransport | None:
        socket = FakeSocket()
        for message in messages:
            socket.answer(message)
        return await twilio.accept(socket, tokens)
    accepted = await stream(CONNECTED, start(good))
    assert accepted is not None and accepted.info.caller_id == "+15550199"
    assert await stream(CONNECTED, start(good)) is None                                 # used up
    assert await stream(CONNECTED, start("guess")) is None
    assert await stream(CONNECTED, start(None)) is None and await stream(CONNECTED, start([1])) is None
    assert await stream(CONNECTED, start(tokens.issue("CA2", None))) is None             # of another call
    assert await stream(CONNECTED, start(tokens.issue("CA1", None), customParameters=None)) is None
    assert await stream(CONNECTED, start(tokens.issue("CA1", None), mediaFormat={"encoding": "audio/l16"})) is None
    assert await stream(CONNECTED, {"event": "media"}) is None
    assert await stream() is None                                                        # says nothing for 10 s
    old = tokens.issue("CA1", None)
    await asyncio.sleep(61)
    assert await stream(CONNECTED, start(old)) is None
    tokens.issue("CA1", None)
    assert len(tokens._live) == 1                                                        # expired ones are forgotten


# ---- the webhook -----------------------------------------------------------------------------------------------------

def test_twiml_is_escaped() -> None:
    root = ElementTree.fromstring(twilio.twiml('wss://a.example/twilio?x="1"&y=<2>', "t&k").encode())
    stream = root.find("Connect/Stream")
    assert root.tag == "Response" and stream is not None
    assert stream.get("url") == 'wss://a.example/twilio?x="1"&y=<2>'
    parameter = stream.find("Parameter")
    assert parameter is not None and (parameter.get("name"), parameter.get("value")) == ("token", "t&k")
    assert ElementTree.fromstring(twilio.BUSY.encode()).find("Reject") is not None


def test_signature_check() -> None:
    url = "https://voice.example.com/twiml?CallSid=CA1&From=%2B15550199"
    assert twilio.signed_by_twilio("12345", url, _hmac("12345", url))
    assert not twilio.signed_by_twilio("12345", url, "") and not twilio.signed_by_twilio("12345", url, "\u00e9")
    assert not twilio.signed_by_twilio("other", url, _hmac("12345", url))
    assert not twilio.signed_by_twilio("12345", url + "&x=1", _hmac("12345", url))


def _hmac(auth_token: str, url: str) -> str:
    """HMAC-SHA1 from its definition."""
    key = auth_token.encode().ljust(64, b"\0")
    inner = hashlib.sha1(bytes(byte ^ 0x36 for byte in key) + url.encode()).digest()
    return base64.b64encode(hashlib.sha1(bytes(byte ^ 0x5C for byte in key) + inner).digest()).decode()


@pytest.mark.virtual_time
async def test_the_line_is_watched_before_it_is_opened() -> None:
    phone = FakePhone(trip_s=0.0)
    transport = TwilioTransport(phone, "MZ1")
    gone = asyncio.create_task(transport.gone())
    for sound in (b"\x01", b"\x02"):
        phone.answer({"event": "media", "streamSid": "MZ1", "media": {"payload": base64.b64encode(sound * 160).decode()}})
        await asyncio.sleep(0.75)
    await transport.open(MULAW8, MULAW8)
    phone.answer({"event": "stop", "streamSid": "MZ1"})
    assert await gone == TransportClosed("caller_left")
    old, *rest = [event async for event in transport.events()]             # what came long before nobody needs any more
    assert isinstance(old, CallerAudio) and old.pcm == b"\x02" * 160 and rest == [TransportClosed("caller_left")]
    await transport.close()


@pytest.mark.parametrize("given,caller", [("+15551234567", "+15551234567"), ("+266696687", None), ("Anonymous", None), ("", None),
                                          ("anonymous@anonymous.invalid", None), ("RESTRICTED", None), (None, None)])
async def test_a_withheld_number_is_no_caller_id(given: str | None, caller: str | None) -> None:
    tokens = twilio.StreamTokens()
    issued = tokens.redeem(tokens.issue("CA1", given), "CA1")
    assert issued is not None and issued.caller_id == caller
