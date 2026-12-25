"""Twilio Media Streams.

Twilio fetches the TwiML with GET, which gives the call a one-time stream token, and then connects its WebSocket. The
token comes back in the first message; without a good one the socket is closed before anything else is started."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import quoteattr

from websockets.exceptions import ConnectionClosed

from easyv2v._clock import now as loop_now
from easyv2v.audio.formats import AudioFormat
from easyv2v.transports.browser import SocketTransport, parsed
from easyv2v.transports.memory import KEYS, REPORT_S
from easyv2v.transports.protocol import CallerAudio, KeyPressed, Playhead, TransportInfo

if TYPE_CHECKING:
    from easyv2v.transports.browser import Socket

MULAW8 = AudioFormat("mulaw", 8_000)
TOKEN_TTL_S = 60.0                                         # between the TwiML and the stream
START_TIMEOUT_S = 10.0


# ---- the webhook --------------------------------------------------------------------------------------------------

def twiml(stream_url: str, token: str) -> str:
    """Connect the call to our WebSocket. Twilio drops a query string from the URL, so the token is a parameter.
    Nothing follows <Connect>, so the call ends when we close the socket."""
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            f"<Response><Connect><Stream url={quoteattr(stream_url)}>"
            f'<Parameter name="token" value={quoteattr(token)}/></Stream></Connect></Response>')


BUSY = '<?xml version="1.0" encoding="UTF-8"?>\n<Response><Reject reason="busy"/></Response>'


def signed_by_twilio(auth_token: str, url: str, signature: str) -> bool:
    """X-Twilio-Signature of a GET request: HMAC-SHA1 of the whole URL, as Twilio was given it, in base64."""
    wanted = base64.b64encode(hmac.new(auth_token.encode(), url.encode(), hashlib.sha1).digest())
    return hmac.compare_digest(wanted, signature.encode())


@dataclass(frozen=True, slots=True)
class _Issued:
    expires_at: float; call_id: str; caller_id: str | None


# What Twilio puts in the place of a number that was withheld or is unknown: these words, or their keys on a telephone
_NO_NUMBER = frozenset("anonymous restricted blocked unknown unavailable private 266696687 7378742833 2562533 8656696 86282452253".split())


def caller_number(given: str | None) -> str | None:
    """None for a withheld number. Otherwise all who withhold theirs would look like one caller."""
    return given if given and given.lstrip("+").partition("@")[0].strip().lower() not in _NO_NUMBER else None


class StreamTokens:
    """One token per TwiML answer, good for one stream of that call within a minute."""
    def __init__(self) -> None:
        self._live: dict[str, _Issued] = {}

    def issue(self, call_id: str, caller_id: str | None) -> str:
        now = loop_now()
        self._live = {token: issued for token, issued in self._live.items() if issued.expires_at > now}
        token = secrets.token_urlsafe(24)
        self._live[token] = _Issued(now + TOKEN_TTL_S, call_id, caller_number(caller_id))
        return token

    def redeem(self, token: str, call_id: str) -> _Issued | None:
        issued = self._live.pop(token, None)
        if issued is None or issued.expires_at <= loop_now() or issued.call_id not in ("", call_id):
            return None
        return issued


# ---- the stream -------------------------------------------------------------------------------------------------

async def accept(socket: Socket, tokens: StreamTokens) -> TwilioTransport | None:
    """Read up to the start message. None: not a stream that we asked for."""
    try:
        async with asyncio.timeout(START_TIMEOUT_S):
            message = parsed(await socket.recv())
            if message.get("event") == "connected":
                message = parsed(await socket.recv())
    except (TimeoutError, ConnectionClosed):
        return None
    start = _part(message, "start") if message.get("event") == "start" else {}
    token, stream_id = _part(start, "customParameters").get("token"), start.get("streamSid")
    issued = tokens.redeem(token, str(start.get("callSid", ""))) if isinstance(token, str) else None
    shape = _part(start, "mediaFormat")
    if issued is None or not isinstance(stream_id, str) or shape.get("encoding", "audio/x-mulaw") != "audio/x-mulaw":
        return None
    return TwilioTransport(socket, stream_id, caller_id=issued.caller_id)


def _part(message: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    part = message.get(name)
    return part if isinstance(part, dict) else {}


class TwilioTransport(SocketTransport):
    """Implements Transport over a Media Streams WebSocket. The server builds one per call."""
    def __init__(self, socket: Socket, stream_id: str, *, caller_id: str | None = None) -> None:
        super().__init__(socket, TransportInfo("twilio", (MULAW8,), (MULAW8,), "mark", 160, "headset", phone=True,
                                               actions=frozenset({"hangup"}), caller_id=caller_id))
        self._stream_id = stream_id
        self._marks: dict[str, int] = {}                   # outstanding marks of this epoch -> the cursor they confirm
        self._marked = self._last_mark = 0                 # cursor of the newest mark; number of marks sent

    def clear(self) -> Playhead:
        # Twilio now returns every outstanding mark at once, played or not. None of them counts any more
        self._marks.clear()
        self._marked = 0
        return super().clear()

    def _send_audio(self, pcm: bytes, mark: str | None) -> None:
        payload = base64.b64encode(pcm).decode("ascii")
        self._queue_json({"event": "media", "streamSid": self._stream_id, "media": {"payload": payload}}, droppable=True)
        written = self._playout.written
        if mark is not None or written - self._marked >= round(REPORT_S * MULAW8.rate):
            self._last_mark += 1
            self._marked = written
            self._marks[name := f"m{self._last_mark}"] = written
            self._queue_json({"event": "mark", "streamSid": self._stream_id, "mark": {"name": name}}, droppable=True)

    def _send_clear(self) -> None:
        self._queue_json({"event": "clear", "streamSid": self._stream_id})

    def _on_message(self, message: str | bytes) -> None:
        said = parsed(message)
        match said.get("event"):
            case "media":
                media = _part(said, "media")
                if media.get("track", "inbound") == "inbound":
                    try:
                        pcm = base64.b64decode(str(media.get("payload", "")), validate=True)
                    except ValueError:
                        return
                    if pcm:
                        self._events.put(CallerAudio(pcm, loop_now()))
            case "mark":
                cursor = self._marks.pop(str(_part(said, "mark").get("name")), None)
                if cursor is not None:
                    self._reported(cursor, self._playout.epoch)
            case "dtmf":
                key = _part(said, "dtmf").get("digit")
                if isinstance(key, str) and key in KEYS:
                    self._events.put(KeyPressed(key))
            case "stop":
                self._events.close("caller_left")
