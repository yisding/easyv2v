"""One port for the page, health, TwiML and the WebSockets."""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from importlib import resources
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import serve as listen

from easyv2v.errors import EasyV2VError, error
from easyv2v.transports import browser, twilio

if TYPE_CHECKING:
    from websockets.asyncio.server import ServerConnection
    from websockets.http11 import Request, Response

    from easyv2v.transports.protocol import Transport

OnCall = Callable[["Transport"], Awaitable[object]]     # runs one call on its transport; the call is over when it returns

_OPTIONS = {"browser": frozenset[str](), "twilio": frozenset({"auth_token", "public_url"})}
_TRY_AGAIN_LATER, _NOT_ALLOWED = 1013, 1008                # WebSocket close codes
_LARGEST_MESSAGE = 1 << 17                                 # 2.7 s of 24 kHz audio

_log = logging.getLogger(__name__)
_websockets_log = logging.getLogger("easyv2v.websockets.server")
_websockets_log.setLevel(logging.INFO)                     # at DEBUG, websockets writes every request line, and tokens with it


async def serve(mode: Literal["browser", "twilio"], on_call: OnCall, *, host: str = "127.0.0.1", port: int = 8765,
                token: str | None = None, max_calls: int = 10, **transport_options: Any) -> None:
    # serves until cancelled: builds one transport per accepted call and awaits on_call(transport).
    # E204 for a non-loopback host without a token, and for "twilio" without auth_token or token;
    # calls beyond max_calls are refused
    """mode "browser": GET / is the playground page and /ws its WebSocket; with a token, /ws needs ?token=, which the
    page passes on from its own address (the page itself holds no secret and is served without it). Without a token the
    page and its socket answer only at a loopback address.
    mode "twilio": GET /twiml is the voice webhook (HTTP GET, not POST) and /twilio the media stream. transport_options:
    auth_token, the Twilio auth token, turns the signature check on; without it `token` must be in the webhook's query.
    One of the two is required on every host, because Twilio needs a public address.
    public_url, for example "https://voice.example.com", is where Twilio reaches us, when the Host header does not say.
    GET /health answers in both modes."""
    if mode not in _OPTIONS:
        raise error("E101", message=f"there is no server mode {mode!r}", fix='use "browser" or "twilio"')
    for name in transport_options:
        if name not in _OPTIONS[mode]:
            raise error("E101", message=f"{mode} has no transport option {name!r}",
                        fix=f"it takes {', '.join(sorted(_OPTIONS[mode])) or 'none'}")
    if not token and not _is_loopback(host):
        raise error("E204", host=host)
    if mode == "twilio" and not token and not transport_options.get("auth_token"):
        raise error("E204", message="Twilio mode has neither auth_token= nor token=, so anybody who finds the public address "
                    "could start calls", fix='pass auth_token=os.environ["TWILIO_AUTH_TOKEN"]')
    desk = _Desk(mode, on_call, token or None, max_calls, **transport_options)
    async with listen(desk.handle, host, port, process_request=desk.answer, compression=None, close_timeout=1.0,
                      max_size=_LARGEST_MESSAGE, logger=_websockets_log) as server:
        await server.serve_forever()


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


class _Desk:
    def __init__(self, mode: str, on_call: OnCall, token: str | None, max_calls: int, *, auth_token: str | None = None,
                 public_url: str | None = None) -> None:
        self._mode, self._on_call, self._token, self._max_calls = mode, on_call, token, max_calls
        self._auth_token, self._public_url = auth_token or None, public_url.rstrip("/") if public_url else None
        self._calls = 0
        self._stream_tokens = twilio.StreamTokens()

    # ---- plain HTTP ----
    def answer(self, connection: ServerConnection, request: Request) -> Response | None:
        """None lets the WebSocket handshake go on."""
        url = urlsplit(request.path)
        query = {name: values[-1] for name, values in parse_qs(url.query).items()}
        full = self._calls >= self._max_calls
        if getattr(request, "method", "GET") != "GET":     # before websockets 15 only GET gets this far
            return connection.respond(405, "Only GET is answered. Set the Twilio voice webhook to HTTP GET.\n")
        if self._mode == "browser" and url.path in ("/", "/ws") and not self._addressed_here(request):
            return connection.respond(403, "Without a token this server answers only at http://localhost and http://127.0.0.1. "
                                           "Start it with token=... to use another address.\n")
        match self._mode, url.path:
            case _, "/health":
                state = {"status": "ok", "mode": self._mode, "calls": self._calls, "max_calls": self._max_calls}
                return self._page(connection, json.dumps(state), "application/json")
            case "browser", "/":
                page = resources.files("easyv2v.transports").joinpath("playground.html").read_text(encoding="utf-8")
                return self._page(connection, page, "text/html; charset=utf-8")
            case "browser", "/ws":
                if not self._same_origin(request):
                    return connection.respond(403, "This page may not start calls here.\n")
                if not self._knows_token(query):
                    return connection.respond(401, "The token is missing or wrong: open the page with ?token=...\n")
                return connection.respond(503, "All lines are busy.\n") if full else None
            case "twilio", "/twiml":
                if not self._from_twilio(request, query):
                    return connection.respond(403, "This request is not signed by Twilio, or has no valid token.\n")
                body = twilio.BUSY if full else twilio.twiml(self._stream_url(request), self._stream_tokens.issue(
                    query.get("CallSid", ""), query.get("From")))
                return self._page(connection, body, "text/xml; charset=utf-8")
            case "twilio", "/twilio":
                return connection.respond(503, "All lines are busy.\n") if full else None
        return connection.respond(404, "Not found.\n")

    def _page(self, connection: ServerConnection, body: str, content_type: str) -> Response:
        response = connection.respond(200, body)
        del response.headers["Content-Type"]
        response.headers["Content-Type"] = content_type
        response.headers["Cache-Control"] = "no-store"
        return response

    def _knows_token(self, query: Mapping[str, str]) -> bool:
        return self._token is None or hmac.compare_digest(self._token.encode(), query.get("token", "").encode())

    def _addressed_here(self, request: Request) -> bool:
        """A page can point its own name at 127.0.0.1 (DNS rebinding) and would then pass for our page. Only a token, or a
        host name that cannot be given away, tells the two apart."""
        if self._token is not None:
            return True
        try:
            hosts = [urlsplit(f"//{host}").hostname for host in request.headers.get_all("Host")]
        except ValueError:
            return False
        return len(hosts) == 1 and hosts[0] is not None and _is_loopback(hosts[0])

    @staticmethod
    def _same_origin(request: Request) -> bool:
        """Any web page could connect to a server on this computer. Only ours may; a client that is no browser sends no
        origin."""
        origins = request.headers.get_all("Origin")
        return not origins or [urlsplit(origin).netloc for origin in origins] == request.headers.get_all("Host")

    def _base(self, request: Request) -> str:
        return self._public_url or f"https://{(request.headers.get_all('Host') or ['localhost'])[0]}"

    def _from_twilio(self, request: Request, query: Mapping[str, str]) -> bool:
        if self._auth_token is None:
            return self._knows_token(query)
        signatures = request.headers.get_all("X-Twilio-Signature")
        return len(signatures) == 1 and twilio.signed_by_twilio(self._auth_token, self._base(request) + request.path,
                                                               signatures[0])

    def _stream_url(self, request: Request) -> str:
        return re.sub(r"^http", "ws", self._base(request)) + "/twilio"

    # ---- calls ----
    async def handle(self, socket: ServerConnection) -> None:
        if self._calls >= self._max_calls:                 # several handshakes may have passed answer() together
            await socket.close(_TRY_AGAIN_LATER, "all lines are busy")
            return
        self._calls += 1
        try:
            transport = await self._accept(socket)
            if transport is None:
                await socket.close(_NOT_ALLOWED, "this stream was not asked for")
                return
            try:
                await self._on_call(transport)
            finally:
                await transport.close()
        except Exception as failure:
            if isinstance(failure, EasyV2VError) and failure.code == "EASYV2V_E408":
                _log.info("a call ended before it had begun: %s", failure.message)       # most often the caller hung up
            else:
                _log.exception("a call ended with an error")
        finally:
            self._calls -= 1

    async def _accept(self, socket: ServerConnection) -> Transport | None:
        if self._mode == "twilio":
            return await twilio.accept(socket, self._stream_tokens)
        transport = browser.BrowserTransport(socket)
        return transport if await transport.configure() else None
