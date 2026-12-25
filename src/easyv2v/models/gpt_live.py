"""GPT-Live over its WebSocket."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from easyv2v import _clock
from easyv2v.errors import EasyV2VError, error
from easyv2v.models import gpt_live_wire as wire
from easyv2v.models.protocol import Disconnected, GoingAway, ModelEvent, ModelOp, Notice, OpAcked, OpRejected, WorkCall
from easyv2v.models.socket import SocketClosed, WireEngine, checked_key, open_websocket
from easyv2v.models.table import model_row

if TYPE_CHECKING:
    from easyv2v.models.capabilities import Capabilities, ModelRow
    from easyv2v.models.protocol import ModelLink, SessionSetup, WireTap
    from easyv2v.models.socket import Connector

_log = logging.getLogger("easyv2v")
_PROVIDER = "openai"
_KEY = "OPENAI_API_KEY"
_OTHER_KEYS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
_BASE_URL = "wss://api.openai.com/v1"
_PATH = "/live/sessions"
_START_TIMEOUT_S = 12.0
_EAGERNESS = ("low", "medium", "high")
_RETRY_STATUS = (408, 425, 429)                            # of a refused upgrade; the others below 500, and redirects, stay refused


class GPTLive:
    """Implements VoiceModel for GPT-Live. The key comes from `api_key` or OPENAI_API_KEY.

    `base_url` is the API root, such as "wss://api.openai.com/v1"; "/live/sessions" is added."""
    def __init__(self, model: str = "gpt-live-1.2", *, api_key: str | None = None, base_url: str | None = None,
                 connector: Connector | None = None) -> None:
        self._model = model.removeprefix(f"{_PROVIDER}/")
        self._api_key = api_key
        root = (base_url or _BASE_URL).rstrip("/").removesuffix(_PATH)
        self._url = ("ws" + root.removeprefix("http") if root.startswith("http") else root) + _PATH
        self._connector: Connector = connector or open_websocket

    @property
    def name(self) -> str:
        return f"{_PROVIDER}/{self._model}"

    def row(self, *, thinking_level: str | None = None) -> ModelRow:
        return model_row(_PROVIDER, self._model, thinking_level=thinking_level)

    def check(self, setup: SessionSetup) -> None:
        """Everything that can be known to fail before a connection is opened. Raises E103, E110 or E201."""
        self._key()
        caps = self.row().capabilities
        for fmt, accepted in ((setup.input_format, caps.input_formats), (setup.output_format, caps.output_formats)):
            if fmt not in accepted:
                raise error("E103", message=f"{self.name} does not take {fmt.encoding} at {fmt.rate} Hz",
                            fix="use pcm16 at 24000 or 16000 Hz, or mulaw or alaw at 8000 Hz")
        if setup.input_format != setup.output_format:
            raise error("E103", message=f"{self.name} uses one audio format in both directions, not "
                        f"{setup.input_format} in and {setup.output_format} out", fix="give both the same format")
        sent = wire.encode_start(setup)["session"]
        if not isinstance(sent["audio"], Mapping) or sent["audio"].get("format") != wire.encode_format(setup.input_format):
            raise error("E103", message="the raw provider options change audio.format",
                        fix="remove it: the format is negotiated with the transport")
        limits = caps.ack_delay_range_ms
        if setup.ack_delay_ms is not None and limits and not limits[0] <= setup.ack_delay_ms <= limits[1]:
            raise error("E103", message=f"ack_delay_ms={setup.ack_delay_ms} is outside what {self.name} accepts",
                        fix=f"use {limits[0]} to {limits[1]}")
        if setup.eagerness is not None and setup.eagerness not in _EAGERNESS:
            raise error("E103", message=f"eagerness={setup.eagerness!r} is not accepted by {self.name}",
                        fix=f"use one of {', '.join(_EAGERNESS)}")
        if caps.seed_max_messages is not None and len(setup.seed) > caps.seed_max_messages:
            raise error("E103", message=f"the seed has {len(setup.seed)} messages; {self.name} takes "
                        f"{caps.seed_max_messages}", fix="keep the newest ones")
        if setup.manual_turns:
            raise error("E103", message=f"{self.name} has no manual turn control", fix="remove manual_turns")
        if setup.thinking_level is not None:
            raise error("E110", message=f"{self.name} has no thinking level", fix="remove thinking_level from behaviour=")

    async def connect(self, setup: SessionSetup, *, tap: WireTap, conn: int) -> ModelLink:
        """Open the socket, send `session.start` and wait for `session.started`; 12 s for all of it (E301)."""
        self.check(setup)
        engine: WireEngine | None = None
        try:
            async with asyncio.timeout(_START_TIMEOUT_S):
                sock = await self._connector(self._url, {"Authorization": f"Bearer {self._key()}"})
                engine = WireEngine(sock, tap=tap)
                engine.send_control(wire.encode_start(setup))
                frames = engine.frames()
                early: list[Mapping[str, Any]] = []
                async for frame in frames:
                    if frame.get("type") == "session.started":
                        link = _GPTLiveLink(engine, frames, setup, self.row().capabilities, conn, frame, early)
                        engine = None                      # the link closes it from here on
                        return link
                    if (failure := wire.start_failure(frame)) is not None:
                        raise failure
                    early.append(frame)
                raise _lost(engine.closed)
        except TimeoutError as late:
            raise error("E301", message=f"{self.name} did not confirm the session within {_START_TIMEOUT_S:.0f} s") from late
        except SocketClosed as closed:
            raise _lost(closed) from closed
        except OSError as failed:                          # from a connector that does not wrap its errors
            raise _lost(SocketClosed(None, f"{type(failed).__name__}: {failed}")) from failed
        finally:
            if engine is not None:
                await engine.close()

    def _key(self) -> str:
        key = (self._api_key or os.environ.get(_KEY) or "").strip()
        if key:
            return checked_key(key, _KEY)
        others = [name for name in _OTHER_KEYS if os.environ.get(name)]
        found = f" ({' and '.join(others)} found, but that key is for another provider)" if others else ""
        raise error("E201", missing=_KEY, message=f"{self.name} needs {_KEY}, which is not set{found}",
                    fix=f"export {_KEY}, or pass GPTLive(api_key=...)" + (", or name a model of that provider in model="
                                                                          if others else "")
                    + "; `easyv2v demo` needs no key")


def _lost(closed: SocketClosed | None) -> EasyV2VError:
    """The connection that never became a session. E301 is worth another attempt, E302 is not."""
    code, reason = (closed.code, closed.reason) if closed is not None else (None, "")
    refused = any(fatal in reason for fatal in wire.FATAL) or (
        code is not None and 300 <= code < 500 and code not in _RETRY_STATUS)
    about = f"{code or 'no connection'}{f': {reason}' if reason else ''}"
    if refused:
        return error("E302", status=code, message=f"GPT-Live refused the connection ({about})")
    return error("E301", status=code, message=f"the connection to GPT-Live was not established ({about})")


class _GPTLiveLink:
    """Implements ModelLink. A task of its own decodes frames, so close() sees `session.closed` without a consumer."""
    def __init__(self, engine: WireEngine, frames: AsyncIterator[Mapping[str, Any]], setup: SessionSetup,
                 capabilities: Capabilities, conn: int, started: Mapping[str, Any],
                 early: Sequence[Mapping[str, Any]]) -> None:
        self._engine = engine
        self._fmt = setup.output_format
        self._input = setup.input_format
        self._capabilities = capabilities
        self._events: asyncio.Queue[ModelEvent] = asyncio.Queue()
        self._waiting: dict[str, str] = {}                 # op id -> the event type that acks it, in the order sent
        self._work_ids: set[str] = set()
        self._skipped: set[str] = set()                    # what was reported once and is skipped since
        self._fatal: str | None = None                     # an account-level error: a drop after it is not worth a retry
        self._closing = False
        self._over = False                                 # Disconnected was reported
        self._ended = False                                # ... and handed to the consumer
        expires = wire.expires_at(started)
        if expires is not None:
            self._events.put_nowait(GoingAway(max(0.0, expires - _clock.wall()), "expires"))
        for frame in early:
            self._take(frame)
        self._pump = asyncio.create_task(self._read(frames), name=f"gpt-live:{conn}")

    @property
    def capabilities(self) -> Capabilities:
        return self._capabilities

    async def events(self) -> AsyncIterator[ModelEvent]:
        while not self._ended:                             # a second call after the end ends at once
            event = await self._events.get()
            self._ended = isinstance(event, Disconnected)
            yield event

    def push_audio(self, frame: bytes) -> None:
        if frame and not self._closing and not self._over:
            self._engine.send_audio(wire.encode_audio(frame), self._input.ms_for(len(frame)))

    def submit(self, op: ModelOp) -> None:
        message = wire.encode_op(op)                       # E402 before anything is queued
        if self._closing or self._over:
            return                                         # the provider refuses every command after a close
        self._waiting[op.op_id] = wire.ack_type(message)
        self._engine.send_control(message)

    async def close(self, *, timeout_s: float = 15.0) -> None:
        """No more audio, then `session.close`; read until `session.closed`, whose usage is final; close the socket."""
        try:
            if not self._closing:
                self._closing = True
                # In the audio lane, where it is written after the ops and the audio that wait: on the control lane it
                # would overtake that audio, and the provider refuses every command after a close. Nothing can push it
                # out of the lane, because no audio is queued from here on.
                self._engine.send_audio(wire.encode_close(), 0)
            await asyncio.wait({self._pump}, timeout=timeout_s)
        finally:
            if not self._pump.done():
                await self._engine.close()                 # ends the stream, so the reader reports Disconnected
                await asyncio.wait({self._pump})

    # ---- reading ----
    async def _read(self, frames: AsyncIterator[Mapping[str, Any]]) -> None:
        try:
            async for frame in frames:
                self._take(frame)
                if self._over:
                    break
        finally:
            if not self._over:
                self._report(self._unconfirmed())
            await self._engine.close()

    def _take(self, frame: Mapping[str, Any]) -> None:
        try:
            events = wire.decode(frame, self._fmt, self._waiting)
        except wire.Unreadable as why:
            self._skip(str(why))
            return
        except Exception as why:                           # a field of the wrong type: never the end of the reader
            kind = frame.get("type") if isinstance(frame, Mapping) else type(frame).__name__
            self._skip(f"a malformed {kind} ({type(why).__name__})")
            return
        for event in events:
            self._report(event)

    def _report(self, event: ModelEvent) -> None:
        if self._over:
            return
        if isinstance(event, OpAcked | OpRejected) and event.op_id is not None:
            self._waiting.pop(event.op_id, None)
        elif isinstance(event, WorkCall):
            if event.work_id in self._work_ids:
                return
            self._work_ids.add(event.work_id)
        if isinstance(event, Notice | OpRejected) and event.code in wire.FATAL:
            self._fatal = f"{event.code}: {event.message}"
        self._over = isinstance(event, Disconnected)
        self._events.put_nowait(event)

    def _skip(self, why: str) -> None:
        if why not in self._skipped:
            self._skipped.add(why)
            _log.warning("GPT-Live: skipped %s", why)
            self._report(Notice(None, f"skipped: {why}"))

    def _unconfirmed(self) -> Disconnected:
        """The socket ended without `session.closed`: the final usage is not known."""
        closed = self._engine.closed
        reason = str(closed) if closed is not None else "the connection ended"
        if self._closing:
            return Disconnected("closed", f"closed by us, not confirmed by the provider ({reason})", "never")
        if self._fatal is not None:
            return Disconnected("refused", self._fatal, "never")
        return Disconnected("transient", reason, "backoff")
