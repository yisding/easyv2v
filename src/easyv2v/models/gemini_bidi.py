"""gemini-live-1 over BidiGenerateContent."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol

from easyv2v.audio.pcm import rms
from easyv2v.errors import error
from easyv2v.models import gemini_bidi_wire as wire
from easyv2v.models.protocol import (
    AnswerWork,
    AnswerWorkBatch,
    AudioOut,
    Disconnected,
    GenerationEnded,
    GoingAway,
    ModelIdle,
    Notice,
    OpRejected,
    ReplaceInstructions,
    ResumeToken,
    Transcript,
    Usage,
    WorkCall,
    WorkWithdrawn,
)
from easyv2v.models.socket import SocketClosed, WireEngine, checked_key, open_websocket
from easyv2v.models.table import model_row

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.errors import EasyV2VError
    from easyv2v.models.capabilities import Capabilities, ModelRow
    from easyv2v.models.protocol import ModelEvent, ModelLink, ModelOp, SessionSetup, ToolDecl, WireTap
    from easyv2v.models.socket import Connector, JsonSocket

_log = logging.getLogger("easyv2v")
_HOST = "wss://generativelanguage.googleapis.com"
_KEY = "GEMINI_API_KEY"
_START_S = 10.0                                            # from opening the socket to the provider's confirmation
_PATH = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"


class GeminiLive:
    """Implements VoiceModel over Bidi. The key comes from `api_key` or GEMINI_API_KEY."""
    def __init__(self, model: str = "gemini-live-1", *, api_key: str | None = None, base_url: str | None = None,
                 connector: Connector | None = None) -> None:
        self._about = Descriptor(model, api_key, base_url, connector)

    @property
    def name(self) -> str:
        return self._about.name

    def row(self, *, thinking_level: str | None = None) -> ModelRow:
        return self._about.row(thinking_level)

    def check(self, setup: SessionSetup) -> None:
        self._about.check(setup, ("minimal", "low", "medium", "high"))

    async def connect(self, setup: SessionSetup, *, tap: WireTap, conn: int) -> ModelLink:
        self.check(setup)
        row = self.row(thinking_level=setup.thinking_level)
        link = await self._about.start(
            self._about.url(_PATH), {}, wire.setup_frame(setup, row), lambda sock: _BidiLink(sock, setup, row, tap, conn))
        if setup.seed:
            link.send(wire.seed_frame(setup.seed))
        return link


# ---- shared with the Live Interactions adapter (gemini_li.py) ------------------------------------------------

class Descriptor:
    """What both adapters know before a call: name, key, address, and how a connection starts."""
    def __init__(self, model: str, api_key: str | None, base_url: str | None, connector: Connector | None) -> None:
        self._model = model.removeprefix("gemini/").removeprefix("models/")
        self._api_key = api_key
        host = (base_url or _HOST).rstrip("/")
        self._base = "ws" + host.removeprefix("http") if host.startswith("http") else host
        self._connector = connector or open_websocket

    @property
    def name(self) -> str:
        return f"gemini/{self._model}"

    def row(self, thinking_level: str | None) -> ModelRow:
        return model_row("gemini", self._model, thinking_level=thinking_level)

    def url(self, path: str) -> str:
        return self._base + path

    def check(self, setup: SessionSetup, levels: Sequence[str]) -> None:
        caps = self.row(setup.thinking_level).capabilities
        for given, allowed, way in ((setup.input_format, caps.input_formats, "input"),
                                    (setup.output_format, caps.output_formats, "output")):
            if given not in allowed:
                raise error("E103", message=f"{self.name} does not take {given.encoding} at {given.rate} Hz as {way}",
                            fix="use " + " or ".join(f"{fmt.encoding} at {fmt.rate} Hz" for fmt in allowed))
        if setup.manual_turns:
            raise error("E103", message=f"manual turns are not offered for {self.name}", fix="remove manual_turns=True")
        if setup.thinking_level is not None and setup.thinking_level not in levels:
            raise error("E110", message=f"{self.name} has no thinking level {setup.thinking_level!r}",
                        fix=f"use one of {', '.join(levels)}")
        self._key()

    def _key(self) -> str:
        key = (self._api_key or os.environ.get(_KEY) or "").strip()
        if not key:
            found, instead = "", ""
            if os.environ.get("OPENAI_API_KEY"):
                found, instead = " (OPENAI_API_KEY found)", ", or model=\"openai/gpt-live-1.2\" for the key you have"
            raise error("E201", message=f"{self.name} needs {_KEY}, which is not set{found}",
                        fix=f"export {_KEY}, or pass api_key={instead}; `easyv2v demo` needs no key")
        return checked_key(key, _KEY)

    async def start(self, url: str, headers: Mapping[str, str], first: wire.Frame, build: Callable[[JsonSocket], Link]) -> Link:
        """Open the socket, send the first frame and wait for the provider's confirmation."""
        link: Link | None = None
        try:
            async with asyncio.timeout(_START_S):
                sock = await self._connector(url, {"x-goog-api-key": self._key(), **headers})
                link = build(sock)
                link.send(first)
                final = await asyncio.shield(link.started)
        except BaseException as failed:
            if link is not None:
                await link.abandon()
            if isinstance(failed, SocketClosed):           # the upgrade itself was refused, or never happened
                raise self._failed(failed.code in _REFUSED_HTTP, str(failed)) from failed
            if isinstance(failed, TimeoutError):
                raise error("E301", model=self.name, message=f"{self.name} did not confirm the session within {_START_S:g} s"
                            ) from failed
            if isinstance(failed, OSError):
                raise self._failed(False, str(failed)) from failed
            raise
        if final is not None:
            await link.abandon()
            raise self._failed(final.kind == "refused", final.reason)
        return link

    def _failed(self, refused: bool, reason: str) -> EasyV2VError:
        """E302 is final; E301 is worth another attempt."""
        what = "refused the session" if refused else "could not be reached"
        return error("E302" if refused else "E301", model=self.name, message=f"{self.name} {what}: {reason}")


_REFUSED_HTTP = frozenset(range(300, 500)) - {408, 425, 429}         # redirects are not followed


class Decoder(Protocol):
    """Turns the frames of one connection into events, in order. Holds what must be remembered between frames."""
    started: bool                                          # the provider confirmed the session
    going_away: bool                                       # the provider announced that it will close
    replies: list[wire.Frame]                              # what must be answered at once, whatever the session does
    def read(self, frame: Mapping[str, Any], events: list[ModelEvent]) -> None: ...


class Link(ABC):
    """One connection. A pump decodes frames as they arrive, so close() works even when nobody reads events().
    It keeps no timers and holds no operation back."""
    _fatal: ClassVar[frozenset[int]] = frozenset()         # close codes that the same request would meet again
    _resumable_1007: ClassVar[bool] = True                 # False: after a close with 1007 only a new session helps

    def __init__(self, sock: JsonSocket, setup: SessionSetup, row: ModelRow, tap: WireTap, decoder: Decoder) -> None:
        self._setup, self._row = setup, row
        self._decoder = decoder
        self._tap: WireTap | None = tap
        self._closing = False
        self._unwritten: deque[str | None] = deque()       # the op of each queued control frame
        self._last_op: str | None = None                   # the op of the control frame written last; None: a frame of ours
        self._events: asyncio.Queue[ModelEvent] = asyncio.Queue()
        self._over = False                                 # events() has yielded Disconnected
        self.started: asyncio.Future[Disconnected | None] = asyncio.get_running_loop().create_future()   # None: confirmed
        self._engine = WireEngine(sock, tap=self._on_wire)
        self._pump = asyncio.create_task(self._run(), name="link:pump")

    @property
    def capabilities(self) -> Capabilities:
        return self._row.capabilities

    async def events(self) -> AsyncIterator[ModelEvent]:
        while not self._over:
            event = await self._events.get()
            self._over = isinstance(event, Disconnected)
            yield event

    def push_audio(self, frame: bytes) -> None:
        if frame and not self._closing:
            self._engine.send_audio(self._audio(frame), max(1, self._setup.input_format.ms_for(len(frame))))

    def submit(self, op: ModelOp) -> None:
        frames = self._encode(op)                          # E402 comes before anything is queued
        if self._closing:
            return                                         # nothing may follow the goodbye
        for frame in frames:
            self.send(frame, op.op_id)

    def send(self, frame: Mapping[str, Any], op_id: str | None = None) -> None:
        if self._engine.closed is None:
            self._unwritten.append(op_id)
            self._engine.send_control(frame)

    async def close(self, *, timeout_s: float = 15.0) -> None:
        self._closing = True
        try:
            async with asyncio.timeout(timeout_s):
                await self._goodbye(max(timeout_s - 1.0, timeout_s / 2))
                await self._engine.close()
                await asyncio.wait({self._pump})
        except TimeoutError:                               # the engine has ended its tasks, so the pump ends too
            pass

    async def abandon(self) -> None:
        """End a connection that never became a session."""
        self._closing = True
        await self._engine.close()
        await asyncio.wait({self._pump})

    # ---- what the two wires do differently ----
    @abstractmethod
    def _audio(self, pcm: bytes) -> wire.Frame: ...

    @abstractmethod
    def _is_audio(self, frame: Mapping[str, Any]) -> bool: ...

    @abstractmethod
    def _encode(self, op: ModelOp) -> Sequence[wire.Frame]: ...

    async def _goodbye(self, timeout_s: float) -> None:
        """What must be said before the socket is closed."""

    # ---- inside ----
    def _on_wire(self, direction: Literal["out", "in"], frame: Mapping[str, Any]) -> None:
        if direction == "out" and self._unwritten and not self._is_audio(frame):
            self._last_op = self._unwritten.popleft()
        if self._tap is not None:
            try:
                self._tap(direction, frame)
            except Exception:                              # tracing must not end a call, nor the bookkeeping above
                _log.exception("the wire tap failed and is off for this connection")
                self._tap = None

    async def _run(self) -> None:
        final: Disconnected | None = None
        async for frame in self._engine.frames():
            events: list[ModelEvent] = []
            try:
                self._decoder.read(frame, events)
            except Exception as why:                       # the journal has the frame; what was readable is kept
                _log.warning("skipped a malformed frame: %s: %s", type(why).__name__, why)
            for reply in self._decoder.replies:
                self.send(reply)
            self._decoder.replies.clear()
            final = next((event for event in events if isinstance(event, Disconnected)), None)
            for event in events:
                if event is final:
                    break
                self._events.put_nowait(event)
            if final is not None:
                break
            if self._decoder.started and not self.started.done():
                self.started.set_result(None)
        if final is None:
            final = self._ended(self._engine.closed or SocketClosed(None, "the connection ended"))
        self._events.put_nowait(final)
        if not self.started.done():
            self.started.set_result(final)
        await self._engine.close()

    def _ended(self, closed: SocketClosed) -> Disconnected:
        """What a close code means for the session."""
        code, reason = closed.code, closed.reason or f"the connection was closed ({closed.code})"
        if self._closing:
            return Disconnected("closed", "closed by this side", "never")
        if self._decoder.going_away and code in (1000, 1001, 1008):
            return Disconnected("expired", reason, "now")
        if code == 1008 and "inactivity" in reason.lower():
            return Disconnected("inactive", reason, "now")
        if code == 1000:
            return Disconnected("closed", reason, "never")
        if code == 1007 and self._decoder.started:         # one of our messages broke it, most likely the last
            return Disconnected("transient", reason, "now", last_op_id=self._last_op, resumable=self._resumable_1007)
        if code == 1007 or code in self._fatal:
            return Disconnected("refused", reason, "never")
        return Disconnected("transient", reason, "backoff" if code in (1011, 1013) else "now")


def audio_out(data: str, fmt: AudioFormat, generation: str | None = None) -> AudioOut:
    pcm = base64.b64decode(data, validate=True)
    return AudioOut(pcm, len(pcm) // fmt.sample_width, rms(pcm, fmt), generation)


# ---- Bidi ------------------------------------------------------------------------------------------------------

class _BidiLink(Link):
    _fatal = frozenset({1008})

    def __init__(self, sock: JsonSocket, setup: SessionSetup, row: ModelRow, tap: WireTap, conn: int) -> None:
        self._turns = _BidiDecoder(setup, conn, repair=setup.repair_tool_names)
        super().__init__(sock, setup, row, tap, self._turns)

    def _audio(self, pcm: bytes) -> wire.Frame:
        return wire.audio_frame(pcm, self._setup.input_format.rate)

    def _is_audio(self, frame: Mapping[str, Any]) -> bool:
        return "audio" in frame.get("realtimeInput", ())

    def _encode(self, op: ModelOp) -> Sequence[wire.Frame]:
        if isinstance(op, AnswerWork | AnswerWorkBatch) and (owed := self._owed(op)) is not op:
            if owed is None:
                return ()
            op = owed
        frame = wire.op_frame(op, blocking=self.capabilities.blocking_tools, names=self._turns.calls)
        if isinstance(op, ReplaceInstructions) and op.tools is not None:
            self._turns.declare(op.tools)
        return (frame,)

    def _owed(self, op: AnswerWork | AnswerWorkBatch) -> AnswerWork | AnswerWorkBatch | None:
        """The op without the answers to calls that the provider took back. A response to a cancelled id is never sent,
        also when the withdrawal has reached this link and not yet its reader; the session is told with OpRejected."""
        answers = op.answers if isinstance(op, AnswerWorkBatch) else (op,)
        kept = tuple(answer for answer in answers if answer.work_id not in self._turns.withdrawn)
        if len(kept) == len(answers):
            return op
        for answer in answers:
            if answer not in kept and (kept or answer is answers[0]):     # nothing kept: once, for the op as a whole
                self._events.put_nowait(OpRejected(answer.op_id if kept else op.op_id, "work_withdrawn",
                                                   f"the provider withdrew call {answer.work_id}"))
        return AnswerWorkBatch(op.op_id, kept) if kept else None


class _BidiDecoder:
    def __init__(self, setup: SessionSetup, conn: int, *, repair: bool) -> None:
        self.started = self.going_away = False
        self.replies: list[wire.Frame] = []
        self.calls: dict[str, str] = {}                    # every call id so far -> the clean name of its function
        self.withdrawn: set[str] = set()                   # call ids that the provider took back
        self._format, self._conn, self._repair = setup.output_format, conn, repair
        self._declared: tuple[str, ...] = ()               # the tools in force
        self._known = {wire.DELEGATE}                      # every tool this connection has ever been told about
        self.declare(setup.tools)
        self._idle = True
        self._count = 0
        self._generation: str | None = None                # the open one
        self._previous: str | None = None                  # the newest one that ended
        self._cut = False                                  # it was interrupted, and its server turn is not over
        self._playing: str | None = None                   # it is complete, and its server turn is not over
        self._late = ""                                    # text that came since: the end of _playing, or a new beginning

    def declare(self, tools: Sequence[ToolDecl]) -> None:
        self._declared = tuple(tool.name for tool in tools)
        self._known.update(self._declared)

    def read(self, frame: Mapping[str, Any], events: list[ModelEvent]) -> None:
        message = wire.camel(frame)
        if "setupComplete" in message:
            self.started = True
        content, call = message.get("serverContent"), message.get("toolCall")
        if call or isinstance(content, Mapping) and "modelTurn" in content:
            self._busy(events)                             # before everything else that the frame carries
        if usage := message.get("usageMetadata"):
            events.append(Usage(wire.usage_totals(usage)))
        if "sessionResumptionUpdate" in message:
            update = message["sessionResumptionUpdate"]
            events.append(ResumeToken((update.get("newHandle") or None) if update.get("resumable") else None))
        if "goAway" in message:
            self.going_away = True
            events.append(GoingAway(wire.seconds(message["goAway"].get("timeLeft")), "go_away"))
        if content:
            self._content(content, events)
        if call:
            self._words_of_the_last(events)
            self._calls(call.get("functionCalls") or [], events)
        if "toolCallCancellation" in message:
            ids = tuple(str(id) for id in (message["toolCallCancellation"] or {}).get("ids") or ())
            self.withdrawn.update(ids)
            events.append(WorkWithdrawn(ids))

    def _content(self, content: Mapping[str, Any], events: list[ModelEvent]) -> None:
        """Fields can share a frame. Audio and text come before the ends, because they belong to what is ending."""
        for name, interim in (("interimInputTranscription", True), ("inputTranscription", False)):
            if name in content and ((text := content[name].get("text") or "") or interim):
                events.append(Transcript("caller", text, replace_tail=interim))
        if "modelTurn" in content:
            for part in content["modelTurn"].get("parts") or []:
                blob = part.get("inlineData") or {}
                if blob.get("data") and str(blob.get("mimeType", "audio/")).startswith("audio/"):
                    self._audio(audio_out(blob["data"], self._format), events)
        if text := (content.get("outputTranscription") or {}).get("text"):
            if self._generation is None and self._playing is not None:
                self._late += text                         # whose words these are shows in what follows
            else:
                # Between `interrupted` and the end of that turn a fragment without audio is a late one of the cut speech.
                late = self._generation is None and self._cut
                events.append(Transcript("assistant", text, generation=self._previous if late else self._open()))
        if content.get("generationComplete") and self._generation is not None:
            self._end("complete", events)
        if content.get("interrupted"):
            if self._generation is not None:
                self._end("interrupted", events)
            elif self._playing is not None:
                self._words_of_the_last(events)
                # All of its audio had arrived, but the caller was still hearing it. Reported once, and not after
                # turnComplete, which the server sends when the audio would have been played.
                events.append(GenerationEnded(self._playing, "interrupted"))
                self._playing = None
            self._cut = True
        if content.get("turnComplete"):
            self._words_of_the_last(events)
            if self._generation is not None:
                self._end("complete", events)
            self._cut, self._playing = False, None
        idle = wire.idle_status(content)
        # The status counts at turnComplete. Without it, it is news only between generations: never idle inside one.
        if idle is not None and (content.get("turnComplete") or idle != self._idle and self._generation is None):
            self._idle = idle
            events.append(ModelIdle(idle))

    def _audio(self, audio: AudioOut, events: list[ModelEvent]) -> None:
        if self._generation is None and len(audio.pcm) <= 4 and not any(audio.pcm):
            return                                         # a leading chunk with nothing in it
        generation, late = self._open(), self._late
        if late:                                           # the audio came first after it: a new speech has begun
            self._late = ""
            events.append(Transcript("assistant", late, generation=generation))
        events.append(AudioOut(audio.pcm, audio.samples, audio.rms, generation))

    def _words_of_the_last(self, events: list[ModelEvent]) -> None:
        """No audio followed the text, so it is the late end of the generation that was complete before it."""
        if self._late:
            events.append(Transcript("assistant", self._late, generation=self._playing))
            self._late = ""

    def _open(self) -> str:
        """The open generation. Ids sort in the order they were given out."""
        if self._generation is None:
            self._count += 1
            self._generation = f"g{self._conn}.{self._count:05}"
        return self._generation

    def _end(self, reason: Literal["complete", "interrupted"], events: list[ModelEvent]) -> None:
        assert self._generation is not None
        events.append(GenerationEnded(self._generation, reason))
        self._playing = self._generation if reason == "complete" else None
        self._previous, self._generation, self._cut = self._generation, None, reason == "interrupted"

    def _busy(self, events: list[ModelEvent]) -> None:
        if self._idle:
            self._idle = False
            events.append(ModelIdle(False))

    def _calls(self, calls: Sequence[Mapping[str, Any]], events: list[ModelEvent]) -> None:
        fresh: list[tuple[str, str, Mapping[str, Any]]] = []
        for call in calls:
            work_id, given = str(call.get("id") or ""), str(call.get("name") or "")
            if not work_id or work_id in self.calls:       # nothing can answer a call without an id
                continue
            name: str | None = given if given in self._known else None
            if name is None and self._repair and (name := wire.repaired(given, self._known)):
                events.append(Notice("tool_name_repaired", f"{given} -> {name}"))
            if name is None:                               # a name the provider did not get from us: say so at once
                self.calls[work_id] = wire.without_prefix(given)
                tools = ", ".join(self._declared) or "none"
                self.replies.append(wire.tool_response([(work_id, self.calls[work_id], {
                    "status": "not_done", "reason": f"There is no tool named {given}. The tools are: {tools}."})]))
                events.append(Notice("unknown_tool", given))
                continue
            self.calls[work_id] = name
            fresh.append((work_id, name, call.get("args") or {}))
        ids = [work_id for work_id, _, _ in fresh]
        events.extend(work_call(work_id, name, args, ids) for work_id, name, args in fresh)


def work_call(work_id: str, name: str, arguments: object, frame: Sequence[str]) -> WorkCall:
    """`frame`: the ids that came together. Arguments that are no object count as none: a call that is not reported is
    never answered, and the model would wait for it."""
    arguments = arguments if isinstance(arguments, Mapping) else {}
    request = arguments.get("request") if name == wire.DELEGATE else None
    return WorkCall(work_id, "handoff" if name == wire.DELEGATE else "tool", name, arguments,
                    request if isinstance(request, str) else None, siblings=tuple(id for id in frame if id != work_id))
