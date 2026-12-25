"""gemini-live-duplex-1 over Live Interactions, with its pure wire functions."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from easyv2v.models import gemini_bidi_wire as wire
from easyv2v.models.gemini_bidi import Descriptor, Link, audio_out, work_call
from easyv2v.models.protocol import (
    AnswerWork,
    AnswerWorkBatch,
    Disconnected,
    GoingAway,
    Notice,
    OpRejected,
    ReplaceTools,
    ResumeToken,
    Transcript,
    Usage,
)

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import ModelEvent, ModelLink, ModelOp, SessionSetup, ToolDecl, WireTap
    from easyv2v.models.socket import Connector, JsonSocket

_PATH = "/v1beta/interactions/live"
_REVISION = {"api-revision": "2026-05-20"}


class GeminiDuplex:
    """Implements VoiceModel over Live Interactions. The key comes from `api_key` or GEMINI_API_KEY."""
    def __init__(self, model: str = "gemini-live-duplex-1", *, api_key: str | None = None, base_url: str | None = None,
                 connector: Connector | None = None) -> None:
        self._about = Descriptor(model, api_key, base_url, connector)

    @property
    def name(self) -> str:
        return self._about.name

    def row(self, *, thinking_level: str | None = None) -> ModelRow:
        return self._about.row(thinking_level)

    def check(self, setup: SessionSetup) -> None:
        self._about.check(setup, ("low", "medium", "high"))

    async def connect(self, setup: SessionSetup, *, tap: WireTap, conn: int) -> ModelLink:
        self.check(setup)
        row = self.row(thinking_level=setup.thinking_level)
        first = create_event(setup) if setup.resume_token is None else connect_event(setup.resume_token)
        return await self._about.start(self._about.url(_PATH), _REVISION, first,
                                       lambda sock: _DuplexLink(sock, setup, row, tap, _DuplexDecoder(setup)))


# ---- client events (pure) ----------------------------------------------------------------------------------

def create_event(setup: SessionSetup) -> wire.Frame:
    generation: wire.Frame = {}
    if setup.thinking_level is not None:
        generation["thinking_level"] = setup.thinking_level.lower()
    if setup.voice is not None:
        generation["speech_config"] = [{"voice": setup.voice, "language": _language(setup.language)}]  # always an array
    event: wire.Frame = {"event_type": "interaction.create", "model": f"models/{setup.model.removeprefix('models/')}",
                         "store": False, "system_instruction": setup.instructions}
    if setup.tools:
        event["tools"] = _tools(setup.tools)
    if setup.seed:
        event["input"] = [{"type": "model_output" if turn.role == "assistant" else "user_input",
                           "content": [{"type": "text", "text": turn.text}]} for turn in setup.seed]
        event["input_mode"] = "silent"
    if generation:
        event["generation_config"] = generation
    return wire.merged(event, setup.extra)


def _language(code: str | None) -> str:
    """The language sent with a voice. `provider_options` can replace the whole speech_config."""
    return "en-US" if code in (None, "en") else code


def connect_event(interaction_id: str) -> wire.Frame:
    return {"event_type": "interaction.connect", "id": interaction_id}


def audio_event(pcm: bytes) -> wire.Frame:
    return {"event_type": "input.audio.append", "data": base64.b64encode(pcm).decode()}


def op_events(op: ModelOp, names: Mapping[str, str]) -> list[wire.Frame]:
    """The events of an operation: one, or one per answer of a batch, which this wire cannot put into one."""
    if isinstance(op, ReplaceTools):
        return [{"event_type": "interaction.update", "tools": _tools(op.tools)}]
    if isinstance(op, AnswerWork | AnswerWorkBatch):
        return [{"event_type": "function_result", "call_id": answer.work_id, "name": wire.answer_name(answer, names),
                 "is_error": answer.is_error, "result": dict(wire.result_object(answer))}
                for answer in (op.answers if isinstance(op, AnswerWorkBatch) else (op,))]
    raise wire.unsupported(op)


def _tools(tools: Sequence[ToolDecl]) -> list[wire.Frame]:
    return [{"type": "function", "name": tool.name, "description": wire.describe(tool),
             "parameters": dict(tool.parameters)} for tool in tools]


# ---- server events --------------------------------------------------------------------------------------------

_REFUSED = frozenset({"INVALID_ARGUMENT", "UNAUTHENTICATED", "PERMISSION_DENIED", "NOT_FOUND", "FAILED_PRECONDITION",
                      "3", "5", "7", "9", "16", "400", "401", "403", "404"})
_QUOTA = frozenset({"RATE_LIMIT_EXCEEDED", "QUOTA_EXCEEDED", "TOO_MANY_REQUESTS", "RESOURCE_EXHAUSTED", "8", "429"})


class _DuplexDecoder:
    def __init__(self, setup: SessionSetup) -> None:
        self.started = self.going_away = False
        self.replies: list[wire.Frame] = []                # never used: an unknown tool is refused by the gateway
        self.calls: dict[str, str] = {}                    # every call id so far -> its function
        self.unconfirmed: dict[str, str] = {}              # "update" or "answer" -> the newest op of that kind
        self._format = setup.output_format
        self._speakers: dict[str, str] = {}                # transcript id -> its source
        self._speaker: str | None = None                   # of the transcript that started last

    def read(self, frame: Mapping[str, Any], events: list[ModelEvent]) -> None:
        batch = frame.get("events")
        members = [event for event in (batch if isinstance(batch, list) else [frame]) if isinstance(event, Mapping)]
        together = list(dict.fromkeys(str(event["call_id"]) for event in members
                                      if event.get("event_type") == "function_call" and event.get("call_id")
                                      and event["call_id"] not in self.calls))
        broken: Exception | None = None
        for event in members:
            try:
                self._event(str(event.get("event_type")), event, together, events)
            except Exception as why:                       # the others of the batch still count
                broken = why
        if broken is not None:
            raise broken

    def _event(self, kind: str, event: Mapping[str, Any], together: Sequence[str], events: list[ModelEvent]) -> None:
        if kind == "output.audio.append":
            events.append(audio_out(event["data"], self._format))
        elif kind.startswith("output.transcript."):
            self._transcript(kind, event, events)
        elif kind == "function_call":
            self._call(event, together, events)
        elif kind == "interaction.created":
            self.started = True
            if id := event.get("interaction_id") or event.get("id"):
                events.append(ResumeToken(str(id)))
        elif kind == "interaction.connected":
            self.started = True
        elif kind == "interaction.requires_reconnection":
            self.going_away = True
            events.append(GoingAway(0.0, "requires_reconnection"))
        elif kind == "error":
            self._error(event, events)
        elif kind in ("interaction.status_update", "interaction.completed", "interaction.cancelled", "interaction.canceled"):
            if usage := event.get("usage"):
                events.append(Usage(wire.usage_totals(usage)))
            if kind != "interaction.status_update":
                events.append(Disconnected("closed", kind, "never", usage_confirmed=bool(usage)))
            elif str(event.get("status")).lower() == "failed":
                events.append(Disconnected("transient", "the interaction failed", "backoff"))

    def _transcript(self, kind: str, event: Mapping[str, Any], events: list[ModelEvent]) -> None:
        id = str(event.get("transcript_id"))
        if kind.endswith(".start"):
            self._speaker = self._speakers[id] = str(event.get("source")).lower()
        elif kind.endswith(".stop"):
            self._speakers.pop(id, None)
        elif kind.endswith(".delta"):
            speaker = self._speakers.get(id, self._speaker)
            interim = str(event.get("transcription_type")).lower() == "interim"
            text = event.get("text") or ""
            if speaker is not None and (text or interim):  # with no known speaker it is nobody's words
                events.append(Transcript("caller" if speaker == "user" else "assistant", text, replace_tail=interim))

    def _call(self, event: Mapping[str, Any], together: Sequence[str], events: list[ModelEvent]) -> None:
        work_id, name = str(event["call_id"]), str(event["name"])
        if work_id in self.calls:
            return
        arguments = event.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = None
        self.calls[work_id] = name
        events.append(work_call(work_id, name, arguments, together))

    def _error(self, event: Mapping[str, Any], events: list[ModelEvent]) -> None:
        """The documents give no list of codes: a string, an integer and a separate `status` have all been seen."""
        about = event.get("error")
        if not isinstance(about, Mapping):                 # a flat event, or `error` is the message itself
            about = {**event, "message": event.get("message") or (about if isinstance(about, str) else "")}
        given = [str(value) for value in (about.get("code"), about.get("status")) if value is not None]
        codes = {value.upper() for value in given}
        code, message = given[0] if given else None, str(about.get("message") or "")
        if codes & _QUOTA:
            events.append(Disconnected("transient", f"{code}: {message}", "backoff"))
        elif not self.started:
            refused = bool(codes & _REFUSED)
            events.append(Disconnected("refused" if refused else "transient", f"{code}: {message}",
                                       "never" if refused else "now"))
        else:                                              # one request was refused; the session goes on
            text = message.lower()
            answer = any(word in text for word in ("function_result", "function result", "function_call", "call_id"))
            kind = "answer" if answer else "update" if "update" in text or "tool" in text else ""
            op_id = self.unconfirmed.pop(kind, None)
            events.append(Notice(code, message) if op_id is None else OpRejected(op_id, code, message))


class _DuplexLink(Link):
    _fatal = frozenset({1008, 1002, 1003, 1009, 1010})
    _resumable_1007 = False

    def __init__(self, sock: JsonSocket, setup: SessionSetup, row: ModelRow, tap: WireTap, decoder: _DuplexDecoder) -> None:
        self._heard = decoder
        super().__init__(sock, setup, row, tap, decoder)

    def _audio(self, pcm: bytes) -> wire.Frame:
        return audio_event(pcm)

    def _is_audio(self, frame: Mapping[str, Any]) -> bool:
        return frame.get("event_type") == "input.audio.append"

    def _encode(self, op: ModelOp) -> Sequence[wire.Frame]:
        frames = op_events(op, self._heard.calls)
        self._heard.unconfirmed["update" if isinstance(op, ReplaceTools) else "answer"] = op.op_id
        return frames

    async def _goodbye(self, timeout_s: float) -> None:
        """Silence is billed until the interaction is completed, so always complete it."""
        if self._engine.closed is None:
            self.send({"event_type": "interaction.complete"})
            await asyncio.wait({self._pump}, timeout=timeout_s)
