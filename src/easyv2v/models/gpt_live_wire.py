"""Pure encoding of model operations and decoding of server events for GPT-Live."""

from __future__ import annotations

import base64
import binascii
import math
from collections.abc import Container, Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

from easyv2v.audio import pcm as audio
from easyv2v.errors import EasyV2VError, error
from easyv2v.models.protocol import (
    AnswerWork,
    AppendFact,
    AppendRule,
    AudioOut,
    ContextUsage,
    Disconnected,
    ModelEvent,
    ModelOp,
    Notice,
    OpAcked,
    OpRejected,
    RequestSpeech,
    SessionSetup,
    Transcript,
    Usage,
    WorkCall,
)

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat

START_ID, CLOSE_ID = "op_0", "op_close"                    # event ids of our own two messages; the session's ops count from 1
RULE, FACT, SPEECH = "session.instructions", "session.thinking", "session.commentary"
# Codes after which the same request can only fail again.
FATAL = frozenset({"insufficient_quota", "credit_balance_exhausted", "billing_hard_limit_reached", "invalid_api_key",
                   "account_deactivated", "forbidden", "invalid_model"})

_ENCODINGS = {"pcm16": "audio/pcm", "mulaw": "audio/pcmu", "alaw": "audio/pcma"}
_ROLES = {"caller": ("user", "input_text"), "assistant": ("assistant", "output_text"), "app": ("developer", "input_text")}
_CLOSED: Mapping[str, tuple[str, str]] = {                 # reason -> kind, retry
    "close_requested": ("closed", "never"), "expired": ("expired", "now"), "content": ("content", "never"),
    "remote_hangup": ("closed", "never"), "connection_lost": ("transient", "backoff"),
}


class Unreadable(ValueError):
    """A frame of a known type without the fields it must have, or of a type this adapter does not know."""


# ---- client messages ------------------------------------------------------------------------------------

def encode_format(fmt: AudioFormat) -> dict[str, Any]:
    return {"type": _ENCODINGS[fmt.encoding], "rate": fmt.rate}


def encode_start(setup: SessionSetup, *, event_id: str = START_ID) -> dict[str, Any]:
    """The first message. What is None in the setup is left out; `extra` is merged into the session last."""
    sound: dict[str, Any] = {"format": encode_format(setup.input_format)}
    if setup.voice is not None:
        sound["output"] = {"voice": setup.voice}
    delegation: dict[str, Any] = {"type": "client"}
    if setup.ack_delay_ms is not None:
        delegation["acknowledgement_delay_ms"] = setup.ack_delay_ms
    session: dict[str, Any] = {"model": setup.model, "instructions": setup.instructions}
    if setup.seed:
        session["input"] = [_message(turn.role, turn.text) for turn in setup.seed]
    session["audio"] = sound
    if setup.eagerness is not None:
        session["speech_eagerness"] = setup.eagerness
    session |= {"delegation": delegation, "store": False}
    return {"type": "session.start", "event_id": event_id, "session": _merged(session, setup.extra)}


def _message(role: str, text: str) -> dict[str, Any]:
    name, part = _ROLES[role]
    return {"type": "message", "role": name, "content": [{"type": part, "text": text}]}


def _merged(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for name, value in extra.items():
        below = out.get(name)
        out[name] = _merged(below, value) if isinstance(below, Mapping) and isinstance(value, Mapping) else value
    return out


def encode_audio(pcm: bytes) -> dict[str, Any]:
    return {"type": "session.input_audio.append", "audio": base64.b64encode(pcm).decode("ascii")}


def encode_close(event_id: str = CLOSE_ID) -> dict[str, Any]:
    return {"type": "session.close", "event_id": event_id}


def encode_op(op: ModelOp) -> dict[str, Any]:
    """One op, one message. Raises E402 for an op this wire has no message for."""
    if isinstance(op, AppendRule):
        return _append(RULE, op.op_id, None, op.text)
    if isinstance(op, AppendFact):
        return _append(FACT, op.op_id, op.work_id, op.text)
    if isinstance(op, RequestSpeech):
        if op.context:                                     # only for rows whose messages can be reordered
            raise error("E402", op="RequestSpeech", message="RequestSpeech.context is not supported by GPT-Live: "
                        "its messages arrive in order, so notes are sent as AppendFact before the request")
        return _append(SPEECH, op.op_id, op.work_id, op.text)        # `interrupt` has no meaning: commentary never cuts
    if isinstance(op, AnswerWork) and op.form != "receipt":
        return _append(SPEECH if op.form == "spoken" else FACT, op.op_id, op.work_id, op.text)
    name = type(op).__name__ + ("(form='receipt')" if isinstance(op, AnswerWork) else "")
    raise error("E402", op=name, message=f"GPT-Live has no message for {name}")


def _append(channel: str, op_id: str, work_id: str | None, text: str) -> dict[str, Any]:
    return {"type": f"{channel}.append", "event_id": op_id, "delegation_id": work_id, "content": text}


def ack_type(message: Mapping[str, Any]) -> str:
    """The type of the event that confirms an append."""
    return f"{message['type']}ed"


# ---- server events --------------------------------------------------------------------------------------

def decode(frame: Mapping[str, Any], fmt: AudioFormat, waiting: Mapping[str, str]) -> tuple[ModelEvent, ...]:
    """What one frame means. `waiting` maps the id of each op without an outcome to its `ack_type`, oldest first.

    Raises Unreadable for a frame to skip. `session.started` belongs to the start and is not decoded here."""
    kind = frame.get("type")
    if kind == "session.output_audio.delta":
        return _audio(frame, fmt)
    if kind == "session.output_transcript.delta":
        return _transcript("assistant", frame)
    if kind == "session.input_transcript.delta":
        return _transcript("caller", frame)
    if kind in (f"{RULE}.appended", f"{FACT}.appended", f"{SPEECH}.appended"):
        op_id = _acked(frame, str(kind), waiting)
        return () if op_id is None else (OpAcked(op_id, _ms(frame, "start_ms"), _ms(frame, "end_ms")),)
    if kind == "session.delegation.created":
        return _work(frame)
    if kind == "session.usage.updated":
        return _usage(frame)
    if kind == "error":
        code, message, op_id = read_error(frame, waiting)
        return (OpRejected(op_id, code, message),) if op_id in waiting else (Notice(code, message),)
    if kind == "session.closed":
        reason = str(frame.get("reason") or "no reason given")
        how, retry = _CLOSED.get(reason, ("transient", "backoff"))
        return *_usage(frame), Disconnected(cast(Any, how), reason, cast(Any, retry), usage_confirmed=True)
    if kind == "info":
        code = frame.get("code")
        return (Notice(None if code is None else str(code), str(frame.get("message") or "")),)
    raise Unreadable(f"unknown event {kind!r}")


def read_error(frame: Mapping[str, Any], waiting: Container[str] = ()) -> tuple[str | None, str, str | None]:
    """(code, message, the event id it answers). Any of them may be missing. The id is the nested one, else the top-level
    one; of the two, one that is in `waiting` goes first."""
    body = frame.get("error")
    body = body if isinstance(body, Mapping) else {}
    code = body.get("code")
    ids = [value for value in (body.get("client_event_id"), frame.get("client_event_id")) if isinstance(value, str)]
    answered = next((value for value in ids if value in waiting), ids[0] if ids else None)
    return (None if code is None else str(code), str(body.get("message") or "the provider sent an error without a message"),
            answered)


def start_failure(frame: Mapping[str, Any]) -> EasyV2VError | None:
    """What a frame that arrives before `session.started` means for the start; None if it does not end it."""
    if frame.get("type") == "error":
        code, message, _ = read_error(frame)
        body = frame.get("error")
        if isinstance(body, Mapping) and body.get("type") == "server_error" and code not in FATAL:
            return error("E301", provider_code=code, message=f"GPT-Live could not start the session: {message}")
        return error("E302", provider_code=code, message="GPT-Live refused the session: " + message
                     + (f" ({code})" if code else ""))
    if frame.get("type") == "session.closed":
        reason = str(frame.get("reason"))
        code = {"content": "E304", "connection_lost": "E301", "expired": "E301"}.get(reason, "E302")
        return error(code, reason=reason, message=f"GPT-Live closed the session before it started ({reason})")
    return None


def expires_at(started: Mapping[str, Any]) -> float | None:
    """Epoch seconds at which the session ends, from `session.started`."""
    session = started.get("session")
    return _number(session.get("expires_at")) if isinstance(session, Mapping) else None


def _acked(frame: Mapping[str, Any], kind: str, waiting: Mapping[str, str]) -> str | None:
    """The op an ack belongs to. One without an id settles the oldest append of its channel: they are placed in order."""
    answered = frame.get("client_event_id")
    if answered is None:
        return next((op_id for op_id, expected in waiting.items() if expected == kind), None)
    return answered if isinstance(answered, str) and answered in waiting else None


def _audio(frame: Mapping[str, Any], fmt: AudioFormat) -> tuple[ModelEvent, ...]:
    try:
        pcm = base64.b64decode(_text(frame, "delta"), validate=True)
    except (binascii.Error, ValueError) as why:
        raise Unreadable(f"the audio of {frame.get('type')} is not base64") from why
    samples = len(pcm) // fmt.sample_width
    pcm = pcm[:samples * fmt.sample_width]
    return (AudioOut(pcm, samples, audio.rms(pcm, fmt)),) if samples else ()


def _transcript(who: Literal["caller", "assistant"], frame: Mapping[str, Any]) -> tuple[ModelEvent, ...]:
    text = _text(frame, "delta")
    return (Transcript(who, text, _ms(frame, "start_ms"), _ms(frame, "end_ms")),) if text else ()


def _work(frame: Mapping[str, Any]) -> tuple[ModelEvent, ...]:
    delegation = frame.get("delegation")
    if not isinstance(delegation, Mapping):
        raise Unreadable("session.delegation.created without a delegation")
    if delegation.get("target") not in (None, "client"):
        return ()                                          # run by the provider (raw options only); nothing is asked of us
    return (WorkCall(_text(delegation, "id"), "handoff", offset_ms=_ms(frame, "offset_ms")),)


def _usage(frame: Mapping[str, Any]) -> tuple[ModelEvent, ...]:
    usage, window = frame.get("usage"), frame.get("context_window")
    events: list[ModelEvent] = []
    if isinstance(usage, Mapping):
        totals = {str(name): _number(value) for name, value in usage.items()}
        events.append(Usage({name: value for name, value in totals.items() if value is not None}))
    ratio = _number(window.get("usage_ratio")) if isinstance(window, Mapping) else None
    if ratio is not None:
        events.append(ContextUsage(ratio))
    return tuple(events)


def _text(frame: Mapping[str, Any], name: str) -> str:
    value = frame.get(name)
    if not isinstance(value, str):
        raise Unreadable(f"{frame.get('type')} without a {name}")
    return value


def _ms(frame: Mapping[str, Any], name: str) -> int | None:
    value = _number(frame.get(name))
    return None if value is None else int(value)


def _number(value: object) -> float | None:
    """A finite number; None for anything else, so that one odd field never costs the rest of its frame."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None
