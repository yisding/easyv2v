"""Pure encoding of model operations and decoding of server messages for Bidi."""

from __future__ import annotations

import base64
import json
from collections.abc import Container, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from easyv2v.errors import error
from easyv2v.models.protocol import AnswerWork, AnswerWorkBatch, AppendFact, ReplaceInstructions, RequestSpeech

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import ModelOp, SeedTurn, SessionSetup, ToolDecl

DELEGATE = "ask_backend"                                   # the declared function that hands a request to the agent
_WHO = {"caller": "Caller", "assistant": "You", "app": "App"}
_OPAQUE = frozenset({"args", "response"})                  # values that hold somebody else's keys

Frame = dict[str, Any]


# ---- client messages ------------------------------------------------------------------------------------

def setup_frame(setup: SessionSetup, row: ModelRow) -> Frame:
    """The first frame. Nothing that this model rejects can be produced here, except through `extra`."""
    behaviour = row.behaviour
    generation: Frame = {"responseModalities": ["AUDIO"]}
    if setup.voice is not None:
        generation["speechConfig"] = {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": setup.voice}}}
    if setup.thinking_level is not None:
        generation["thinkingConfig"] = {"thinkingLevel": setup.thinking_level.upper()}
    vad: Frame = {"disabled": False}
    if behaviour.vad_sensitivity.value is not None:
        start, end = behaviour.vad_sensitivity.value
        vad["startOfSpeechSensitivity"] = f"START_SENSITIVITY_{start}"
        vad["endOfSpeechSensitivity"] = f"END_SENSITIVITY_{end}"
    if behaviour.vad_prefix_ms.value is not None:
        vad["prefixPaddingMs"] = behaviour.vad_prefix_ms.value
    if setup.end_silence_ms is not None:
        vad["silenceDurationMs"] = setup.end_silence_ms
    body: Frame = {
        "model": f"models/{setup.model.removeprefix('models/')}",
        "generationConfig": generation,
        "systemInstruction": {"parts": [{"text": setup.instructions}]},
        "realtimeInputConfig": {"automaticActivityDetection": vad, "activityHandling": "START_OF_ACTIVITY_INTERRUPTS"},
        "inputAudioTranscription": {}, "outputAudioTranscription": {},
        "sessionResumption": {} if setup.resume_token is None else {"handle": setup.resume_token},
        "contextWindowCompression": {"slidingWindow": {}},
    }
    if setup.tools:
        body["tools"] = _tools(setup.tools, row.capabilities.blocking_tools)
    return {"setup": merged(body, setup.extra)}


def seed_frame(seed: Sequence[SeedTurn]) -> Frame:
    """The seed as ONE user turn that asks for no reply: this model rejects model turns."""
    if len(seed) == 1 and seed[0].role == "caller":
        text = seed[0].text                                # the session has labelled it already
    else:
        text = "\n".join(["Conversation so far:", *(f"{_WHO[turn.role]}: {turn.text}" for turn in seed)])
    return _client_content([text], complete=False)


def audio_frame(pcm: bytes, rate: int) -> Frame:
    return {"realtimeInput": {"audio": {"data": base64.b64encode(pcm).decode(), "mimeType": f"audio/pcm;rate={rate}"}}}


def op_frame(op: ModelOp, *, blocking: bool, names: Mapping[str, str]) -> Frame:
    """The one message of an operation; E402 if this wire has none. `names`: call id -> the declared function name."""
    if isinstance(op, AppendFact):
        return _client_content([op.text], complete=False)
    if isinstance(op, RequestSpeech):
        if op.context or op.interrupt:                     # one message: separate ones may be reordered
            return _client_content([*op.context, op.text], complete=True)
        return {"realtimeInput": {"text": op.text}}
    if isinstance(op, ReplaceInstructions):
        update: Frame = {"systemInstruction": {"parts": [{"text": op.text}]}}
        if op.tools is not None:
            update["tools"] = {"tools": _tools(op.tools, blocking)}
        return {"contextUpdate": update}
    if isinstance(op, AnswerWork):
        return tool_response([(op.work_id, answer_name(op, names), result_object(op))])
    if isinstance(op, AnswerWorkBatch):
        return tool_response([(answer.work_id, answer_name(answer, names), result_object(answer)) for answer in op.answers])
    raise unsupported(op)


def tool_response(answers: Sequence[tuple[str, str, Mapping[str, Any]]]) -> Frame:
    return {"toolResponse": {"functionResponses": [
        {"id": call_id, "name": name, "response": dict(response)} for call_id, name, response in answers]}}


def _client_content(texts: Sequence[str], *, complete: bool) -> Frame:
    return {"clientContent": {"turns": [{"role": "user", "parts": [{"text": text}]} for text in texts],
                              "turnComplete": complete}}


def _tools(tools: Sequence[ToolDecl], blocking: bool) -> list[Frame]:
    return [{"functionDeclarations": [
        {"name": tool.name, "description": describe(tool), "parametersJsonSchema": dict(tool.parameters),
         "behavior": "BLOCKING" if blocking else "NON_BLOCKING"} for tool in tools]}] if tools else []


# ---- shared with Live Interactions -----------------------------------------------------------------------

def describe(tool: ToolDecl) -> str:
    """The description a model reads, with the condition for calling it."""
    when = tool.when.strip().rstrip(".")
    return f"{tool.description.strip()} Invoke it when: {when}.".strip() if when else tool.description


def answer_name(op: AnswerWork, names: Mapping[str, str]) -> str:
    """The clean declared name. Echoing a prefixed one back closes the socket."""
    return names.get(op.work_id) or op.name or DELEGATE


def result_object(op: AnswerWork) -> Mapping[str, Any]:
    if op.form == "receipt":                               # its text is the JSON of prompts.text.receipt_object()
        try:
            receipt = json.loads(op.text)
        except ValueError:
            receipt = None
        return receipt if isinstance(receipt, dict) else {"status": "working", "note": op.text}
    if op.is_error:
        return {"status": "not_done", "reason": op.text}
    if op.form == "silent":
        return {"status": "closed", "note": "No reply needed."}
    return {"status": "done", "result": op.text}


def unsupported(op: ModelOp) -> Exception:
    name = type(op).__name__
    return error("E402", op=name, message=f"this connection has no message for {name}")


def merged(base: Mapping[str, Any], extra: Mapping[str, Any]) -> Frame:
    """`extra` over `base`: objects are merged key by key, anything else is replaced."""
    out = dict(base)
    for key, value in extra.items():
        old = out.get(key)
        out[key] = merged(old, value) if isinstance(old, Mapping) and isinstance(value, Mapping) else value
    return out


def usage_totals(usage: Mapping[str, Any]) -> dict[str, float]:
    """Every number of a usage report; a list by modality becomes "<field>.<modality>"."""
    totals: dict[str, float] = {}
    for key, value in usage.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            totals[key] = float(value)
        elif isinstance(value, list):
            for item in value:
                count = item.get("tokenCount", item.get("tokens")) if isinstance(item, Mapping) else None
                if isinstance(count, (int, float)):
                    totals[f"{key}.{str(item.get('modality', 'unknown')).lower()}"] = float(count)
    return totals


# ---- server messages ---------------------------------------------------------------------------------------

def camel(value: Any) -> Any:
    """A server message with every key in camelCase, whichever casing it came in. Call arguments stay as they are."""
    if isinstance(value, list):
        return [camel(item) for item in value]
    if not isinstance(value, Mapping):
        return value
    out: Frame = {}
    for key, item in value.items():
        head, *rest = str(key).split("_")
        name = head + "".join(part[:1].upper() + part[1:] for part in rest)
        out[name] = item if name in _OPAQUE else camel(item)
    return out


def seconds(duration: Any) -> float:
    """A protobuf duration ("50s", "9.5s", {"seconds": 50}) in seconds; 0 when it cannot be read: act at once."""
    if isinstance(duration, Mapping):
        return float(duration.get("seconds", 0)) + float(duration.get("nanos", 0)) / 1e9
    try:
        return max(0.0, float(str(duration).strip().removesuffix("s")))
    except ValueError:
        return 0.0


def idle_status(content: Mapping[str, Any]) -> bool | None:
    """What a serverContent says about the turn: True idle, False busy, None nothing. With no interactionStatus,
    turnComplete alone means idle."""
    status = str(content.get("interactionStatus") or "").upper().removeprefix("INTERACTION_STATUS_")
    if status in ("IN_PROGRESS", "REQUIRES_ACTION"):
        return False
    return True if status == "IDLE" or content.get("turnComplete") else None


def repaired(name: str, declared: Container[str]) -> str | None:
    """The declared tool behind a prefixed name such as "thinker:find_slots"; None if there is none."""
    clean = without_prefix(name)
    return clean if clean != name and clean in declared else None


def without_prefix(name: str) -> str:
    for separator in ":/.":
        name = name.rpartition(separator)[2] or name
    return name
