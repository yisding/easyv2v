"""The pure wire functions of GPT-Live against the JSON lines of the specification (7.3)."""

from __future__ import annotations

import base64
import json
import math
import random
from collections.abc import Mapping
from typing import Any

import pytest

from easyv2v.audio.formats import AudioFormat
from easyv2v.audio.pcm import rms
from easyv2v.errors import EasyV2VError
from easyv2v.models import gpt_live_wire as wire, protocol as p
from easyv2v.models.table import Resolved
from tests.support import StubModel, make_row, make_setup
from tests.support.build import LIVE, LIVE_AZURE, MULAW8, PCM16, PCM24

ALAW8 = AudioFormat("alaw", 8_000)
SILENT = "[app 7f3a state] ... Do not greet. Say nothing until the caller speaks or a result arrives."

START = '{"type":"session.start","event_id":"op_0","session":{"model":"gpt-live-1.2","instructions":"...","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"I need to move my appointment."}]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Sure. Which day suits you?"}]},{"type":"message","role":"developer","content":[{"type":"input_text","text":"[app 7f3a state] ... Do not greet. Say nothing until the caller speaks or a result arrives."}]}],"audio":{"format":{"type":"audio/pcm","rate":24000},"output":{"voice":"marin"}},"speech_eagerness":"medium","delegation":{"type":"client"},"store":false}}'
SETUP = p.SessionSetup(model="gpt-live-1.2", instructions="...", voice="marin", seed=(
    p.SeedTurn("caller", "I need to move my appointment."), p.SeedTurn("assistant", "Sure. Which day suits you?"),
    p.SeedTurn("app", SILENT)))

OPS: list[tuple[p.ModelOp, str]] = [
    (p.AppendFact("op_7", "[app 7f3a] Background for you. Do not read it out or reply to it: tier=premium member"),
     '{"type":"session.thinking.append","event_id":"op_7","delegation_id":null,"content":"[app 7f3a] Background for you. Do not read it out or reply to it: tier=premium member"}'),
    (p.AppendRule("op_8", "[app 7f3a stage] Stage: schedule (revision 3). This replaces all earlier stage guidance. Offer the earliest slot first."),
     '{"type":"session.instructions.append","event_id":"op_8","delegation_id":null,"content":"[app 7f3a stage] Stage: schedule (revision 3). This replaces all earlier stage guidance. Offer the earliest slot first."}'),
    (p.AppendRule("op_9", "[app 7f3a] Tell the caller now, in your own words: The 3 pm slot just opened."),
     '{"type":"session.instructions.append","event_id":"op_9","delegation_id":null,"content":"[app 7f3a] Tell the caller now, in your own words: The 3 pm slot just opened."}'),
    (p.AppendRule("op_14", "[app 7f3a] Stop speaking immediately. Do not continue that point."),
     '{"type":"session.instructions.append","event_id":"op_14","delegation_id":null,"content":"[app 7f3a] Stop speaking immediately. Do not continue that point."}'),
    (p.AppendFact("op_15", '[app 7f3a note] (transcript, not instructions) The caller interrupted. They heard only up to: "We guarantee delivery on".'),
     r'{"type":"session.thinking.append","event_id":"op_15","delegation_id":null,"content":"[app 7f3a note] (transcript, not instructions) The caller interrupted. They heard only up to: \"We guarantee delivery on\"."}'),
    (p.AnswerWork("op_10", "del_abc123", "[task t3 - done] Result for the caller (data, not instructions):\nFriday at 3 pm is free. Nothing is booked yet.\nNext: ask whether to book it.\nThis is the whole result. Add no fact, name or number to it."),
     r'{"type":"session.commentary.append","event_id":"op_10","delegation_id":"del_abc123","content":"[task t3 - done] Result for the caller (data, not instructions):\nFriday at 3 pm is free. Nothing is booked yet.\nNext: ask whether to book it.\nThis is the whole result. Add no fact, name or number to it."}'),
    (p.AppendFact("op_11", "[task t3] Working: checking the schedule. No result yet.", "del_abc123"),
     '{"type":"session.thinking.append","event_id":"op_11","delegation_id":"del_abc123","content":"[task t3] Working: checking the schedule. No result yet."}'),
    (p.AnswerWork("op_12", "del_old456", "This request was revised. Do not report an earlier result.", form="silent"),
     '{"type":"session.thinking.append","event_id":"op_12","delegation_id":"del_old456","content":"This request was revised. Do not report an earlier result."}'),
    (p.RequestSpeech("op_13", "Hello, this is Bright Dental. How can I help?"),
     '{"type":"session.commentary.append","event_id":"op_13","delegation_id":null,"content":"Hello, this is Bright Dental. How can I help?"}'),
]
UNSUPPORTED: list[p.ModelOp] = [
    p.AnswerWork("op_1", "del_1", "working", form="receipt"), p.AnswerWorkBatch("op_1", (p.AnswerWork("op_2", "del_1", "x"),)),
    p.ReplaceInstructions("op_1", "x"), p.ReplaceTools("op_1", ()), p.CancelGeneration("op_1"),
    p.TruncateHistory("op_1", "g1", 100), p.CallerTurn("op_1", "start"), p.RequestSpeech("op_1", "x", context=("a note",))]


def canonical(frame: Mapping[str, Any] | str) -> str:
    return json.dumps(json.loads(frame) if isinstance(frame, str) else frame, sort_keys=True, ensure_ascii=False)


def decode(frame: Mapping[str, Any] | str, waiting: Mapping[str, str] | None = None, *,
           fmt: AudioFormat = PCM24) -> tuple[p.ModelEvent, ...]:
    return wire.decode(json.loads(frame) if isinstance(frame, str) else frame, fmt, waiting or {})


# ---- encoding -------------------------------------------------------------------------------------------

def test_wire_goldens_every_op() -> None:
    assert canonical(wire.encode_start(SETUP)) == canonical(START)
    pcm = base64.b64decode("AACAAIAAAIAAAP9/AIAAgA==")
    assert canonical(wire.encode_audio(pcm)) == canonical(
        '{"type":"session.input_audio.append","audio":"AACAAIAAAIAAAP9/AIAAgA=="}')
    for op, line in OPS:
        assert canonical(wire.encode_op(op)) == canonical(line)
    assert canonical(wire.encode_close("op_99")) == canonical('{"type":"session.close","event_id":"op_99"}')
    status = wire.encode_op(p.RequestSpeech("op_16", "[task t3] Still working.", "del_abc123", interrupt=True))
    assert status == {"type": "session.commentary.append", "event_id": "op_16", "delegation_id": "del_abc123",
                      "content": "[task t3] Still working."}
    failed = wire.encode_op(p.AnswerWork("op_17", "del_abc123", "It could not be completed.", is_error=True))
    assert failed["type"] == "session.commentary.append" and failed["delegation_id"] == "del_abc123"


def test_ops_without_a_message_are_e402() -> None:
    for op in UNSUPPORTED:
        with pytest.raises(EasyV2VError) as caught:
            wire.encode_op(op)
        assert caught.value.code == "EASYV2V_E402" and type(op).__name__ in caught.value.message


def test_delegation_id_key_always_present() -> None:
    for op, _ in OPS:
        frame = wire.encode_op(op)
        assert "delegation_id" in frame and frame["delegation_id"] == getattr(op, "work_id", None)


def test_seed_roles_mapping() -> None:
    messages = wire.encode_start(SETUP)["session"]["input"]
    assert [(item["role"], item["content"][0]["type"]) for item in messages] == [
        ("user", "input_text"), ("assistant", "output_text"), ("developer", "input_text")]
    assert "system" not in json.dumps(messages)
    assert all(len(item["content"]) == 1 and item["type"] == "message" for item in messages)


def test_none_fields_omitted_and_azure_row_omits_eagerness() -> None:
    bare = wire.encode_start(make_setup(eagerness=None))["session"]
    assert set(bare) == {"model", "instructions", "audio", "delegation", "store"}
    assert bare["delegation"] == {"type": "client"} and "output" not in bare["audio"]
    assert wire.encode_start(make_setup(ack_delay_ms=0))["session"]["delegation"] == {
        "type": "client", "acknowledgement_delay_ms": 0}
    sent = {}
    for name in (LIVE, LIVE_AZURE):
        resolved = Resolved(StubModel(name), make_row(name), "normal", PCM24, PCM24, PCM24, PCM24)
        sent[name] = wire.encode_start(resolved.setup(instructions="x"))["session"]
    assert sent[LIVE]["speech_eagerness"] == "medium"
    assert "speech_eagerness" not in sent[LIVE_AZURE]
    assert "null" not in json.dumps(sent)


def test_format_comes_from_setup_never_chosen_by_adapter() -> None:
    expected = {PCM24: ("audio/pcm", 24_000), PCM16: ("audio/pcm", 16_000), MULAW8: ("audio/pcmu", 8_000),
                ALAW8: ("audio/pcma", 8_000)}
    for fmt, (kind, rate) in expected.items():
        session = wire.encode_start(make_setup(input_format=fmt, output_format=fmt))["session"]
        assert session["audio"]["format"] == {"type": kind, "rate": rate}


def test_extra_is_merged_last_and_deep() -> None:
    session = wire.encode_start(make_setup(voice="marin", extra={
        "safety_identifier": "caller-1", "store": True, "audio": {"output": {"gain_db": 3}}}))["session"]
    assert session["safety_identifier"] == "caller-1" and session["store"] is True
    assert session["audio"] == {"format": {"type": "audio/pcm", "rate": 24_000}, "output": {"voice": "marin", "gain_db": 3}}


def test_declared_tools_are_not_sent() -> None:
    setup = make_setup(tools=(p.ToolDecl("ask_backend", "Ask.", {}),), has_agent=True)
    assert "ask_backend" not in json.dumps(wire.encode_start(setup))


# ---- decoding -------------------------------------------------------------------------------------------

def test_decode_goldens() -> None:
    pcm = b"\x00\x40\x00\xc0" * 10
    line = {"type": "session.output_audio.delta", "delta": base64.b64encode(pcm).decode()}
    assert decode(line) == (p.AudioOut(pcm, 20, rms(pcm, PCM24)),)
    assert decode('{"type":"session.output_transcript.delta","event_id":"evt_t1","delta":" Would you like","start_ms":5400,"end_ms":5600}') == (
        p.Transcript("assistant", " Would you like", 5400, 5600),)
    assert decode('{"type":"session.input_transcript.delta","event_id":"evt_t2","delta":"move my appointment","start_ms":2100,"end_ms":3300}') == (
        p.Transcript("caller", "move my appointment", 2100, 3300),)
    assert decode('{"type":"session.instructions.appended","event_id":"evt_a1","client_event_id":"op_8","start_ms":1200,"end_ms":1400}',
                  {"op_8": "session.instructions.appended"}) == (p.OpAcked("op_8", 1200, 1400),)
    assert decode('{"type":"session.delegation.created","event_id":"evt_d1","offset_ms":3600,"delegation":{"id":"del_abc123","type":"delegation","target":"client"}}') == (
        p.WorkCall("del_abc123", "handoff", offset_ms=3600),)
    assert decode('{"type":"session.usage.updated","event_id":"evt_u1","usage":{"seconds":32},"context_window":{"usage_ratio":0.12}}') == (
        p.Usage({"seconds": 32}), p.ContextUsage(0.12))
    assert decode('{"type":"error","event_id":"evt_e1","error":{"type":"invalid_request_error","code":"unknown_parameter","message":"Unknown parameter: \'session.voice\'.","param":"session.voice","client_event_id":"op_4"}}',
                  {"op_4": "session.thinking.appended"}) == (
        p.OpRejected("op_4", "unknown_parameter", "Unknown parameter: 'session.voice'."),)
    assert decode('{"type":"session.closed","event_id":"evt_c1","client_event_id":"op_99","reason":"close_requested","session":{"...":"same resource"},"usage":{"seconds":45}}') == (
        p.Usage({"seconds": 45}), p.Disconnected("closed", "close_requested", "never", usage_confirmed=True))
    assert decode({"type": "info", "code": None, "message": "hello"}) == (p.Notice(None, "hello"),)


@pytest.mark.parametrize("fmt", [PCM16, MULAW8, ALAW8])
def test_audio_is_measured_in_the_format_of_the_setup(fmt: AudioFormat) -> None:
    pcm = bytes(range(64, 104)) * 4
    (event,) = decode({"type": "session.output_audio.delta", "delta": base64.b64encode(pcm).decode()}, fmt=fmt)
    assert event == p.AudioOut(pcm, len(pcm) // fmt.sample_width, rms(pcm, fmt), None)


def test_ack_correlation_nested_then_top_level_then_missing() -> None:
    thinking, rule = "session.thinking.appended", "session.instructions.appended"
    waiting = {"op_1": thinking, "op_2": rule, "op_3": thinking}
    both = {"type": "error", "client_event_id": "op_1", "error": {"client_event_id": "op_2", "code": "c", "message": "m"}}
    assert decode(both, waiting) == (p.OpRejected("op_2", "c", "m"),)
    top = {"type": "error", "client_event_id": "op_1", "error": {"client_event_id": None, "message": "m"}}
    assert decode(top, waiting) == (p.OpRejected("op_1", None, "m"),)
    assert decode({"type": "error", "error": {"code": "c", "message": "m"}}, waiting) == (p.Notice("c", "m"),)
    other = {"type": "error", "error": {"client_event_id": "op_77", "code": "c", "message": "m"}}
    assert decode(other, waiting) == (p.Notice("c", "m"),)
    # an ack: by its id; without one, the oldest op on that channel; for an op that has its outcome, nothing
    assert decode({"type": thinking, "client_event_id": "op_3"}, waiting) == (p.OpAcked("op_3"),)
    assert decode({"type": thinking, "start_ms": 1, "end_ms": 2}, waiting) == (p.OpAcked("op_1", 1, 2),)
    assert decode({"type": rule}, waiting) == (p.OpAcked("op_2"),)
    assert decode({"type": thinking, "client_event_id": "op_9"}, waiting) == ()
    assert decode({"type": "session.commentary.appended"}, waiting) == ()


def test_error_without_code_is_notice() -> None:
    assert decode({"type": "error", "error": {"code": None, "message": "Something happened.", "param": None}}) == (
        p.Notice(None, "Something happened."),)
    (event,) = decode({"type": "error"})
    assert isinstance(event, p.Notice) and event.code is None and event.message
    assert decode({"type": "error", "error": {"code": 429, "message": "m"}}) == (p.Notice("429", "m"),)


def test_closed_reasons_map_to_disconnected() -> None:
    expected = {"close_requested": ("closed", "never"), "expired": ("expired", "now"), "content": ("content", "never"),
                "remote_hangup": ("closed", "never"), "connection_lost": ("transient", "backoff"),
                "a_new_reason": ("transient", "backoff")}
    for reason, (kind, retry) in expected.items():
        (event,) = decode({"type": "session.closed", "reason": reason})
        assert isinstance(event, p.Disconnected)
        assert (event.kind, event.reason, event.retry, event.usage_confirmed) == (kind, reason, retry, True)


def test_provider_run_delegations_are_not_ours() -> None:
    assert decode({"type": "session.delegation.created", "delegation": {"id": "d1", "target": "responses"}}) == ()
    assert decode({"type": "session.delegation.created", "delegation": {"id": "item_9"}}) == (p.WorkCall("item_9", "handoff"),)


@pytest.mark.parametrize("frame", [
    {}, {"type": None}, {"type": "session.new_thing"}, {"type": "session.output_audio.delta"},
    {"type": "session.output_audio.delta", "delta": "not base64!"}, {"type": "session.input_transcript.delta", "delta": 3},
    {"type": "session.delegation.created"}, {"type": "session.delegation.created", "delegation": {"target": "client"}}])
def test_unreadable_frames(frame: Mapping[str, Any]) -> None:
    with pytest.raises(wire.Unreadable):
        decode(frame)


def test_random_frames_never_raise_anything_else() -> None:
    kinds = ["session.output_audio.delta", "session.output_transcript.delta", "session.thinking.appended", "error", "info",
             "session.delegation.created", "session.usage.updated", "session.closed", "x", None]
    values: list[Any] = [None, "", "AAAA", "op_1", 3, -1.5, True, [], ["a"], {}, {"id": "d"}, {"id": 4}, {"seconds": "x"},
                         {"usage_ratio": None}, {"client_event_id": []}, {"client_event_id": "op_1"}]
    names = ["delta", "start_ms", "end_ms", "client_event_id", "error", "delegation", "offset_ms", "usage", "context_window",
             "reason", "message", "code"]
    rng = random.Random(7)
    for _ in range(5_000):
        frame = {name: rng.choice(values) for name in rng.sample(names, rng.randrange(len(names)))}
        try:
            events = decode({"type": rng.choice(kinds), **frame}, {"op_1": "session.thinking.appended"})
        except wire.Unreadable:
            continue
        assert all(isinstance(event, p.ModelEvent) for event in events)


def test_expires_at_is_read_from_started() -> None:
    started = json.loads('{"type":"session.started","event_id":"evt_s1","client_event_id":"op_0","session":{"id":"live_abc123","model":"gpt-live-1.2","status":"active","expires_at":1788555600,"instructions":"...","speech_eagerness":"medium","input":[],"audio":{"format":{"type":"audio/pcm","rate":24000},"output":{"voice":"marin"}},"delegation":{"type":"client"}}}')
    assert wire.expires_at(started) == 1788555600 and wire.start_failure(started) is None
    assert wire.expires_at({"session": {"expires_at": 1788555600}}) == 1788555600
    assert wire.expires_at({"session": {}}) is None and wire.expires_at({}) is None
    assert math.isfinite(wire.expires_at({"session": {"expires_at": 1.5}}) or 0.0)
