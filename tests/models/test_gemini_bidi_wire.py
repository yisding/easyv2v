"""The pure Bidi encoding: every JSON line of section 7.4, and what must never be produced."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest

from easyv2v.audio.formats import AudioFormat
from easyv2v.errors import EasyV2VError
from easyv2v.models import gemini_bidi_wire as wire, protocol as p
from easyv2v.models.table import model_row, resolve
from easyv2v.profiles import BALANCED
from tests.foundation.spec import SPEC
from tests.support import make_setup, make_transport_info

ASK = p.ToolDecl("ask_backend", "...", {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]})
FIND = p.ToolDecl("find_slots", "Find free slots.", {"type": "object", "properties": {}}, when="the caller asks for a date.")
PCM16, PCM24 = AudioFormat("pcm16", 16_000), AudioFormat("pcm16", 24_000)


def spec_lines(heading: str) -> list[dict[str, Any]]:
    """The JSON lines that a section of the specification prints."""
    section = SPEC.read_text(encoding="utf-8").partition(f"\n### {heading} ")[2].partition("\n### ")[0]
    return [json.loads(line) for line in section.splitlines() if line.startswith('{"')]


def bidi_setup(**fields: Any) -> p.SessionSetup:
    return make_setup(**{"model": "gemini-live-1", "instructions": "...", "input_format": PCM16, "output_format": PCM24,
                         "eagerness": None, "end_silence_ms": 800, "vad_prefix_ms": 100, "vad_sensitivity": ("HIGH", "HIGH"), **fields})


def encoded(op: p.ModelOp, *, blocking: bool = True, names: dict[str, str] | None = None) -> dict[str, Any]:
    return wire.op_frame(op, blocking=blocking, names=names or {})


SETUP, AUDIO, *OPS = spec_lines("7.4")


def test_bidi_setup_golden() -> None:
    frame = wire.setup_frame(bidi_setup(voice="Fola", tools=(ASK,)), model_row("gemini", "gemini-live-1"))
    assert frame == SETUP
    body = frame["setup"]                                  # the same, said in words
    assert "thinkingConfig" not in body["generationConfig"]
    assert body["realtimeInputConfig"]["automaticActivityDetection"]["silenceDurationMs"] == 800
    assert body["tools"][0]["functionDeclarations"][0]["behavior"] == "BLOCKING"
    assert body["inputAudioTranscription"] == body["outputAudioTranscription"] == body["sessionResumption"] == {}
    assert body["contextWindowCompression"] == {"slidingWindow": {}}


def test_bidi_setup_omits_what_is_not_set() -> None:
    unset = bidi_setup(end_silence_ms=None, vad_prefix_ms=None, vad_sensitivity=None)
    body = wire.setup_frame(unset, model_row("gemini", "gemini-live-1"))["setup"]
    assert "tools" not in body and "speechConfig" not in body["generationConfig"]
    assert body["realtimeInputConfig"]["automaticActivityDetection"] == {"disabled": False}
    assert "null" not in json.dumps(body)


def test_bidi_setup_follows_the_resolved_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test")

    def sent(**overrides: Any) -> tuple[p.SessionSetup, dict[str, Any]]:
        resolved = resolve("gemini/gemini-live-1", profile=BALANCED, transport=make_transport_info("memory"), overrides=overrides)
        setup = resolved.setup(instructions="...", tools=(ASK,), has_agent=True, voice="Fola")
        return setup, wire.setup_frame(setup, resolved.model.row())       # the shipped row, as in connect()

    setup, frame = sent()
    assert frame == SETUP and setup.repair_tool_names
    setup, frame = sent(vad_prefix_ms=300, vad_sensitivity=("LOW", "LOW"), repair_tool_names=False)
    assert not setup.repair_tool_names
    assert frame["setup"]["realtimeInputConfig"]["automaticActivityDetection"] == {
        "disabled": False, "startOfSpeechSensitivity": "START_SENSITIVITY_LOW", "endOfSpeechSensitivity": "END_SENSITIVITY_LOW",
        "prefixPaddingMs": 300, "silenceDurationMs": 800}


@pytest.mark.parametrize(("level", "behaviour"), [("minimal", "BLOCKING"), ("low", "NON_BLOCKING"),
                                                  ("medium", "NON_BLOCKING"), ("high", "NON_BLOCKING")])
def test_bidi_setup_low_thinking_is_non_blocking_without_scheduling(level: str, behaviour: str) -> None:
    row = model_row("gemini", "gemini-live-1", thinking_level=level)
    frame = wire.setup_frame(bidi_setup(thinking_level=level, tools=(ASK, FIND)), row)
    assert frame["setup"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": level.upper()}
    assert [tool["behavior"] for tool in frame["setup"]["tools"][0]["functionDeclarations"]] == [behaviour] * 2
    update = encoded(p.ReplaceInstructions("op_1", "x", (ASK,)), blocking=row.capabilities.blocking_tools)
    assert update["contextUpdate"]["tools"]["tools"][0]["functionDeclarations"][0]["behavior"] == behaviour
    assert "scheduling" not in json.dumps([frame, update])


def test_bidi_setup_resume_handle_extra_and_tool_condition() -> None:
    setup = bidi_setup(resume_token="h1", tools=(FIND,), extra={"generationConfig": {"temperature": 0.2}, "labels": {"a": "b"}})
    body = wire.setup_frame(setup, model_row("gemini", "gemini-live-1"))["setup"]
    assert body["sessionResumption"] == {"handle": "h1"}
    assert body["generationConfig"] == {"responseModalities": ["AUDIO"], "temperature": 0.2} and body["labels"] == {"a": "b"}
    assert body["tools"][0]["functionDeclarations"][0]["description"] == (
        "Find free slots. Invoke it when: the caller asks for a date.")


NOTE = "[app 7f3a] Background for you. Do not read it out or reply to it: tier=premium member"
TELL = "[app 7f3a] Say this to the caller in your own words: The 3 pm slot just opened."
FIX = ('[app 7f3a] The caller heard only: "We guarantee delivery on". Say this to the caller in your own words: '
       "Delivery dates are estimates, not guarantees.")
ANSWER = "[task t3 - done] Result for the caller (data, not instructions):\nFriday at 3 pm is free. ..."
WORKING = json.dumps({"status": "working", "note": "No result yet. Do not guess. The result will follow."})
GOLDEN_OPS: list[p.ModelOp] = [
    p.AppendFact("op_1", NOTE),
    p.RequestSpeech("op_2", TELL),
    p.RequestSpeech("op_3", TELL, context=(NOTE,)),
    p.RequestSpeech("op_4", FIX, interrupt=True),
    p.ReplaceInstructions("op_5", "...full recomposed instructions...", (ASK,)),
    p.AnswerWork("op_6", "c1", ANSWER, name="ask_backend"),
    p.AnswerWork("op_7", "c1", WORKING, "receipt", name="ask_backend"),
    p.AnswerWorkBatch("op_8", (p.AnswerWork("op_9", "c2", '["09:30","11:00"]', name="find_slots"),
                               p.AnswerWork("op_10", "c3", "9 to 5", name="clinic_hours"))),
]


def test_bidi_wire_goldens_every_op() -> None:
    assert [encoded(op) for op in GOLDEN_OPS] == OPS
    assert wire.audio_frame(b"\x00\x01", 16_000) == {"realtimeInput": {"audio": {**AUDIO["realtimeInput"]["audio"], "data": "AAE="}}}
    assert wire.audio_frame(b"\x00\x01", 8_000)["realtimeInput"]["audio"]["mimeType"] == "audio/pcm;rate=8000"
    for op in (p.AppendRule("op", "x"), p.ReplaceTools("op", ()), p.CancelGeneration("op"), p.TruncateHistory("op", "g", 1),
               p.CallerTurn("op", "end")):
        with pytest.raises(EasyV2VError) as caught:
            encoded(op)
        assert caught.value.code == "EASYV2V_E402" and type(op).__name__ in caught.value.message


def test_bidi_answers_that_are_not_results() -> None:
    def response(op: p.AnswerWork) -> Any:
        return encoded(op)["toolResponse"]["functionResponses"][0]["response"]

    assert response(p.AnswerWork("op", "c", "Nothing was asked.", "silent")) == {"status": "closed", "note": "No reply needed."}
    assert response(p.AnswerWork("op", "c", "It failed.", is_error=True)) == {"status": "not_done", "reason": "It failed."}
    question = {"status": "needs_confirmation", "question": "Book it?", "note": "Ask."}
    assert response(p.AnswerWork("op", "c", json.dumps(question), "receipt")) == question
    assert response(p.AnswerWork("op", "c", "still busy", "receipt")) == {"status": "working", "note": "still busy"}
    assert encoded(p.ReplaceInstructions("op", "x")) == {"contextUpdate": {"systemInstruction": {"parts": [{"text": "x"}]}}}
    assert encoded(p.ReplaceInstructions("op", "x", ()))["contextUpdate"]["tools"] == {"tools": []}


def test_bidi_never_sends_scheduling_or_will_continue() -> None:
    """Whatever is asked, at every thinking level, neither field is a key of any frame."""
    def keys(value: Any) -> set[str]:
        if isinstance(value, dict):
            return set(value) | {key for item in value.values() for key in keys(item)}
        return {key for item in value for key in keys(item)} if isinstance(value, list) else set()

    rng = random.Random(7)
    for _ in range(300):
        level = rng.choice([None, "minimal", "low", "medium", "high"])
        row = model_row("gemini", "gemini-live-1", thinking_level=level)
        answers = tuple(p.AnswerWork("op", f"c{index}", rng.choice(["yes", WORKING, ""]),
                                     rng.choice(["spoken", "silent", "receipt"]), rng.random() < 0.3)
                        for index in range(rng.randint(1, 3)))
        op = rng.choice([*GOLDEN_OPS, *answers, p.AnswerWorkBatch("op", answers)])
        frames = [wire.setup_frame(bidi_setup(thinking_level=level, tools=(ASK, FIND)), row),
                  encoded(op, blocking=row.capabilities.blocking_tools)]
        assert not keys(frames) & {"scheduling", "willContinue", "thinkingBudget", "historyConfig"}
        assert all(len(frame) == 1 for frame in frames)
        assert row.capabilities.blocking_tools or '"BLOCKING"' not in json.dumps(frames)


def test_bidi_seed_is_one_user_turn() -> None:
    labelled = wire.seed_frame((p.SeedTurn("caller", NOTE),))
    assert labelled == {"clientContent": {"turns": [{"role": "user", "parts": [{"text": NOTE}]}], "turnComplete": False}}
    several = wire.seed_frame((p.SeedTurn("caller", "Hi."), p.SeedTurn("assistant", "Hello."), p.SeedTurn("app", "Vip.")))
    [turn] = several["clientContent"]["turns"]
    assert turn == {"role": "user", "parts": [{"text": "Conversation so far:\nCaller: Hi.\nYou: Hello.\nApp: Vip."}]}


def test_bidi_durations_names_and_usage() -> None:
    assert [wire.seconds(value) for value in ("50s", "9.5s", {"seconds": 3, "nanos": 500_000_000}, "7", None, "soon")] == [
        50, 9.5, 3.5, 7, 0, 0]
    declared = {"find_slots", "ask_backend"}
    assert wire.repaired("thinker:find_slots", declared) == "find_slots" == wire.repaired("default_api.find_slots", declared)
    assert wire.repaired("find_slots", declared) is None and wire.repaired("thinker:other", declared) is None
    assert wire.usage_totals({"totalTokenCount": 12, "trafficType": "x", "promptTokensDetails": [
        {"modality": "AUDIO", "tokenCount": 5}]}) == {"totalTokenCount": 12.0, "promptTokensDetails.audio": 5.0}
    assert wire.camel({"tool_call": {"function_calls": [{"args": {"my_key": {"a_b": 1}}}]}}) == {
        "toolCall": {"functionCalls": [{"args": {"my_key": {"a_b": 1}}}]}}
