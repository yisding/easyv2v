"""The Live Interactions adapter: pure encoding first, then the link over its fake server."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

import pytest
from websockets.asyncio.server import ServerConnection, serve

from easyv2v._clock import now
from easyv2v.audio.formats import AudioFormat
from easyv2v.errors import EasyV2VError
from easyv2v.models import gemini_li as li, protocol as p
from easyv2v.models.gemini_li import GeminiDuplex
from easyv2v.models.table import model_row
from easyv2v.testing.script import Fault, Reaction, Rule, Trigger
from tests.fakes.gemini_bidi_server import Line, speech
from tests.fakes.gemini_li_server import FakeLiveInteractionsServer
from tests.fakes.memory_socket import MemoryConnector, MemorySocket
from tests.foundation.spec import SPEC
from tests.support import make_setup

virtual = pytest.mark.virtual_time

ASK = p.ToolDecl("ask_backend", "...", {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]})
FIND = p.ToolDecl("find_slots", "Find free slots.", {"type": "object", "properties": {}})
UPDATE_REFUSED = "This mid-session tools update is not supported for this model."


def spec_lines() -> list[dict[str, Any]]:
    section = SPEC.read_text(encoding="utf-8").partition("\n### 7.5 ")[2].partition("\n### ")[0]
    return [json.loads(line) for line in section.splitlines() if line.startswith('{"')]


CREATE, CONNECT, AUDIO, UPDATE, RESULT, COMPLETE = spec_lines()


def duplex_setup(**fields: Any) -> p.SessionSetup:
    return make_setup(**{"model": "gemini-live-duplex-1", "instructions": "...", "input_format": AudioFormat("pcm16", 16_000),
                         "tools": (ASK,), "has_agent": True, "eagerness": None, "thinking_level": "low", **fields})


def no_tap(direction: str, frame: Mapping[str, Any]) -> None:
    pass


@asynccontextmanager
async def calling(server: FakeLiveInteractionsServer, conn: int = 1, **fields: Any) -> AsyncIterator[Line]:
    link = await GeminiDuplex(api_key="test", connector=server.connector).connect(duplex_setup(**fields), tap=no_tap, conn=conn)
    line = Line(link)
    try:
        yield line
    finally:
        await line.close()


async def reported(*frames: Mapping[str, Any]) -> list[p.ModelEvent]:
    """What the adapter makes of these server events, apart from the start and the endless audio."""
    async def provider(sock: MemorySocket) -> None:
        await sock.recv()
        await sock.send({"event_type": "interaction.created", "interaction_id": "int_1"})
        for frame in frames:
            await sock.send(frame)
        while True:
            await sock.recv()

    connector = MemoryConnector(provider)
    link = await GeminiDuplex(api_key="test", connector=connector).connect(duplex_setup(), tap=no_tap, conn=1)
    line = Line(link)
    await line.settle()
    events = list(line.events)
    connector.servers[0].drop()
    await line.ended()
    await connector.aclose()
    assert events[0] == p.ResumeToken("int_1")
    return events[1:]


def on(kind: Any, *reactions: Reaction) -> Rule:
    return Rule(Trigger(kind), reactions)


def error_event(message: str = "no", **error: Any) -> dict[str, Any]:
    return {"event_type": "error", "error": {"message": message, **error}}


def call_event(id: str, name: str = "ask_backend", **rest: Any) -> dict[str, Any]:
    return {"event_type": "function_call", "call_id": id, "name": name, **rest}


# ---- encoding ---------------------------------------------------------------------------------------------------

def test_li_create_golden() -> None:
    event = li.create_event(duplex_setup(voice="Fola", seed=(p.SeedTurn("caller", "..."), p.SeedTurn("assistant", "..."))))
    assert event == CREATE
    config = event["generation_config"]                    # the same, said in words
    assert config["speech_config"] == [{"voice": "Fola", "language": "en-US"}] and config["thinking_level"] == "low"
    assert event["store"] is False and event["input_mode"] == "silent"


@pytest.mark.parametrize(("language", "sent"), [(None, "en-US"), ("en", "en-US"), ("de", "de"), ("pt-BR", "pt-BR")])
def test_li_voice_language_follows_the_session(language: str | None, sent: str) -> None:
    event = li.create_event(duplex_setup(voice="Fola", language=language))
    assert event["generation_config"]["speech_config"] == [{"voice": "Fola", "language": sent}]


def test_li_create_without_seed_voice_or_tools() -> None:
    event = li.create_event(duplex_setup(tools=(), thinking_level=None, extra={"generation_config": {"temperature": 0.1}}))
    assert event == {"event_type": "interaction.create", "model": "models/gemini-live-duplex-1", "store": False,
                     "system_instruction": "...", "generation_config": {"temperature": 0.1}}
    assert li.create_event(duplex_setup(seed=(p.SeedTurn("app", "x"),)))["input"][0]["type"] == "user_input"


def test_li_wire_goldens_every_op() -> None:
    assert li.connect_event("int_abc") == CONNECT and li.audio_event(b"\0\1") == {**AUDIO, "data": "AAE="}
    assert li.op_events(p.ReplaceTools("op", (ASK,)), {}) == [UPDATE]
    answer = p.AnswerWork("op", "c1", RESULT["result"]["result"], name="ask_backend")
    assert li.op_events(answer, {}) == [RESULT]
    batch = p.AnswerWorkBatch("op", (answer, p.AnswerWork("op", "c2", "It failed.", is_error=True),
                                     p.AnswerWork("op", "c3", "Nothing.", "silent", name="find_slots")))
    first, second, third = li.op_events(batch, {"c2": "find_slots"})
    assert first == RESULT and second == {"event_type": "function_result", "call_id": "c2", "name": "find_slots", "is_error": True,
                                          "result": {"status": "not_done", "reason": "It failed."}}
    assert third["result"] == {"status": "closed", "note": "No reply needed."} and third["is_error"] is False


# ---- what an event means ----------------------------------------------------------------------------------------

@virtual
async def test_li_transcripts_belong_to_their_speaker() -> None:
    def start(id: str, source: str) -> dict[str, Any]:
        return {"event_type": "output.transcript.start", "transcript_id": id, "source": source}

    def delta(id: str, text: str, kind: str = "final") -> dict[str, Any]:
        return {"event_type": "output.transcript.delta", "transcript_id": id, "text": text, "transcription_type": kind}

    events = await reported(start("t1", "USER"), start("t2", "model"), delta("t1", "I wa", "interim"), delta("t2", "Sure. "),
                            delta("t1", "", "interim"), delta("t1", "I want"), delta("t2", ""))
    assert events == [p.Transcript("caller", "I wa", replace_tail=True), p.Transcript("assistant", "Sure. "),
                      p.Transcript("caller", "", replace_tail=True), p.Transcript("caller", "I want")]


@virtual
async def test_li_duplicate_call_id_one_workcall() -> None:
    events = await reported(call_event("c1", arguments={"request": "a slot"}), call_event("c1", arguments={"request": "a slot"}),
                            call_event("c2", "find_slots"), call_event("c3", "find_slots", arguments='{"day": "Friday"}'))
    calls = [event for event in events if isinstance(event, p.WorkCall)]
    assert [(call.work_id, call.kind, call.request, dict(call.arguments), call.siblings) for call in calls] == [
        ("c1", "handoff", "a slot", {"request": "a slot"}, ()), ("c2", "tool", None, {}, ()),
        ("c3", "tool", None, {"day": "Friday"}, ())]


async def test_li_frames_batches_binary_duplicates() -> None:
    """T43: one event or a batch, as text or as binary, over a real socket, and a repeated call_id."""
    pcm = base64.b64encode(speech("hi")).decode()
    frames: list[tuple[bool, dict[str, Any]]] = [
        (True, {"event_type": "interaction.created", "interaction_id": "int_1"}),
        (False, {"events": [{"event_type": "output.audio.start", "mime_type": "audio/pcm;rate=24000", "stream_id": "s"},
                            {"event_type": "output.audio.append", "stream_id": "s", "data": pcm}, call_event("c1"), call_event("c2")]}),
        (True, {"events": [call_event("c2"), {"event_type": "step.start"}, {"event_type": "output.audio.append", "data": pcm}]}),
        (False, call_event("c1")), (True, call_event("c3"))]
    seen: list[Any] = []

    async def provider(sock: ServerConnection) -> None:
        assert sock.request is not None
        seen.extend([sock.request.path, sock.request.headers["x-goog-api-key"], sock.request.headers["api-revision"],
                     json.loads(await sock.recv())["event_type"]])
        for binary, frame in frames:
            text = json.dumps(frame)
            await sock.send(text.encode() if binary else text)
        while json.loads(await sock.recv())["event_type"] != "interaction.complete":
            pass
        await sock.send(json.dumps({"event_type": "interaction.completed"}).encode())

    async with serve(provider, "127.0.0.1", 0) as listening:
        port = next(iter(listening.sockets)).getsockname()[1]
        model = GeminiDuplex(api_key="k", base_url=f"http://127.0.0.1:{port}")
        link = await model.connect(duplex_setup(), tap=no_tap, conn=1)
        events: list[p.ModelEvent] = []
        async for event in link.events():
            events.append(event)
            if isinstance(event, p.WorkCall) and event.work_id == "c3":
                await link.close()
    assert seen == ["/v1beta/interactions/live", "k", "2026-05-20", "interaction.create"]
    assert [type(event).__name__ for event in events] == [
        "ResumeToken", "AudioOut", "WorkCall", "WorkCall", "AudioOut", "WorkCall", "Disconnected"]
    assert [event.siblings for event in events if isinstance(event, p.WorkCall)] == [("c2",), ("c1",), ()]
    assert all(event.generation is None and event.pcm == speech("hi") for event in events if isinstance(event, p.AudioOut))


@virtual
async def test_li_error_code_shapes() -> None:
    """Before `created` the shape decides about a retry; after it one request was refused and the session goes on."""
    cases: list[tuple[dict[str, Any], str]] = [
        ({"code": "invalid_argument"}, "E302"), ({"code": "PERMISSION_DENIED"}, "E302"), ({"code": 3}, "E302"), ({"code": 16}, "E302"),
        ({"code": 400, "status": "INVALID_ARGUMENT"}, "E302"), ({"status": "NOT_FOUND"}, "E302"), ({"code": 13}, "E301"),
        ({"code": "internal"}, "E301"), ({"code": "rate_limit_exceeded"}, "E301"), ({"code": 429, "status": "RESOURCE_EXHAUSTED"}, "E301"),
        ({"flat": {"code": "NOT_FOUND"}}, "E302"), ({"flat": {"status": "UNAVAILABLE"}}, "E301")]
    for error, expected in cases:
        async def provider(sock: MemorySocket, error: dict[str, Any] = error) -> None:
            await sock.recv()
            flat = {"event_type": "error", "message": "the reason", **error.get("flat", {})}
            await sock.send(flat if "flat" in error else error_event("the reason", **error))
            await sock.recv()

        connector = MemoryConnector(provider)
        with pytest.raises(EasyV2VError, match="the reason") as caught:
            await GeminiDuplex(api_key="test", connector=connector).connect(duplex_setup(), tap=no_tap, conn=1)
        assert caught.value.code == f"EASYV2V_{expected}", error
        await connector.aclose()

    assert await reported(error_event("no", code="invalid_argument"), error_event("no", code=3),
                          error_event("no", status="INVALID_ARGUMENT"), {"event_type": "error"},
                          {"event_type": "error", "error": "it broke"}, {"event_type": "error", "code": 7, "message": "flat"}) == [
        p.Notice("invalid_argument", "no"), p.Notice("3", "no"), p.Notice("INVALID_ARGUMENT", "no"), p.Notice(None, ""),
        p.Notice(None, "it broke"), p.Notice("7", "flat")]
    [last] = await reported(error_event("slow down", code=429))
    assert isinstance(last, p.Disconnected) and (last.kind, last.retry) == ("transient", "backoff")


@virtual
async def test_li_usage_and_ends() -> None:
    usage = {"total_tokens": 12, "input_tokens_by_modality": [{"modality": "audio", "tokens": 5}]}
    status = {"event_type": "interaction.status_update", "status": "in_progress", "usage": usage}
    [first] = await reported(status)
    assert isinstance(first, p.Usage) and first.totals["total_tokens"] == 12
    for event, kind, retry in (({**status, "status": "failed"}, "transient", "backoff"),
                               ({"event_type": "interaction.completed", "usage": usage}, "closed", "never"),
                               ({"event_type": "interaction.cancelled"}, "closed", "never"),
                               ({"event_type": "interaction.canceled"}, "closed", "never")):
        last = (await reported(event))[-1]
        assert isinstance(last, p.Disconnected) and (last.kind, last.retry) == (kind, retry), event


# ---- the link ---------------------------------------------------------------------------------------------------

@virtual
async def test_li_created_emits_resume_token() -> None:
    server = FakeLiveInteractionsServer()
    async with calling(server) as line:
        await line.run(0.5)
        assert line.events[0] == p.ResumeToken(next(iter(server.interactions))) and len(line.of(p.ResumeToken)) == 1
    await server.connector.aclose()


@virtual
async def test_li_connect_same_id_no_new_audio_start() -> None:
    server = FakeLiveInteractionsServer([on("answer", Reaction("say", "Friday is free."))])
    async with calling(server) as line:
        await line.run(1.5, saying="friday")
        [work] = line.of(p.WorkCall)
        [token] = line.of(p.ResumeToken)
        server.sock.drop(1006)
        assert (await line.ended()).retry == "now"
        async with calling(server, conn=2, resume_token=token.token) as again:
            assert server.controls[-1] == {"event_type": "interaction.connect", "id": token.token}
            again.link.submit(p.AnswerWork("op_1", work.work_id, "Friday.", name=work.tool))      # the call is still open there
            await again.until(lambda: "free." in again.spoken())   # audio is understood although no output.audio.start came
            assert again.of(p.ResumeToken) == []
        with pytest.raises(EasyV2VError) as caught:                # completed by the close: gone for good
            await GeminiDuplex(api_key="test", connector=server.connector).connect(
                duplex_setup(resume_token=token.token), tap=no_tap, conn=3)
        assert caught.value.code == "EASYV2V_E302"
    await server.connector.aclose()


@virtual
async def test_li_update_has_no_ack_and_refusal_is_op_rejected() -> None:
    server = FakeLiveInteractionsServer()
    async with calling(server) as line:
        line.link.submit(p.ReplaceTools("op_1", (ASK, FIND)))
        await line.run(1.0)
        assert server.call.interaction.tools == ("ask_backend", "find_slots")
        assert not line.of(p.OpAcked) and not line.of(p.OpRejected) and not line.of(p.Notice)
        line.link.submit(p.ReplaceTools("op_2", (ASK,)))
        await server.push(error_event(UPDATE_REFUSED, code="invalid_argument"), error_event(UPDATE_REFUSED, code="invalid_argument"))
        await line.run(0.2)
        assert line.of(p.OpRejected) == [p.OpRejected("op_2", "invalid_argument", UPDATE_REFUSED)]
        assert line.of(p.Notice) == [p.Notice("invalid_argument", UPDATE_REFUSED)]      # nothing left that it could mean
        line.link.submit(p.AnswerWork("op_3", "never_called", "x", name="find_slots"))
        await line.run(0.2)
        assert [event.op_id for event in line.of(p.OpRejected)] == ["op_2", "op_3"]
        assert not line.of(p.Disconnected)
    await server.connector.aclose()


@virtual
async def test_li_continuous_audio_or_session_ends() -> None:
    server = FakeLiveInteractionsServer()
    async with calling(server) as line:
        await line.run(90.0)                                       # zeros count as audio
        assert not line.of(p.Disconnected)
        heard = sum(event.samples for event in line.of(p.AudioOut))
        assert heard / 24_000 == pytest.approx(90.0, abs=0.3)      # the model's audio is continuous too
        last = await line.ended()                                  # nothing is sent any more
        assert (last.kind, last.retry) == ("closed", "never") and now() == pytest.approx(150.0, abs=0.5)
    await server.connector.aclose()


@virtual
async def test_li_audio_between_utterances_is_below_the_silence_floor() -> None:
    server = FakeLiveInteractionsServer([on("caller", Reaction("say", "Good morning to you."))])
    floor = model_row("gemini", "gemini-live-duplex-1").capabilities.silence_floor
    async with calling(server) as line:
        await line.run(1.0, saying="hi")
        await line.run(5.0)
        levels = [event.rms for event in line.of(p.AudioOut)]
        assert line.spoken() == "Good morning to you."
        assert 0 < levels[-1] < floor and max(levels) > 0.01 and levels[0] == 0
        assert not line.of(p.GenerationEnded) and not line.of(p.ModelIdle)
        assert {event.generation for event in line.of(p.AudioOut)} == {None}
    await server.connector.aclose()


@virtual
async def test_li_text_ops_raise_e402() -> None:
    server = FakeLiveInteractionsServer()
    async with calling(server) as line:
        for op in (p.AppendRule("op", "x"), p.AppendFact("op", "x"), p.RequestSpeech("op", "x"), p.ReplaceInstructions("op", "x"),
                   p.CancelGeneration("op"), p.TruncateHistory("op", "g", 1), p.CallerTurn("op", "start")):
            with pytest.raises(EasyV2VError) as caught:
                line.link.submit(op)
            assert caught.value.code == "EASYV2V_E402"
        await line.settle()
        assert [frame["event_type"] for frame in server.controls] == ["interaction.create"]
    await server.connector.aclose()


@virtual
async def test_li_close_completes_the_interaction() -> None:
    """Silence is billed until then. A server that does not confirm cannot hold the session up."""
    server = FakeLiveInteractionsServer()
    async with calling(server) as line:
        await line.run(0.5)
    assert server.controls[-1] == COMPLETE
    assert line.of(p.Usage) and (await line.ended()).usage_confirmed
    await server.connector.aclose()

    async def provider(sock: MemorySocket) -> None:
        await sock.recv()
        await sock.send({"event_type": "interaction.created", "interaction_id": "int_1"})
        while True:
            await sock.recv()

    connector = MemoryConnector(provider)
    link = await GeminiDuplex(api_key="test", connector=connector).connect(duplex_setup(), tap=no_tap, conn=1)
    line, began = Line(link), now()
    await link.close(timeout_s=1.5)
    assert 0.5 <= now() - began <= 1.6                             # it waited, and kept its deadline
    last = await line.ended()
    assert (last.kind, last.retry, last.usage_confirmed) == ("closed", "never", False)
    await connector.aclose()


@virtual
async def test_li_requires_reconnection_is_going_away() -> None:
    server = FakeLiveInteractionsServer(faults=[Fault("go_away", at_s=1.0, ms=500)])
    async with calling(server) as line:
        await line.run(2.0)
        assert line.of(p.GoingAway) == [p.GoingAway(0.0, "requires_reconnection")]
        assert (await line.ended()).retry == "now"
    await server.connector.aclose()


@virtual
@pytest.mark.parametrize(("code", "kind", "retry"), [
    (1000, "closed", "never"), (1006, "transient", "now"), (1007, "transient", "now"), (1011, "transient", "backoff"),
    *((code, "refused", "never") for code in (1002, 1003, 1008, 1009, 1010))])
async def test_li_close_codes(code: int, kind: str, retry: str) -> None:
    server = FakeLiveInteractionsServer()
    async with calling(server) as line:
        await line.run(0.2)
        server.sock.drop(code, "gone")
        last = await line.ended()
        assert (last.kind, last.retry) == (kind, retry) and "gone" in last.reason
        assert last.resumable is (code != 1007)
    await server.connector.aclose()


@virtual
async def test_li_sends_nothing_after_the_goodbye() -> None:
    sent: list[str] = []

    async def provider(sock: MemorySocket) -> None:        # never confirms the goodbye
        await sock.recv()
        await sock.send({"event_type": "interaction.created", "interaction_id": "int_1"})
        while True:
            sent.append((await sock.recv())["event_type"])

    connector = MemoryConnector(provider)
    link = await GeminiDuplex(api_key="test", connector=connector).connect(duplex_setup(), tap=no_tap, conn=1)
    closing = asyncio.create_task(link.close(timeout_s=2.0))
    await asyncio.sleep(0.1)
    link.submit(p.ReplaceTools("op_1", (ASK,)))
    link.push_audio(bytes(640))
    with pytest.raises(EasyV2VError):                      # an op this wire does not have is still a mistake
        link.submit(p.AppendFact("op_2", "x"))
    await closing
    assert sent == ["interaction.complete"]
    await connector.aclose()


@virtual
async def test_li_1007_after_created_asks_for_a_new_interaction() -> None:
    server = FakeLiveInteractionsServer()
    async with calling(server) as line:
        line.link.submit(p.ReplaceTools("op_1", (ASK,)))
        await line.settle()
        server.sock.drop(1007, "bad")
        assert await line.ended() == p.Disconnected("transient", "bad", "now", last_op_id="op_1", resumable=False)
    await server.connector.aclose()


@virtual
@pytest.mark.parametrize("fields", [
    {"extra": {"store": True}}, {"extra": {"generation_config": {"thinking_level": "minimal"}}},
    {"extra": {"generation_config": {"speech_config": {"voice": "Fola"}}}},
    {"extra": {"generation_config": {"audio_config": {"turn_detection": {}}}}}])
async def test_li_fake_refuses_what_the_model_refuses(fields: dict[str, Any]) -> None:
    server = FakeLiveInteractionsServer()
    with pytest.raises(EasyV2VError) as caught:
        await GeminiDuplex(api_key="test", connector=server.connector).connect(duplex_setup(**fields), tap=no_tap, conn=1)
    assert caught.value.code == "EASYV2V_E302"
    await server.connector.aclose()


@pytest.mark.parametrize(("fields", "code"), [
    ({"thinking_level": "minimal"}, "E110"), ({"input_format": AudioFormat("mulaw", 8_000)}, "E103"), ({"manual_turns": True}, "E103")])
def test_gemini_duplex_check_refuses(fields: dict[str, Any], code: str) -> None:
    with pytest.raises(EasyV2VError) as caught:
        GeminiDuplex(api_key="k").check(duplex_setup(**fields))
    assert caught.value.code == f"EASYV2V_{code}"


@virtual
async def test_li_connect_waits_for_created() -> None:
    server = FakeLiveInteractionsServer([on("caller", Reaction("say", "Hello."))], [Fault("slow_start", ms=600)])
    connecting = asyncio.create_task(GeminiDuplex(api_key="test", connector=server.connector).connect(
        duplex_setup(), tap=no_tap, conn=1))
    await asyncio.sleep(0.3)
    assert not connecting.done()
    line = Line(await connecting)
    await line.run(1.5, saying="hi")
    await line.until(lambda: "Hello." in line.spoken())
    assert line.said("caller") == "hi"
    await line.close()
    await server.connector.aclose()
