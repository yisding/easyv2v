"""Attempts to break the two Gemini links: races with a withdrawal, malformed calls, stalled sockets, odd orders."""

from __future__ import annotations

import asyncio
import base64
import random
from collections.abc import Mapping
from typing import Any

import pytest

from easyv2v._clock import now
from easyv2v.audio.formats import AudioFormat
from easyv2v.errors import EasyV2VError
from easyv2v.models import protocol as p
from easyv2v.models.gemini_bidi import GeminiLive
from easyv2v.models.gemini_li import GeminiDuplex
from easyv2v.models.table import voice_model
from easyv2v.testing.script import Fault
from tests.fakes.gemini_bidi_server import FakeBidiServer, Line, speech
from tests.fakes.gemini_li_server import FakeLiveInteractionsServer
from tests.fakes.memory_socket import MemoryConnector, MemorySocket
from tests.support import make_setup

virtual = pytest.mark.virtual_time

SCHEMA = {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]}
ASK = p.ToolDecl("ask_backend", "Ask the backend.", SCHEMA)
FIND = p.ToolDecl("find_slots", "Find free slots.", {"type": "object", "properties": {}})
HOURS = p.ToolDecl("clinic_hours", "The opening hours.", {"type": "object", "properties": {}})
NOTE = "[app 7f3a] Background for you. Do not read it out or reply to it: tier=premium"


def no_tap(direction: str, frame: Mapping[str, Any]) -> None:
    pass


def bidi_setup(**fields: Any) -> p.SessionSetup:
    return make_setup(**{"model": "gemini-live-1", "instructions": "You are a receptionist.",
                         "input_format": AudioFormat("pcm16", 16_000), "tools": (ASK, FIND, HOURS), "has_agent": True,
                         "eagerness": None, "end_silence_ms": 800, **fields})


def duplex_setup(**fields: Any) -> p.SessionSetup:
    return make_setup(**{"model": "gemini-live-duplex-1", "instructions": "...", "input_format": AudioFormat("pcm16", 16_000),
                         "tools": (ASK,), "has_agent": True, "eagerness": None, "thinking_level": "low", **fields})


async def bidi(server: FakeBidiServer, **fields: Any) -> Line:
    return Line(await GeminiLive(api_key="test", connector=server.connector).connect(bidi_setup(**fields), tap=no_tap, conn=1))


def content(**fields: Any) -> dict[str, Any]:
    return {"serverContent": fields}


def audio(word: str = "hello") -> dict[str, Any]:
    return {"parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(speech(word)).decode()}}]}


def calls(*made: tuple[str, str], args: Any = None) -> dict[str, Any]:
    return {"toolCall": {"functionCalls": [{"id": id, "name": name, "args": {} if args is None else args} for id, name in made]}}


def responses(server: FakeBidiServer) -> list[list[str]]:
    """The call ids of every toolResponse that reached the server."""
    return [[answer["id"] for answer in frame["toolResponse"]["functionResponses"]]
            for frame in server.controls if "toolResponse" in frame]


# ---- a withdrawal races an answer ---------------------------------------------------------------------------------

@virtual
async def test_bidi_answer_that_races_a_withdrawal_is_never_written() -> None:
    """The withdrawal has reached the link and not yet its reader: the answer the session submits meanwhile stays here."""
    server = FakeBidiServer()
    line = await bidi(server)
    await server.push(calls(("c1", "find_slots")))
    await line.settle()
    server.call.open["c1"] = "find_slots"
    server.call._withdraw()                                # the fake fails the test on a response to c1 from here on
    for _ in range(20):
        await asyncio.sleep(0)
        if line.of(p.WorkWithdrawn):                       # the reader is one step behind the link at best
            break
    line.link.submit(p.AnswerWork("op_1", "c1", "9:30", name="find_slots"))
    await line.settle()
    assert line.of(p.WorkWithdrawn) == [p.WorkWithdrawn(("c1",))]
    assert responses(server) == []
    assert line.of(p.OpRejected) == [p.OpRejected("op_1", "work_withdrawn", "the provider withdrew call c1")]
    assert not line.of(p.Disconnected)
    await line.close()
    await server.connector.aclose()                        # raises if the fake saw a response to a cancelled id


@virtual
async def test_bidi_answer_submitted_in_the_step_of_the_withdrawal_frame() -> None:
    """Stricter: nobody has read the WorkWithdrawn yet when the answer is submitted."""
    server = FakeBidiServer()
    link = await GeminiLive(api_key="test", connector=server.connector).connect(bidi_setup(), tap=no_tap, conn=1)
    await server.push(calls(("c1", "find_slots")), {"toolCallCancellation": {"ids": ["c1"]}})
    server.call.withdrawn.add("c1")
    for _ in range(50):                                    # the pump decodes; events() has no reader at all
        await asyncio.sleep(0)
    link.submit(p.AnswerWork("op_1", "c1", "9:30", name="find_slots"))
    line = Line(link)
    await line.settle()
    assert responses(server) == []
    assert [type(event).__name__ for event in line.events] == ["ModelIdle", "WorkCall", "WorkWithdrawn", "OpRejected"]
    await line.close()
    await server.connector.aclose()


@virtual
async def test_bidi_batch_keeps_the_live_answers_and_drops_the_withdrawn() -> None:
    server = FakeBidiServer()
    line = await bidi(server)
    await server.push(calls(("c1", "find_slots"), ("c2", "clinic_hours")), {"toolCallCancellation": {"ids": ["c2"]}})
    await line.settle()
    server.call.open["c1"] = "find_slots"
    server.call.withdrawn.add("c2")
    batch = p.AnswerWorkBatch("op_1", (p.AnswerWork("op_2", "c1", "9:30"), p.AnswerWork("op_3", "c2", "9 to 5")))
    line.link.submit(batch)
    await line.settle()
    assert responses(server) == [["c1"]]
    assert [event.op_id for event in line.of(p.OpRejected)] == ["op_3"]
    line.link.submit(p.AnswerWorkBatch("op_4", (p.AnswerWork("op_5", "c2", "again"),)))       # nothing of it is left
    await line.settle()
    assert responses(server) == [["c1"]]
    assert [event.op_id for event in line.of(p.OpRejected)] == ["op_3", "op_4"]
    await line.close()
    await server.connector.aclose()


@virtual
async def test_bidi_withdrawal_of_an_unknown_or_answered_id_changes_nothing() -> None:
    server = FakeBidiServer()
    line = await bidi(server)
    await server.push(calls(("c1", "find_slots")))
    await line.settle()
    server.call.open["c1"] = "find_slots"
    line.link.submit(p.AnswerWork("op_1", "c1", "9:30"))
    await line.settle()
    await server.push({"toolCallCancellation": {"ids": ["c1", "never_seen"]}}, {"toolCallCancellation": {}})
    await line.settle()
    assert responses(server) == [["c1"]] and not line.of(p.OpRejected)
    assert line.of(p.WorkWithdrawn) == [p.WorkWithdrawn(("c1", "never_seen")), p.WorkWithdrawn(())]
    await line.close()
    await server.connector.aclose()


# ---- malformed calls ------------------------------------------------------------------------------------------------

@virtual
@pytest.mark.parametrize("args", [["a", "list"], "a string", 7, None])
async def test_bidi_call_with_arguments_that_are_no_object_is_still_reported(args: Any) -> None:
    """A BLOCKING call that is never reported is never answered, and the model waits for ever."""
    server = FakeBidiServer()
    line = await bidi(server)
    await server.push({"toolCall": {"functionCalls": [{"id": "c1", "name": "find_slots", "args": args},
                                                      {"id": "c2", "name": "ask_backend", "args": {"request": 5}},
                                                      {"id": 3, "name": "clinic_hours"}]}})
    await line.settle()
    made = line.of(p.WorkCall)
    assert [(call.work_id, call.kind, call.tool, dict(call.arguments), call.request) for call in made] == [
        ("c1", "tool", "find_slots", {}, None), ("c2", "handoff", "ask_backend", {"request": 5}, None),
        ("3", "tool", "clinic_hours", {}, None)]
    assert made[0].siblings == ("c2", "3")
    await line.close()
    await server.connector.aclose()


@virtual
async def test_li_call_with_arguments_that_are_no_object_is_still_reported() -> None:
    async def provider(sock: MemorySocket) -> None:
        await sock.recv()
        await sock.send({"event_type": "interaction.created", "interaction_id": "int_1"})
        for id, arguments in (("c1", "[1, 2]"), ("c2", "{not json"), ("c3", ["x"]), ("c4", '{"day": "Friday"}')):
            await sock.send({"event_type": "function_call", "call_id": id, "name": "find_slots", "arguments": arguments})
        while True:
            await sock.recv()

    connector = MemoryConnector(provider)
    line = Line(await GeminiDuplex(api_key="test", connector=connector).connect(duplex_setup(), tap=no_tap, conn=1))
    await line.settle()
    assert [(call.work_id, dict(call.arguments)) for call in line.of(p.WorkCall)] == [
        ("c1", {}), ("c2", {}), ("c3", {}), ("c4", {"day": "Friday"})]
    connector.servers[0].drop()
    await line.ended()
    await connector.aclose()


@virtual
async def test_li_created_with_another_id_field_or_none_still_starts() -> None:
    for created, token in (({"id": "int_9"}, [p.ResumeToken("int_9")]), ({}, [])):
        async def provider(sock: MemorySocket, created: dict[str, Any] = created) -> None:
            await sock.recv()
            await sock.send({"event_type": "interaction.created", **created})
            while True:
                await sock.recv()

        connector = MemoryConnector(provider)
        line = Line(await GeminiDuplex(api_key="test", connector=connector).connect(duplex_setup(), tap=no_tap, conn=1))
        await line.settle()
        assert line.of(p.ResumeToken) == token
        connector.servers[0].drop()
        await line.ended()
        await connector.aclose()


# ---- order inside a frame, and across an interruption -----------------------------------------------------------------

@virtual
async def test_bidi_busy_comes_before_everything_else_of_its_frame() -> None:
    server = FakeBidiServer()
    line = await bidi(server)
    await server.push({"usageMetadata": {"totalTokenCount": 3}, "serverContent": {
        "inputTranscription": {"text": "hi"}, "modelTurn": audio()}})
    await line.settle()
    assert [type(event).__name__ for event in line.events] == ["ModelIdle", "Usage", "Transcript", "AudioOut"]
    await server.push(content(turnComplete=True), {"usageMetadata": {"totalTokenCount": 4}, **calls(("c1", "find_slots"))})
    await line.settle()
    assert [type(event).__name__ for event in line.events][4:] == ["GenerationEnded", "ModelIdle", "ModelIdle", "Usage", "WorkCall"]
    assert [event.idle for event in line.of(p.ModelIdle)] == [False, True, False]
    await line.close()
    await server.connector.aclose()


PIECES: dict[str, dict[str, Any]] = {
    "audio": content(modelTurn=audio("a")), "text": content(outputTranscription={"text": "a "}),
    "done": content(generationComplete=True), "cut": content(interrupted=True), "turn": content(turnComplete=True),
    "turn+busy": content(turnComplete=True, interactionStatus="IN_PROGRESS"),
    "turn+idle": content(turnComplete=True, interactionStatus="IDLE"), "heard": content(inputTranscription={"text": "x"}),
    "audio+done": content(modelTurn=audio("b"), generationComplete=True), "audio+cut": content(modelTurn=audio("c"), interrupted=True),
    "idle": content(interactionStatus="IDLE"), "busy": content(interactionStatus="IN_PROGRESS"),
    "audio+idle": content(modelTurn=audio("d"), interactionStatus="IDLE"),
    "withdrawn": {"toolCallCancellation": {"ids": ["zz"]}}, "handle": {"sessionResumptionUpdate": {"newHandle": "h", "resumable": True}}}


def check_generations(events: list[p.ModelEvent], order: list[str]) -> None:
    """Ids only grow; an ended generation gets no more audio; a generation ends once, or is cut once after it was
    complete; idle is never reported with a generation still open."""
    open_now: str | None = None
    ended: dict[str, list[str]] = {}
    newest = ""
    for event in events:
        if isinstance(event, p.AudioOut):
            assert event.generation is not None and event.generation >= newest, order
            assert event.generation not in ended, f"audio for an ended generation: {order}"
            open_now = newest = event.generation
        elif isinstance(event, p.Transcript) and event.who == "assistant" and event.generation is not None:
            assert event.generation >= newest or event.generation in ended, order
            if event.generation not in ended:
                open_now = newest = max(newest, event.generation)
        elif isinstance(event, p.GenerationEnded):
            reasons = ended.setdefault(event.generation, [])
            assert event.reason not in reasons, f"{event} twice: {order}"
            assert reasons in ([], ["complete"]), f"{event} after {reasons}: {order}"
            reasons.append(event.reason)
            open_now = None if open_now == event.generation else open_now
        elif isinstance(event, p.ModelIdle) and event.idle:
            assert open_now is None, f"idle with {open_now} open: {order}"


@virtual
async def test_bidi_random_frame_orders_keep_the_generation_rules() -> None:
    rng = random.Random(41)
    for _ in range(60):
        server = FakeBidiServer()
        line = await bidi(server)
        order = [rng.choice(list(PIECES)) for _ in range(rng.randint(5, 40))]
        await server.push(*(PIECES[name] for name in order))
        await line.settle()
        check_generations(line.events, order)
        assert not line.of(p.Disconnected)
        await line.close()
        await server.connector.aclose()


# ---- sockets that do not behave -----------------------------------------------------------------------------------------

@virtual
@pytest.mark.parametrize("duplex", [False, True])
async def test_close_keeps_its_deadline_when_the_socket_takes_nothing(duplex: bool) -> None:
    server: Any = FakeLiveInteractionsServer() if duplex else FakeBidiServer()
    model: Any = (GeminiDuplex if duplex else GeminiLive)(api_key="test", connector=server.connector)
    line = Line(await model.connect(duplex_setup() if duplex else bidi_setup(), tap=no_tap, conn=1))
    await line.run(0.2)
    server.connector.clients[0].stall()                    # a full network buffer: nothing more leaves
    line.link.submit(p.AnswerWork("op_1", "c0", "x"))
    line.link.push_audio(bytes(640))
    began = now()
    await line.link.close(timeout_s=2.0)
    assert now() - began <= 2.0 + 1e-6
    last = await line.ended()
    assert (last.kind, last.retry) == ("closed", "never")
    line.link.submit(p.AnswerWork("op_2", "c0", "x"))      # and afterwards nothing fails
    line.link.push_audio(bytes(640))
    await line.link.close(timeout_s=1.0)
    await server.connector.aclose()


@virtual
async def test_bidi_1007_names_the_op_written_last_not_the_one_queued_last() -> None:
    server = FakeBidiServer()
    line = await bidi(server)
    line.link.submit(p.AppendFact("op_1", NOTE))
    await line.settle()
    server.connector.clients[0].stall()
    line.link.submit(p.AppendFact("op_2", NOTE))           # taken by the writer, which now waits in send()
    line.link.submit(p.AppendFact("op_3", NOTE))           # never leaves the queue
    await line.settle()
    server.sock.drop(1007, "Request contains an invalid argument")
    last = await line.ended()
    assert (last.kind, last.retry) == ("transient", "now") and last.last_op_id in ("op_1", "op_2")
    assert last.last_op_id != "op_3"
    await server.connector.aclose()


@virtual
async def test_bidi_1007_after_only_the_seed_blames_no_op() -> None:
    server = FakeBidiServer()
    line = await bidi(server, seed=(p.SeedTurn("caller", NOTE),))
    await line.settle()
    server.sock.drop(1007, "Request contains an invalid argument")
    last = await line.ended()
    assert (last.kind, last.retry, last.last_op_id) == ("transient", "now", None)
    await server.connector.aclose()


@virtual
async def test_bidi_1007_after_a_frame_of_the_adapter_blames_no_op() -> None:
    """The refusal of an unknown tool is written after op_1. If the socket then closes with 1007, op_1 is not the cause."""
    server = FakeBidiServer()
    line = await bidi(server)
    line.link.submit(p.AppendFact("op_1", NOTE))
    await line.settle()
    await server.push(calls(("c1", "open_vault")))
    await line.settle()
    assert "toolResponse" in server.controls[-1] and line.of(p.Notice) == [p.Notice("unknown_tool", "open_vault")]
    last = await line.ended()                              # the fake has no open call c1: 1007
    assert (last.kind, last.retry, last.last_op_id) == ("transient", "now", None)
    await server.connector.aclose()


@virtual
async def test_connect_cancelled_while_waiting_closes_the_socket() -> None:
    for duplex in (False, True):
        async def provider(sock: MemorySocket) -> None:
            while True:
                await sock.recv()

        connector = MemoryConnector(provider)
        model: Any = (GeminiDuplex if duplex else GeminiLive)(api_key="test", connector=connector)
        connecting = asyncio.create_task(model.connect(duplex_setup() if duplex else bidi_setup(), tap=no_tap, conn=1))
        await asyncio.sleep(1.0)
        connecting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await connecting
        assert connector.clients[0].closed is not None
        await connector.aclose()
        assert not [task for task in asyncio.all_tasks() if task.get_name().startswith(("link:", "wire:"))]


@virtual
async def test_events_end_once_when_close_and_a_drop_coincide() -> None:
    for duplex in (False, True):
        server: Any = FakeLiveInteractionsServer() if duplex else FakeBidiServer()
        model: Any = (GeminiDuplex if duplex else GeminiLive)(api_key="test", connector=server.connector)
        line = Line(await model.connect(duplex_setup() if duplex else bidi_setup(), tap=no_tap, conn=1))
        await line.run(0.1)
        server.sock.drop(1011, "boom")
        await asyncio.gather(line.link.close(timeout_s=1.0), line.link.close(timeout_s=1.0))
        last = await line.ended()
        assert last.retry in ("never", "backoff")
        assert [task for task in asyncio.all_tasks() if task.get_name().startswith(("link:", "wire:"))] == []
        await server.connector.aclose()


# ---- the start ------------------------------------------------------------------------------------------------------------

@virtual
@pytest.mark.parametrize("resume", [None, "int_1"])
async def test_li_start_times_out_after_10_s(resume: str | None) -> None:
    connector = MemoryConnector(FakeLiveInteractionsServer(faults=[Fault("slow_start", ms=60_000)]).serve)
    with pytest.raises(EasyV2VError) as caught:
        await GeminiDuplex(api_key="test", connector=connector).connect(duplex_setup(resume_token=resume), tap=no_tap, conn=1)
    assert caught.value.code == "EASYV2V_E301" and now() == 10.0 and connector.clients[0].closed is not None
    assert connector.calls[0][1] == {"x-goog-api-key": "test", "api-revision": "2026-05-20"}
    await connector.aclose()


@pytest.mark.parametrize("key", ["sk-s3cret\u201d", "sk-s3cret\nOTHER=1", "sk-s3cret OTHER", "sk-s3cret\x7f"])
async def test_a_gemini_key_that_no_header_can_carry_is_refused_and_not_shown(key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", key)
    connector = MemoryConnector(FakeBidiServer().serve)
    for model, setup in ((GeminiLive(connector=connector), bidi_setup()), (GeminiDuplex(connector=connector), duplex_setup())):
        with pytest.raises(EasyV2VError) as caught:
            await model.connect(setup, tap=no_tap, conn=1)
        assert caught.value.code == "EASYV2V_E201" and "s3cret" not in str(caught.value) and connector.calls == []


@pytest.mark.parametrize("duplex", [False, True])
async def test_missing_key_fails_before_anything_is_opened(duplex: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    connector = MemoryConnector(FakeBidiServer().serve)
    model: Any = (GeminiDuplex if duplex else GeminiLive)(connector=connector)
    with pytest.raises(EasyV2VError) as caught:
        await model.connect(duplex_setup() if duplex else bidi_setup(), tap=no_tap, conn=1)
    assert caught.value.code == "EASYV2V_E201" and connector.calls == []
    monkeypatch.setenv("GEMINI_API_KEY", "  from-env  ")
    model.check(duplex_setup() if duplex else bidi_setup())


def test_shipped_names_build_the_adapters() -> None:
    live, duplex = voice_model("gemini/gemini-live-1"), voice_model("gemini/gemini-live-duplex-1")
    assert isinstance(live, GeminiLive) and live.name == "gemini/gemini-live-1"
    assert isinstance(duplex, GeminiDuplex) and duplex.name == "gemini/gemini-live-duplex-1"
    assert GeminiLive("models/gemini-live-1").name == GeminiLive("gemini/gemini-live-1").name == live.name
    assert duplex.row().capabilities.surface == "live-interactions" and live.row().capabilities.surface == "bidi"
