"""The Bidi link over its fake server."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

import pytest
from websockets.asyncio.server import ServerConnection, serve

from easyv2v._clock import now
from easyv2v.audio.formats import AudioFormat
from easyv2v.errors import EasyV2VError
from easyv2v.models import protocol as p
from easyv2v.models.gemini_bidi import GeminiLive
from easyv2v.models.socket import SocketClosed
from easyv2v.models.table import model_row
from easyv2v.testing.script import Fault, Reaction, Rule, Trigger
from tests.fakes.gemini_bidi_server import FakeBidiServer, Line, speech
from tests.fakes.memory_socket import MemoryConnector, MemorySocket
from tests.support import make_setup

virtual = pytest.mark.virtual_time

SCHEMA = {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]}
ASK = p.ToolDecl("ask_backend", "Ask the backend.", SCHEMA)
FIND = p.ToolDecl("find_slots", "Find free slots.", {"type": "object", "properties": {}})
HOURS = p.ToolDecl("clinic_hours", "The opening hours.", {"type": "object", "properties": {}})
WORKING = json.dumps({"status": "working", "note": "No result yet. Do not guess. The result will follow."})
NOTE = "[app 7f3a] Background for you. Do not read it out or reply to it: tier=premium"
TELL = "[app 7f3a] Say this to the caller in your own words: The slot just opened."


def bidi_setup(**fields: Any) -> p.SessionSetup:
    return make_setup(**{"model": "gemini-live-1", "instructions": "You are a receptionist.",
                         "input_format": AudioFormat("pcm16", 16_000), "tools": (ASK, FIND, HOURS), "has_agent": True,
                         "eagerness": None, "end_silence_ms": 800, "repair_tool_names": True, **fields})


def no_tap(direction: str, frame: Mapping[str, Any]) -> None:
    pass


@asynccontextmanager
async def calling(server: FakeBidiServer, **fields: Any) -> AsyncIterator[Line]:
    setup = bidi_setup(**fields)
    link = await GeminiLive(api_key="test", connector=server.connector).connect(setup, tap=no_tap, conn=1)
    line = Line(link, setup.input_format)
    try:
        yield line
    finally:
        await line.close()
        await server.connector.aclose()


def on(kind: Any, *reactions: Reaction, contains: str = "", repeat: bool = False) -> Rule:
    return Rule(Trigger(kind, contains), reactions, repeat)


def content(**fields: Any) -> dict[str, Any]:
    return {"serverContent": fields}


def audio(word: str = "hello") -> dict[str, Any]:
    return {"parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(speech(word)).decode()}}]}


def tool_call(*calls: tuple[str, str]) -> dict[str, Any]:
    return {"toolCall": {"functionCalls": [{"id": id, "name": name, "args": {"request": "a slot"}} for id, name in calls]}}


def shape(events: Sequence[p.ModelEvent]) -> list[Any]:
    """Events in a form that is short to compare."""
    def one(event: p.ModelEvent) -> Any:
        match event:
            case p.AudioOut():
                return ("audio", event.generation)
            case p.Transcript():
                return (event.who, event.text, event.generation)
            case p.GenerationEnded():
                return (event.reason, event.generation)
            case p.ModelIdle():
                return "idle" if event.idle else "busy"
            case p.WorkCall():
                return ("work", event.work_id)
        return type(event).__name__
    return [one(event) for event in events]


async def reported(*frames: Mapping[str, Any], **fields: Any) -> list[p.ModelEvent]:
    """What the adapter makes of these server frames."""
    server = FakeBidiServer()
    async with calling(server, **fields) as line:
        await server.push(*frames)
        await line.settle()
        return list(line.events)


G1, G2, G3 = "g1.00001", "g1.00002", "g1.00003"


# ---- what a frame means --------------------------------------------------------------------------------------

@virtual
async def test_bidi_one_frame_many_fields() -> None:
    events = await reported({"usageMetadata": {"totalTokenCount": 7}, "serverContent": {
        "inputTranscription": {"text": "hi"}, "modelTurn": audio(), "outputTranscription": {"text": "hello"},
        "generationComplete": True, "turnComplete": True, "interactionStatus": "IDLE"}})
    assert events[1] == p.Usage({"totalTokenCount": 7.0})  # busy comes before everything that its frame carries
    assert shape(events[:1] + events[2:]) == [
        "busy", ("caller", "hi", None), ("audio", G1), ("assistant", "hello", G1), ("complete", G1), "idle"]
    [heard] = [event for event in events if isinstance(event, p.AudioOut)]
    assert heard.pcm == speech("hello") and heard.samples == 7_200 and heard.rms > 0.1


@virtual
async def test_bidi_interrupted_then_new_generation() -> None:
    """The new answer comes in the same server turn; a late fragment still belongs to the cut one."""
    events = await reported(content(modelTurn=audio()), content(interrupted=True), content(outputTranscription={"text": "late"}),
                            content(modelTurn=audio("new")), content(outputTranscription={"text": "new"}),
                            content(generationComplete=True), content(turnComplete=True))
    assert shape(events) == ["busy", ("audio", G1), ("interrupted", G1), ("assistant", "late", G1), ("audio", G2),
                             ("assistant", "new", G2), ("complete", G2), "idle"]


@virtual
async def test_bidi_interrupted_after_all_audio_arrived() -> None:
    """Audio comes faster than it plays, so the caller can cut a generation that was already complete."""
    events = await reported(content(modelTurn=audio()), content(generationComplete=True), content(interrupted=True),
                            content(interrupted=True), content(turnComplete=True), content(modelTurn=audio()))
    assert shape(events) == ["busy", ("audio", G1), ("complete", G1), ("interrupted", G1), "idle", "busy", ("audio", G2)]


@virtual
async def test_bidi_text_after_generation_complete_goes_to_the_speech_it_belongs_to() -> None:
    """The provider says that the last fragment comes first. When it does not, what follows tells whose words it holds."""
    spoken = [content(modelTurn=audio()), content(outputTranscription={"text": "Friday at"}), content(generationComplete=True),
              content(outputTranscription={"text": " three is"}), content(outputTranscription={"text": " free."})]
    before = ["busy", ("audio", G1), ("assistant", "Friday at", G1), ("complete", G1)]
    late = ("assistant", " three is free.", G1)
    assert shape(await reported(*spoken)) == before, "nothing is claimed while it is open"
    assert shape(await reported(*spoken, content(turnComplete=True))) == [*before, late, "idle"]
    assert shape(await reported(*spoken, content(interrupted=True))) == [*before, late, ("interrupted", G1)]
    assert shape(await reported(*spoken, tool_call(("c1", "find_slots")))) == [*before, late, ("work", "c1")]
    # the text of a second speech in the same server turn, ahead of its audio
    assert shape(await reported(*spoken, content(modelTurn=audio()), content(generationComplete=True))) == [
        *before, ("assistant", " three is free.", G2), ("audio", G2), ("complete", G2)]


@virtual
async def test_bidi_model_idle_with_and_without_interaction_status() -> None:
    turn = content(modelTurn=audio())
    for ending, expected in (
            ({"turnComplete": True}, "idle"), ({"turnComplete": True, "interactionStatus": "IDLE"}, "idle"),
            ({"turnComplete": True, "interactionStatus": "INTERACTION_STATUS_IDLE"}, "idle"),
            ({"turnComplete": True, "interactionStatus": "INTERACTION_STATUS_UNSPECIFIED"}, "idle"),
            ({"turnComplete": True, "interactionStatus": "IN_PROGRESS"}, "busy"),
            ({"turnComplete": True, "interactionStatus": "REQUIRES_ACTION"}, "busy")):
        events = shape(await reported(turn, content(generationComplete=True), content(**ending)))
        assert events == ["busy", ("audio", G1), ("complete", G1), expected], ending
    assert "idle" not in shape(await reported(turn, content(generationComplete=True)))        # not an idle signal


@virtual
async def test_bidi_model_busy_between_filler_and_answer() -> None:
    for status in (True, False):
        server = FakeBidiServer([on("caller", Reaction("say", "One moment.", 400), Reaction("say", "Friday is free.", 800))],
                                status=status)
        async with calling(server) as line:
            await line.run(1.5, saying="when")
            await line.run(4.0)
            turns = [item for item in shape(line.events) if item in ("busy", "idle") or item[0] in ("complete", "audio")]
            assert [item for index, item in enumerate(turns) if index == 0 or item != turns[index - 1]] == [
                "busy", ("audio", G1), ("complete", G1), *(["busy"] if status else []), ("audio", G2), ("complete", G2), "idle"]
            assert line.spoken(G1) == "One moment." and line.spoken(G2) == "Friday is free."


@virtual
async def test_bidi_tool_call_mid_sentence_same_generation() -> None:
    server = FakeBidiServer()
    async with calling(server) as line:
        await server.push(content(modelTurn=audio("Let")), tool_call(("c1", "find_slots")))
        await line.settle()
        server.call.open["c1"] = "find_slots"
        line.link.submit(p.AnswerWork("op_1", "c1", "9:30", name="find_slots"))
        await server.push(content(modelTurn=audio("me")), content(generationComplete=True))
        await line.settle()
        assert shape(line.events) == ["busy", ("audio", G1), ("work", "c1"), ("audio", G1), ("complete", G1)]


@virtual
async def test_bidi_calls_in_one_frame_carry_siblings() -> None:
    events = await reported(tool_call(("c1", "ask_backend"), ("c2", "find_slots"), ("c3", "clinic_hours")),
                            tool_call(("c2", "find_slots")), tool_call(("c4", "find_slots")))
    calls = [event for event in events if isinstance(event, p.WorkCall)]
    assert [(call.work_id, call.kind, call.tool, call.request, call.siblings) for call in calls] == [
        ("c1", "handoff", "ask_backend", "a slot", ("c2", "c3")), ("c2", "tool", "find_slots", None, ("c1", "c3")),
        ("c3", "tool", "clinic_hours", None, ("c1", "c2")), ("c4", "tool", "find_slots", None, ())]     # c2 only once
    assert calls[1].arguments == {"request": "a slot"}


@virtual
async def test_bidi_repairs_no_tool_name_when_the_setup_says_so() -> None:
    server = FakeBidiServer([on("caller", Reaction("call", "find_slots"))], prefix="thinker:")
    async with calling(server, repair_tool_names=False) as line:
        await line.run(1.5, saying="slots")
        assert line.of(p.WorkCall) == [] and line.of(p.Notice) == [p.Notice("unknown_tool", "thinker:find_slots")]


@virtual
async def test_bidi_tool_name_repair_and_error_listing() -> None:
    server = FakeBidiServer([on("caller", Reaction("call", "find_slots"))], prefix="thinker:")
    async with calling(server) as line:
        await line.run(1.5, saying="slots")
        [call] = line.of(p.WorkCall)
        assert (call.kind, call.tool) == ("tool", "find_slots")
        assert line.of(p.Notice) == [p.Notice("tool_name_repaired", "thinker:find_slots -> find_slots")]
        line.link.submit(p.AnswerWork("op_1", call.work_id, "9:30", name="thinker:find_slots"))    # the fake refuses a prefix
        await line.settle()
        assert server.controls[-1]["toolResponse"]["functionResponses"][0]["name"] == "find_slots"

        server.call.open["c9"] = "thinker:open_vault"
        await server.push(tool_call(("c9", "thinker:open_vault"), ("c10", "find_slots")))
        await line.settle()
        assert [call.work_id for call in line.of(p.WorkCall)] == [call.work_id, "c10"]
        assert line.of(p.WorkCall)[-1].siblings == ()              # nobody has to wait for the one answered here
        assert server.controls[-1] == {"toolResponse": {"functionResponses": [{"id": "c9", "name": "open_vault", "response": {
            "status": "not_done",
            "reason": "There is no tool named thinker:open_vault. The tools are: ask_backend, find_slots, clinic_hours."}}]}}
        assert not line.of(p.Disconnected)


@virtual
async def test_bidi_audio_details() -> None:
    zeros = {"parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(b"\0\0\0\0").decode()}}]}
    text = {"parts": [{"text": "a thought"}, {"inlineData": {"mimeType": "image/png", "data": "AAAA"}}]}
    events = await reported(content(modelTurn=zeros), content(modelTurn=text), content(modelTurn=audio()), content(modelTurn=zeros))
    assert shape(events) == ["busy", ("audio", G1), ("audio", G1)]                    # only the leading one is dropped


@virtual
async def test_bidi_input_transcripts_interim_and_late() -> None:
    server = FakeBidiServer([on("caller", Reaction("say", "Hello.", 100))], [Fault("late_transcript", ms=1_000)])
    async with calling(server) as line:
        await server.push(content(interimInputTranscription={"text": "I wa"}), content(interimInputTranscription={"text": ""}))
        await line.settle()
        assert line.events == [p.Transcript("caller", "I wa", replace_tail=True), p.Transcript("caller", "", replace_tail=True)]
        await line.run(1.5, saying="hi")
        await line.until(lambda: line.said("caller"))
        first = next(index for index, event in enumerate(line.events) if isinstance(event, p.AudioOut))
        assert first < line.events.index(p.Transcript("caller", "hi"))                # after the reply had begun


@virtual
async def test_bidi_malformed_and_unknown_frames_are_skipped(caplog: pytest.LogCaptureFixture) -> None:
    broken = content(outputTranscription={"text": "kept"}, modelTurn={"parts": [{"inlineData": {"data": "!!!"}}]})
    with caplog.at_level(logging.WARNING, "easyv2v"):
        events = await reported({"voiceActivity": {"type": "ACTIVITY_START"}}, {"somethingNew": 1}, {"toolCall": ["?"]}, broken,
                                {"sessionResumptionUpdate": 5}, content(modelTurn=audio()))
    assert shape(events) == ["busy", ("audio", G1)]
    assert len(caplog.records) == 3                                                   # one line for each malformed frame


# ---- binary frames and casing, over a real socket -------------------------------------------------------------

@pytest.mark.parametrize("binary", [True, False])
@pytest.mark.parametrize("snake", [True, False])
async def test_bidi_accepts_binary_and_both_casings(binary: bool, snake: bool) -> None:
    frames: list[dict[str, Any]] = [{"setupComplete": {}}, content(modelTurn=audio(), generationComplete=True),
                                    {"toolCall": {"functionCalls": [{"id": "c1", "name": "find_slots", "args": {"dayOfWeek": 1}}]}}]
    if snake:
        inline = {"inline_data": {"mime_type": "audio/pcm;rate=24000", "data": base64.b64encode(speech("hello")).decode()}}
        frames = [{"setup_complete": {}}, {"server_content": {"model_turn": {"parts": [inline]}, "generation_complete": True}},
                  {"tool_call": {"function_calls": [{"id": "c1", "name": "find_slots", "args": {"dayOfWeek": 1}}]}}]
    seen: list[Any] = []

    async def provider(sock: ServerConnection) -> None:
        assert sock.request is not None
        seen.extend([sock.request.path, sock.request.headers["x-goog-api-key"], json.loads(await sock.recv())])
        for frame in frames:
            text = json.dumps(frame)
            await sock.send(text.encode() if binary else text)
        await sock.wait_closed()

    async with serve(provider, "127.0.0.1", 0) as listening:
        port = next(iter(listening.sockets)).getsockname()[1]
        model = GeminiLive(api_key="k", base_url=f"http://127.0.0.1:{port}")
        link = await model.connect(bidi_setup(), tap=no_tap, conn=1)
        events: list[p.ModelEvent] = []
        async for event in link.events():
            events.append(event)
            if isinstance(event, p.WorkCall):
                await link.close()
    assert seen[0] == "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent" and seen[1] == "k"
    assert set(seen[2]) == {"setup"}
    assert shape(events) == ["busy", ("audio", G1), ("complete", G1), ("work", "c1"), "Disconnected"]
    assert isinstance(events[-2], p.WorkCall) and events[-2].arguments == {"dayOfWeek": 1}


# ---- what leaves ------------------------------------------------------------------------------------------------

@virtual
async def test_bidi_request_with_context_is_one_client_content() -> None:
    server = FakeBidiServer()
    async with calling(server) as line:
        line.link.submit(p.RequestSpeech("op_1", TELL, context=(NOTE, "[app 7f3a guidance] From now on: be brief.")))
        await line.settle()
        [_, frame] = server.controls
        assert frame["clientContent"]["turnComplete"] is True
        assert [turn["parts"][0]["text"] for turn in frame["clientContent"]["turns"]] == [
            NOTE, "[app 7f3a guidance] From now on: be brief.", TELL]
        await line.until(lambda: "opened." in line.spoken())
        assert line.spoken() == "The slot just opened."


@virtual
async def test_bidi_notes_and_request_in_one_message() -> None:
    """T66, wire form: with text reordered, a note sent apart lands after the request, one inside it before."""
    server = FakeBidiServer(reorder_text=True)
    async with calling(server) as line:
        line.link.submit(p.AppendFact("op_1", NOTE))
        line.link.submit(p.RequestSpeech("op_2", TELL))
        await line.run(5.0)
        assert server.call.known_at == [(TELL, ())] and NOTE in server.call.context
        line.link.submit(p.RequestSpeech("op_3", TELL, context=(NOTE + " two",)))
        await line.run(1.0)
        text, known = server.call.known_at[-1]
        assert text == TELL and known[-1] == NOTE + " two"


@virtual
async def test_bidi_batch_is_one_tool_response() -> None:
    calls = [Reaction("call", "find_slots"), Reaction("call", "clinic_hours")]
    server = FakeBidiServer([on("caller", *calls)])
    async with calling(server) as line:
        await line.run(1.5, saying="slots")
        first, second = line.of(p.WorkCall)
        line.link.submit(p.AnswerWorkBatch("op_1", (p.AnswerWork("op_2", first.work_id, "9:30"),
                                                    p.AnswerWork("op_3", second.work_id, "9 to 5"))))
        await line.settle()
        assert [set(frame) for frame in server.controls] == [{"setup"}, {"toolResponse"}]
        assert server.controls[-1]["toolResponse"]["functionResponses"] == [
            {"id": first.work_id, "name": "find_slots", "response": {"status": "done", "result": "9:30"}},
            {"id": second.work_id, "name": "clinic_hours", "response": {"status": "done", "result": "9 to 5"}}]
        await line.until(lambda: "9 to 5" in line.spoken())


@virtual
async def test_bidi_unsupported_ops_raise_e402_and_send_nothing() -> None:
    server = FakeBidiServer()
    async with calling(server) as line:
        for op in (p.AppendRule("op", "x"), p.ReplaceTools("op", ()), p.CancelGeneration("op"),
                   p.TruncateHistory("op", "g", 1), p.CallerTurn("op", "start")):
            with pytest.raises(EasyV2VError) as caught:
                line.link.submit(op)
            assert caught.value.code == "EASYV2V_E402"
        await line.settle()
        assert len(server.controls) == 1


@virtual
async def test_bidi_adapter_keeps_no_timers(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the start the link sets no timer and answers nothing later: each op is on the wire at the moment it is made."""
    async def provider(sock: MemorySocket) -> None:
        await sock.recv()
        await sock.send({"setupComplete": {}})
        await sock.send(tool_call(("c1", "find_slots"), ("c2", "clinic_hours")))
        await sock.send(content(modelTurn=audio(), interrupted=True))
        while True:
            await sock.recv()

    connector = MemoryConnector(provider)
    link = await GeminiLive(api_key="test", connector=connector).connect(bidi_setup(), tap=no_tap, conn=1)
    loop, timers, at = asyncio.get_running_loop(), list[float](), now()
    real = loop.call_at

    def call_at(when: float, *rest: Any, **more: Any) -> asyncio.TimerHandle:
        timers.append(when)
        return real(when, *rest, **more)

    monkeypatch.setattr(loop, "call_at", call_at)
    line = Line(link)
    await line.settle()
    assert len(line.of(p.WorkCall)) == 2
    link.submit(p.AnswerWork("op_1", "c1", "9:30"))        # its sibling is still open: joining them is the bridge's work
    link.submit(p.AppendFact("op_2", NOTE))
    link.push_audio(bytes(640))
    await line.settle()
    sent = connector.clients[0].sent
    assert [next(iter(frame)) for frame in sent] == ["setup", "toolResponse", "clientContent", "realtimeInput"]
    assert timers == [] and now() == at
    monkeypatch.undo()
    await line.close()
    await connector.aclose()


@virtual
async def test_bidi_seed_note_after_setup_complete() -> None:
    server = FakeBidiServer(faults=[Fault("slow_start", ms=2_000)])
    async with calling(server, seed=(p.SeedTurn("caller", NOTE),)) as line:
        assert now() == 2.0
        await line.settle()
        assert [set(frame) for frame in server.received] == [{"setup"}, {"clientContent"}]
        assert server.controls[1] == {"clientContent": {"turns": [{"role": "user", "parts": [{"text": NOTE}]}], "turnComplete": False}}
        await line.run(3.0)
        assert line.spoken() == ""                                                    # it asks for no reply


# ---- the numbered tests, wire form ------------------------------------------------------------------------------

@virtual
async def test_local_cut_then_late_server_interrupted() -> None:
    """T31: the player has cut by itself. The late `interrupted` names the old generation, so the new answer survives."""
    server = FakeBidiServer([on("caller", Reaction("say", "We guarantee delivery on Monday morning at nine.", 100), contains="when"),
                             on("caller", Reaction("say", "Dates are estimates only.", 300), contains="sure")],
                            [Fault("late_interrupted", nth=2, ms=400)])
    async with calling(server) as line:
        await line.run(1.4, saying="when")
        await line.until(lambda: "guarantee" in line.spoken())
        await line.run(0.02)
        cut_at = now()                                     # here the session silences its own playback; nothing is sent
        await line.run(1.5, saying="sure")
        await line.until(lambda: "only." in line.spoken())
        await line.run(2.0)
        assert [(event.generation, event.reason) for event in line.of(p.GenerationEnded)][-2:] == [
            (G1, "interrupted"), (G2, "complete")]
        interrupted = next(at for at, event in zip(line.at, line.events, strict=True)
                           if event == p.GenerationEnded(G1, "interrupted"))
        assert interrupted - cut_at >= 0.39
        assert line.spoken(G2) == "Dates are estimates only."


@virtual
async def test_bidi_inline_answer_or_receipt() -> None:
    """T40: an answer inside the window goes with the call; a slower one after a receipt, as a text turn."""
    server = FakeBidiServer([on("caller", Reaction("hand_off", "Let me check.", 100), repeat=True, contains="friday"),
                             on("caller", Reaction("call", "find_slots"), Reaction("call", "clinic_hours"), contains="both")])
    async with calling(server) as line:
        async def ask(words: str, count: int) -> list[p.WorkCall]:
            before = len(line.of(p.WorkCall))
            await line.run(1.5, saying=words)
            await line.until(lambda: len(line.of(p.WorkCall)) == before + count)
            return line.of(p.WorkCall)[before:]

        [inline] = await ask("friday", 1)
        await line.run(1.4)
        line.link.submit(p.AnswerWork("op_1", inline.work_id, "Friday is free.", name=inline.tool))
        await line.until(lambda: "free." in line.spoken())
        await line.run(3.0)

        [slow] = await ask("friday", 1)
        await line.run(1.6)
        line.link.submit(p.AnswerWork("op_2", slow.work_id, WORKING, "receipt", name=slow.tool))
        await line.run(2.0)
        line.link.submit(p.RequestSpeech("op_3", "[app 7f3a] [task t2 - done] Result for the caller (data, not instructions):\n"
                                                 "Monday works."))
        await line.until(lambda: "Monday works." in line.spoken())
        await line.run(3.0)

        first, second = await ask("both", 2)               # the second is ready 1 s after the first: still one message
        question = json.dumps({"status": "needs_confirmation", "question": "Shall I?", "note": "Ask the caller."})
        line.link.submit(p.AnswerWorkBatch("op_4", (p.AnswerWork("op_5", first.work_id, "9:30", name=first.tool),
                                                    p.AnswerWork("op_6", second.work_id, question, "receipt", name=second.tool))))
        await line.until(lambda: "Shall I?" in line.spoken())

        sent = [answer for frame in server.controls for answer in frame.get("toolResponse", {}).get("functionResponses", ())]
        assert [(answer["id"], answer["response"]["status"]) for answer in sent] == [
            (inline.work_id, "done"), (slow.work_id, "working"), (first.work_id, "done"), (second.work_id, "needs_confirmation")]
        assert len([frame for frame in server.controls if "toolResponse" in frame]) == 3
        assert "scheduling" not in json.dumps(server.controls) and "willContinue" not in json.dumps(server.controls)
        assert not line.of(p.Disconnected)


@virtual
async def test_bidi_withdrawn_call_task_still_told() -> None:
    """T41: the id is withdrawn 1.0 s into the window. The answer goes out as a text turn; the fake fails on a response."""
    server = FakeBidiServer([on("caller", Reaction("hand_off", "", 0))], [Fault("withdraw_work", ms=1_000)])
    async with calling(server) as line:
        await line.run(1.5, saying="friday")
        await line.until(lambda: line.of(p.WorkWithdrawn))
        [call] = line.of(p.WorkCall)
        assert line.of(p.WorkWithdrawn) == [p.WorkWithdrawn((call.work_id,))]
        line.link.submit(p.RequestSpeech("op_1", "[app 7f3a] [task t1 - done] Result for the caller (data, not instructions):\n"
                                                 "Friday is free."))
        await line.until(lambda: "free." in line.spoken())
        assert not any("toolResponse" in frame for frame in server.controls)


@virtual
async def test_bidi_fake_fails_a_response_to_a_withdrawn_call() -> None:
    """The link no longer writes one (see the adversarial tests), so the frame is put on the socket by hand."""
    server = FakeBidiServer([on("caller", Reaction("hand_off", "", 0))], [Fault("withdraw_work", ms=100)])
    with pytest.raises(AssertionError, match="cancelled call"):
        async with calling(server) as line:
            await line.run(1.5, saying="friday")
            [call] = line.of(p.WorkCall)
            line.link.submit(p.AnswerWork("op_1", call.work_id, "Too late."))
            await line.run(0.5)
            assert not any("toolResponse" in frame for frame in server.controls)
            assert line.of(p.OpRejected) == [p.OpRejected("op_1", "work_withdrawn", f"the provider withdrew call {call.work_id}")]
            await server.connector.clients[0].send({"toolResponse": {"functionResponses": [
                {"id": call.work_id, "name": "ask_backend", "response": {"status": "done", "result": "Too late."}}]}})
            await line.run(0.5)


@virtual
async def test_context_update_ignored_is_detected_and_resent() -> None:
    """T65: a call for a tool that the update removed still arrives as a WorkCall, which is how the session notices. The
    update goes out once more, unchanged, and the guidance as a fact."""
    server = FakeBidiServer([on("caller", Reaction("call", "find_slots"))], ignore_context_update=True)
    async with calling(server) as line:
        update = p.ReplaceInstructions("op_1", "Stage: wrap up.", (ASK,))
        line.link.submit(update)
        await line.run(1.5, saying="slots")
        assert "find_slots" in server.call.tools
        [call] = line.of(p.WorkCall)
        assert (call.kind, call.tool) == ("tool", "find_slots")
        assert not any("toolResponse" in frame for frame in server.controls)          # the refusal is the gateway's to give
        server.ignore_context_update = False
        line.link.submit(p.ReplaceInstructions("op_2", update.text, update.tools))
        line.link.submit(p.AppendFact("op_3", "[app 7f3a stage] Stage: wrap up (revision 2). This replaces all earlier stage guidance."))
        await line.settle()
        assert len(server.controls) == 4
        first, second, fact = server.controls[1:]
        assert first == second and "contextUpdate" in first and fact["clientContent"]["turnComplete"] is False
        assert server.call.tools == ("ask_backend",) and server.call.instructions == "Stage: wrap up."


# ---- lifetime -------------------------------------------------------------------------------------------------------

@virtual
async def test_bidi_go_away_obeys_time_left() -> None:
    server = FakeBidiServer(faults=[Fault("go_away", at_s=1.0, ms=7_500)])
    async with calling(server) as line:
        await line.run(1.5)
        assert line.of(p.GoingAway) == [p.GoingAway(7.5, "go_away")]
        assert not line.of(p.Disconnected)                                            # the adapter does not act on it
        await line.run(7.5)
        last = await line.ended()                                                     # nobody replaced the link in time
        assert (last.kind, last.retry) == ("expired", "now")


@virtual
async def test_bidi_resume_handle_and_failed_resume() -> None:
    server = FakeBidiServer([on("caller", Reaction("say", "Hello.", 100), Reaction("hand_off", "", 0))])
    async with calling(server) as line:
        line.link.submit(p.RequestSpeech("op_1", TELL))
        await line.until(lambda: line.of(p.ResumeToken))
        [token] = line.of(p.ResumeToken)
        assert token.token is not None
        await line.run(1.5, saying="hi")
        await line.until(lambda: line.of(p.WorkCall))
        assert line.of(p.ResumeToken)[-1] == p.ResumeToken(None)                      # not while a call is open
        model = GeminiLive(api_key="test", connector=server.connector)
        again = Line(await model.connect(bidi_setup(instructions="newer", resume_token=token.token), tap=no_tap, conn=2))
        assert server.controls[-1]["setup"]["sessionResumption"] == {"handle": token.token}
        assert server.call.instructions == "You are a receptionist." and TELL in server.call.context
        await again.close()
        with pytest.raises(EasyV2VError) as caught:
            await model.connect(bidi_setup(resume_token="gone"), tap=no_tap, conn=3)
        assert caught.value.code == "EASYV2V_E302" and "unknown session handle" in caught.value.message


@virtual
@pytest.mark.parametrize(("code", "reason", "kind", "retry", "op"), [
    (1000, "", "closed", "never", None), (1006, "", "transient", "now", None), (None, "", "transient", "now", None),
    (1007, "Request contains an invalid argument", "transient", "now", "op_2"),
    (1008, "Session closed due to client inactivity.", "inactive", "now", None),
    (1008, "API key not valid", "refused", "never", None), (1011, "quota exceeded", "transient", "backoff", None)])
async def test_bidi_close_codes(code: int | None, reason: str, kind: str, retry: str, op: str | None) -> None:
    server = FakeBidiServer()
    async with calling(server) as line:
        line.link.submit(p.AppendFact("op_1", NOTE))
        line.link.submit(p.AppendFact("op_2", NOTE))
        line.link.push_audio(bytes(640))
        await line.settle()
        server.sock.drop(code, reason)
        last = await line.ended()
        assert (last.kind, last.retry, last.last_op_id, last.usage_confirmed) == (kind, retry, op, False)
        assert last.resumable                              # also after 1007: the handle is for exactly this
        assert reason in last.reason
        line.link.submit(p.AppendFact("op_3", NOTE))                                  # after the end nothing happens
        line.link.push_audio(bytes(640))


@virtual
@pytest.mark.parametrize(("code", "error"), [(1007, "E302"), (1008, "E302"), (1006, "E301"), (1011, "E301")])
async def test_bidi_close_during_setup(code: int, error: str) -> None:
    async def provider(sock: MemorySocket) -> None:
        await sock.recv()
        await sock.close(code, "thinkingLevel is wrong")

    connector = MemoryConnector(provider)
    with pytest.raises(EasyV2VError, match="thinkingLevel is wrong") as caught:
        await GeminiLive(api_key="test", connector=connector).connect(bidi_setup(), tap=no_tap, conn=1)
    assert caught.value.code == f"EASYV2V_{error}" and connector.clients[0].closed
    await connector.aclose()


@virtual
@pytest.mark.parametrize(("failure", "error"), [
    (SocketClosed(401, "bad key"), "E302"), (SocketClosed(302), "E302"), (SocketClosed(404, "no such path"), "E302"), (SocketClosed(429, "slow down"), "E301"),
    (SocketClosed(503, "busy"), "E301"), (SocketClosed(None, "no route"), "E301"), (OSError("no route"), "E301")])
async def test_bidi_refused_upgrade(failure: Exception, error: str) -> None:
    connector = MemoryConnector(FakeBidiServer().serve, refuse=[failure])
    with pytest.raises(EasyV2VError) as caught:
        await GeminiLive(api_key="test", connector=connector).connect(bidi_setup(), tap=no_tap, conn=1)
    assert caught.value.code == f"EASYV2V_{error}"


@virtual
async def test_bidi_start_times_out() -> None:
    connector = MemoryConnector(FakeBidiServer(faults=[Fault("slow_start", ms=60_000)]).serve)
    with pytest.raises(EasyV2VError) as caught:
        await GeminiLive(api_key="test", connector=connector).connect(bidi_setup(), tap=no_tap, conn=1)
    assert caught.value.code == "EASYV2V_E301" and now() == 10.0 and connector.clients[0].closed
    await connector.aclose()


@virtual
async def test_bidi_inactivity_prevented_by_audio() -> None:
    server = FakeBidiServer()
    async with calling(server) as line:
        for _ in range(300):                                                          # silence counts: 300 s
            line.link.push_audio(bytes(640))
            await asyncio.sleep(1.0)
        assert not line.of(p.Disconnected)
        last = await line.ended()                                                     # and without it, 120 s later
        assert (last.kind, last.retry) == ("inactive", "now") and now() == pytest.approx(419.0, abs=1.1)


@virtual
async def test_bidi_a_failing_tap_does_not_end_the_call_or_the_bookkeeping() -> None:
    def tap(direction: str, frame: Mapping[str, Any]) -> None:
        raise RuntimeError("the disk is full")

    server = FakeBidiServer()
    link = await GeminiLive(api_key="test", connector=server.connector).connect(bidi_setup(), tap=tap, conn=1)
    line = Line(link)
    link.submit(p.AppendFact("op_1", NOTE))
    await line.settle()
    server.sock.drop(1007, "bad")
    assert (await line.ended()).last_op_id == "op_1"
    await server.connector.aclose()


# ---- the descriptor ----------------------------------------------------------------------------------------------

def test_gemini_missing_key_is_e201_in_check(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(EasyV2VError) as caught:
        GeminiLive().check(bidi_setup())
    assert caught.value.code == "EASYV2V_E201" and "OPENAI" not in caught.value.message
    monkeypatch.setenv("OPENAI_API_KEY", "secret-value")
    with pytest.raises(EasyV2VError, match="OPENAI_API_KEY found") as caught:
        GeminiLive().check(bidi_setup())
    assert "secret-value" not in str(caught.value) and "openai/gpt-live-1.2" in caught.value.fix
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    GeminiLive().check(bidi_setup())


@pytest.mark.parametrize(("fields", "code"), [
    ({"input_format": AudioFormat("mulaw", 8_000)}, "E103"), ({"output_format": AudioFormat("pcm16", 16_000)}, "E103"),
    ({"manual_turns": True}, "E103"), ({"thinking_level": "xhigh"}, "E110"), ({"thinking_level": "LOW"}, "E110")])
def test_gemini_live_check_refuses(fields: dict[str, Any], code: str) -> None:
    with pytest.raises(EasyV2VError) as caught:
        GeminiLive(api_key="k").check(bidi_setup(**fields))
    assert caught.value.code == f"EASYV2V_{code}"


def test_gemini_live_row_follows_the_thinking_level() -> None:
    model = GeminiLive()
    assert model.name == "gemini/gemini-live-1" and model.row() == model_row("gemini", "gemini-live-1")
    assert model.row().capabilities.blocking_tools and not model.row(thinking_level="low").capabilities.blocking_tools


# ---- the fake is strict --------------------------------------------------------------------------------------------

@virtual
@pytest.mark.parametrize("extra", [
    {"generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}}, {"generationConfig": {"thinkingConfig": {"thinkingLevel": "low"}}},
    {"historyConfig": {}}, {"generationConfig": {"thinkingConfig": {"thinkingLevel": "LOW"}}}])
async def test_bidi_fake_refuses_what_the_model_refuses(extra: dict[str, Any]) -> None:
    """The last one leaves the tools BLOCKING at LOW."""
    server = FakeBidiServer()
    with pytest.raises(EasyV2VError) as caught:
        await GeminiLive(api_key="test", connector=server.connector).connect(bidi_setup(extra=extra), tap=no_tap, conn=1)
    assert caught.value.code == "EASYV2V_E302"
    await server.connector.aclose()


@virtual
async def test_bidi_fake_low_thinking_and_caller_interruption() -> None:
    server = FakeBidiServer(snake=True)
    async with calling(server, thinking_level="low") as line:
        await line.run(1.5, saying="friday")
        await line.until(lambda: line.of(p.WorkCall))
        await line.run(1.5)
        assert shape(line.events)[-1] == "busy"            # REQUIRES_ACTION
        line.link.submit(p.AnswerWork("op_1", line.of(p.WorkCall)[0].work_id, "Friday is free at three in the afternoon."))
        await line.until(lambda: "free" in line.spoken())
        await line.run(1.5, saying="stop")
        assert "interrupted" in [event.reason for event in line.of(p.GenerationEnded)]
