"""The GPT-Live descriptor and link over the fake server."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from functools import partial
from typing import Any

import pytest

from easyv2v import _clock
from easyv2v.audio.pcm import silence
from easyv2v.errors import EasyV2VError
from easyv2v.models import gpt_live, protocol as p
from easyv2v.models.gpt_live import GPTLive
from easyv2v.models.gpt_live_wire import FATAL
from easyv2v.models.socket import SocketClosed, open_websocket
from easyv2v.testing import vox
from easyv2v.testing.script import Fault, Reaction, Rule, Trigger
from easyv2v.types import Floor
from tests.fakes.gpt_live_server import GPTLiveServer, Line
from tests.fakes.memory_socket import MemoryConnector, MemorySocket
from tests.support import make_row, make_setup
from tests.support.build import LIVE, LIVE_1_1, MULAW8, PCM16, PCM24

pytestmark = pytest.mark.virtual_time
Frames = list[tuple[str, Mapping[str, Any]]]
STARTED = {"type": "session.started", "event_id": "evt_s1", "client_event_id": "op_0", "session": {"id": "live_1"}}


def no_tap(direction: str, frame: Mapping[str, Any]) -> None:
    pass


@asynccontextmanager
async def calling(server: GPTLiveServer, **setup: Any) -> AsyncIterator[Line]:
    """A started session with audio flowing."""
    connector = MemoryConnector(server.serve)
    link = await GPTLive(api_key="test", connector=connector).connect(make_setup(**setup), tap=no_tap, conn=1)
    line = Line(link, setup.get("input_format", PCM24))
    try:
        yield line
    finally:
        await line.aclose()
        await connector.aclose()


@asynccontextmanager
async def scripted(*frames: Mapping[str, Any], then: Callable[[MemorySocket], Awaitable[None]] | None = None,
                   started: Mapping[str, Any] = STARTED) -> AsyncIterator[tuple[p.ModelLink, MemoryConnector]]:
    """A link whose server says exactly these frames after the start and then waits."""
    async def serve(sock: MemorySocket) -> None:
        await sock.recv()
        for frame in (started, *frames):
            await sock.send(frame)
        if then is not None:
            await then(sock)
        while True:
            await sock.recv()
    connector = MemoryConnector(serve)
    link = await GPTLive(api_key="test", connector=connector).connect(make_setup(), tap=no_tap, conn=1)
    try:
        yield link, connector
    finally:
        await link.close(timeout_s=0.1)
        await connector.aclose()


async def take(link: p.ModelLink, count: int) -> list[p.ModelEvent]:
    events: list[p.ModelEvent] = []
    async with asyncio.timeout(60):
        async for event in link.events():
            events.append(event)
            if len(events) == count:
                break
    return events


async def drain(link: p.ModelLink) -> list[p.ModelEvent]:
    async with asyncio.timeout(60):
        return [event async for event in link.events()]


async def refused(serve: Callable[[MemorySocket], Awaitable[None]], *refuse: Exception) -> tuple[EasyV2VError, MemoryConnector]:
    connector = MemoryConnector(serve, refuse=list(refuse))
    with pytest.raises(EasyV2VError) as caught:
        await GPTLive(api_key="test", connector=connector).connect(make_setup(), tap=no_tap, conn=1)
    assert all(client.closed for client in connector.clients)              # nothing is left open
    await connector.aclose()
    return caught.value, connector


# ---- the descriptor -------------------------------------------------------------------------------------

def test_missing_key_is_e201_in_check(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(EasyV2VError) as caught:
        GPTLive().check(make_setup())
    assert caught.value.code == "EASYV2V_E201"
    assert "OPENAI_API_KEY" in caught.value.message and "easyv2v demo" in caught.value.fix
    monkeypatch.setenv("GEMINI_API_KEY", "secret-value")
    with pytest.raises(EasyV2VError, match="GEMINI_API_KEY found") as caught:
        GPTLive().check(make_setup())
    assert "secret-value" not in str(caught.value)
    monkeypatch.setenv("OPENAI_API_KEY", "  ")
    with pytest.raises(EasyV2VError):
        GPTLive().check(make_setup())
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    GPTLive().check(make_setup())
    GPTLive(api_key="given").check(make_setup())


@pytest.mark.parametrize("key", ["sk-s3cret\u201d", "sk-s3cret\nOTHER=1", "sk-s3cret OTHER", "sk-s3cret\x7f"])
async def test_a_key_that_no_header_can_carry_is_refused_and_not_shown(key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", key)
    connector = MemoryConnector(GPTLiveServer().serve)
    for model in (GPTLive(connector=connector), GPTLive(api_key=key, connector=connector)):
        with pytest.raises(EasyV2VError) as caught:
            await model.connect(make_setup(), tap=no_tap, conn=1)
        assert caught.value.code == "EASYV2V_E201" and "s3cret" not in str(caught.value) and connector.calls == []


@pytest.mark.parametrize(("fields", "code"), [
    ({"input_format": PCM16}, "E103"), ({"output_format": MULAW8}, "E103"), ({"ack_delay_ms": 801}, "E103"),
    ({"eagerness": "eager"}, "E103"), ({"thinking_level": "low"}, "E110"), ({"manual_turns": True}, "E103"),
    ({"seed": (p.SeedTurn("caller", "x"),) * 129}, "E103"),
    ({"extra": {"audio": {"format": {"type": "audio/pcmu", "rate": 8000}}}}, "E103")])
async def test_check_refuses_before_any_connection(fields: dict[str, Any], code: str) -> None:
    connector = MemoryConnector(GPTLiveServer().serve)
    with pytest.raises(EasyV2VError) as caught:
        await GPTLive(api_key="test", connector=connector).connect(make_setup(**fields), tap=no_tap, conn=1)
    assert caught.value.code == f"EASYV2V_{code}" and connector.calls == []


async def test_endpoint_header_and_name() -> None:
    assert GPTLive().name == "openai/gpt-live-1.2" == GPTLive("openai/gpt-live-1.2").name
    assert GPTLive("gpt-live-1.1").row() == make_row(LIVE_1_1)
    for base, url in ((None, "wss://api.openai.com/v1/live/sessions"), ("https://proxy.test/v1/", "wss://proxy.test/v1/live/sessions"),
                      ("ws://localhost:9/v1/live/sessions", "ws://localhost:9/v1/live/sessions")):
        connector = MemoryConnector(GPTLiveServer().serve)
        link = await GPTLive(api_key=" k \n", base_url=base, connector=connector).connect(make_setup(), tap=no_tap, conn=1)
        assert connector.calls == [(url, {"Authorization": "Bearer k"})]
        await link.close()
        await connector.aclose()


async def test_one_descriptor_serves_many_calls() -> None:
    server = GPTLiveServer()
    connector = MemoryConnector(server.serve)
    model = GPTLive(api_key="test", connector=connector)
    links = [await model.connect(make_setup(instructions=str(n)), tap=no_tap, conn=n) for n in range(3)]
    links[1].submit(p.AppendFact("op_1", "only here"))
    await links[1].close()
    assert [len(call.received) for call in server.calls] == [1, 3, 1]
    for link in links:
        await link.close()
    await connector.aclose()


# ---- the start ------------------------------------------------------------------------------------------

async def test_start_waits_for_started_and_times_out() -> None:
    server = GPTLiveServer(faults=[Fault("slow_start", ms=11_000)])
    began = _clock.now()
    async with calling(server):
        assert _clock.now() - began == pytest.approx(11.0, abs=0.01)
        assert server.received[0]["type"] == "session.start"
    began = _clock.now()
    failure, _ = await refused(GPTLiveServer(faults=[Fault("slow_start", ms=60_000)]).serve)
    assert failure.code == "EASYV2V_E301" and _clock.now() - began == pytest.approx(12.0, abs=0.1)

    async def never(url: str, headers: Mapping[str, str]) -> MemorySocket:
        await asyncio.sleep(100)
        raise AssertionError("not reached")
    began = _clock.now()
    with pytest.raises(EasyV2VError, match="12 s") as caught:
        await GPTLive(api_key="test", connector=never).connect(make_setup(), tap=no_tap, conn=1)
    assert caught.value.code == "EASYV2V_E301" and _clock.now() - began == pytest.approx(12.0, abs=0.01)


async def test_nothing_is_sent_before_started() -> None:
    async def serve(sock: MemorySocket) -> None:
        assert (await sock.recv())["type"] == "session.start"
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(5):
                await sock.recv()
        await sock.send(STARTED)
        await sock.recv()
    connector = MemoryConnector(serve)
    link = await GPTLive(api_key="test", connector=connector).connect(make_setup(), tap=no_tap, conn=1)
    await link.close(timeout_s=0.1)
    await connector.aclose()


async def test_admission_error_after_upgrade_is_refused() -> None:
    failure, connector = await refused(GPTLiveServer(faults=[Fault("start_error")]).serve)
    assert failure.code == "EASYV2V_E302" and failure.context["provider_code"] == "insufficient_quota"
    assert "quota" in failure.message and len(connector.calls) == 1

    async def nameless(sock: MemorySocket) -> None:
        await sock.recv()
        await sock.send({"type": "error", "error": {"code": None, "message": "No."}})
        await sock.recv()
    failure, _ = await refused(nameless)
    assert failure.code == "EASYV2V_E302" and "No." in failure.message


async def test_fatal_codes_never_retry() -> None:
    assert len(FATAL) == 7
    for code in sorted(FATAL):
        body = {"type": "error", "error": {"type": "invalid_request_error", "code": code, "message": "m"}}

        async def at_start(sock: MemorySocket, body: Mapping[str, Any] = body) -> None:
            await sock.recv()
            await sock.send(body)
            await sock.recv()
        failure, _ = await refused(at_start)
        assert failure.code == "EASYV2V_E302" and failure.context["provider_code"] == code

        async def drop(sock: MemorySocket) -> None:
            sock.drop(1006)
        async with scripted(body, then=drop) as (link, _):
            *before, last = await drain(link)
        assert before == [p.Notice(code, "m")]                             # the error alone did not end the session
        assert isinstance(last, p.Disconnected) and (last.kind, last.retry) == ("refused", "never")


@pytest.mark.parametrize(("closed", "code"), [
    (SocketClosed(401, "invalid_api_key"), "E302"), (SocketClosed(302), "E302"), (SocketClosed(403), "E302"), (SocketClosed(404), "E302"),
    (SocketClosed(429, "insufficient_quota"), "E302"), (SocketClosed(429, "too many sessions"), "E301"),
    (SocketClosed(503), "E301"), (SocketClosed(None, "no DNS"), "E301"), (OSError("refused"), "E301")])
async def test_failed_upgrade_is_retryable_or_refused(closed: Exception, code: str) -> None:
    failure, _ = await refused(GPTLiveServer().serve, closed)
    assert failure.code == f"EASYV2V_{code}"


async def test_socket_lost_before_started_and_server_error_are_retryable() -> None:
    async def leave(sock: MemorySocket) -> None:
        await sock.recv()
        sock.drop(1006)

    async def busy(sock: MemorySocket) -> None:
        await sock.recv()
        await sock.send({"type": "error", "error": {"type": "server_error", "code": None, "message": "try again"}})
        await sock.recv()

    async def content(sock: MemorySocket) -> None:
        await sock.recv()
        await sock.send({"type": "session.closed", "reason": "content"})
        await sock.recv()
    assert [(await refused(serve))[0].code[-4:] for serve in (leave, busy, content)] == ["E301", "E301", "E304"]


async def test_start_can_be_cancelled_and_leaves_nothing() -> None:
    connector = MemoryConnector(GPTLiveServer(faults=[Fault("slow_start", ms=9_000)]).serve)
    start = asyncio.create_task(GPTLive(api_key="t", connector=connector).connect(make_setup(), tap=no_tap, conn=1))
    await asyncio.sleep(1)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start
    assert connector.clients[0].closed
    assert not [task for task in asyncio.all_tasks() if task.get_name().startswith("wire:")]
    await connector.aclose()


async def test_expires_at_becomes_going_away(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_clock, "wall", lambda: 1_788_555_000.0)
    started = {**STARTED, "session": {"id": "live_1", "expires_at": 1_788_555_600}}
    async with scripted(started=started) as (link, _):
        assert await take(link, 1) == [p.GoingAway(600.0, "expires")]
    async with scripted(started={**STARTED, "session": {"expires_at": 5}}) as (link, _):
        assert await take(link, 1) == [p.GoingAway(0.0, "expires")]
    async with scripted({"type": "info", "code": "c", "message": "first"}) as (link, _):       # no expiry was given
        assert await take(link, 1) == [p.Notice("c", "first")]


async def test_seed_never_ends_in_a_prompt_to_speak() -> None:
    seed = (p.SeedTurn("caller", "I need to move my appointment."), p.SeedTurn("assistant", "Sure. Which day?"))
    speaking = p.SeedTurn("app", "Greet the caller now.")
    connector = MemoryConnector(GPTLiveServer().serve)
    model = GPTLive(api_key="test", connector=connector)
    with pytest.raises(EasyV2VError) as caught:
        await model.connect(make_setup(seed=(*seed, speaking)), tap=no_tap, conn=1)
    assert caught.value.context["provider_code"] == "fake_speaking_seed"
    await connector.aclose()
    server = GPTLiveServer()
    silent = p.SeedTurn("app", "[app 7f3a state] Current state. Do not greet. Say nothing until the caller speaks or a result arrives.")
    async with calling(server, seed=(*seed, silent)) as line:
        await asyncio.sleep(6)
        assert line.text() == "" and all(event.rms == 0 for event in line.of(p.AudioOut))
    # the adapter adds no message of its own, and keeps the order
    sent = server.received[0]["session"]["input"]
    assert [item["content"][0]["text"] for item in sent] == [turn.text for turn in (*seed, silent)]


# ---- operations -----------------------------------------------------------------------------------------

async def test_ops_reach_the_wire_in_order_one_message_each_and_are_acked_once() -> None:
    server = GPTLiveServer([Rule(Trigger("caller", "book"), (Reaction("hand_off", "", 400),))])
    async with calling(server) as line:
        line.says("please book a table")
        work = await line.next(p.WorkCall)
        ops: list[p.ModelOp] = [p.AppendRule("op_1", "Be brief."), p.AppendFact("op_2", "tier=premium"), p.AppendFact("op_3", "looking", work.work_id),
               p.RequestSpeech("op_4", "still on it", work.work_id), p.RequestSpeech("op_5", "hello there"),
               p.AnswerWork("op_6", work.work_id, "Friday is free."), p.AnswerWork("op_7", work.work_id, "Done.", form="silent")]
        for op in ops:
            line.link.submit(op)
        await line.until(lambda: len(line.of(p.OpAcked)) == len(ops))
        await asyncio.sleep(2)
        sent = server.sent_by_client()[1:]
        assert [frame["event_id"] for frame in sent] == [op.op_id for op in ops]
        assert [frame["type"].split(".")[1] for frame in sent] == [
            "instructions", "thinking", "thinking", "commentary", "commentary", "commentary", "thinking"]
        assert [event.op_id for event in line.of(p.OpAcked)] == [op.op_id for op in ops]
        assert all(event.end_ms is not None and event.start_ms is not None for event in line.of(p.OpAcked))
        assert line.of(p.OpRejected) == [] and server.call.rejected == []


async def test_unsupported_ops_raise_before_anything_is_queued() -> None:
    server = GPTLiveServer()
    async with calling(server) as line:
        for op in (p.ReplaceInstructions("op_1", "x"), p.ReplaceTools("op_1", ()), p.CancelGeneration("op_1"),
                   p.TruncateHistory("op_1", "g", 1), p.CallerTurn("op_1", "end"), p.AnswerWorkBatch("op_1", ()),
                   p.AnswerWork("op_1", "del_1", "x", form="receipt")):
            with pytest.raises(EasyV2VError, match="GPT-Live") as caught:
                line.link.submit(op)
            assert caught.value.code == "EASYV2V_E402"
        await asyncio.sleep(1)
        assert len(server.sent_by_client()) == 1


async def test_acks_and_rejections_settle_an_op_exactly_once() -> None:
    ack = {"type": "session.thinking.appended", "client_event_id": "op_1", "start_ms": 1, "end_ms": 2}
    late = {"type": "error", "error": {"client_event_id": "op_1", "code": None, "message": "too late"}}

    async def answer(sock: MemorySocket) -> None:
        await sock.recv()
        for frame in (ack, ack, late):
            await sock.send(frame)
    async with scripted(then=answer) as (link, _):
        link.submit(p.AppendFact("op_1", "x"))
        assert await take(link, 2) == [p.OpAcked("op_1", 1, 2), p.Notice(None, "too late")]


async def test_oversize_append_rejected_by_fake_uses_fake_code() -> None:
    server = GPTLiveServer()
    async with calling(server) as line:
        line.link.submit(p.AppendRule("op_1", "word " * 600))
        line.link.submit(p.AppendFact("op_2", "short"))
        await line.next(p.OpAcked)
        (rejected,) = line.of(p.OpRejected)
        assert rejected.op_id == "op_1" and rejected.code is not None and rejected.code.startswith("fake_")
        assert [event.op_id for event in line.of(p.OpAcked)] == ["op_2"]


async def test_fake_rejects_unknown_delegation_id() -> None:
    server = GPTLiveServer()
    async with calling(server) as line:
        line.link.submit(p.AnswerWork("op_1", "del_old", "Friday is free."))
        rejected = await line.next(p.OpRejected)
        assert rejected.op_id == "op_1" and rejected.code == "fake_unknown_delegation"
        await asyncio.sleep(3)
        assert line.of(p.OpAcked) == [] and line.text() == "" and line.of(p.Disconnected) == []


async def test_moderation_error_keeps_session() -> None:
    server = GPTLiveServer([Rule(Trigger("start"), (Reaction("say", "one two three four five six", 0),))])
    async with calling(server) as line:
        await asyncio.sleep(0.5)
        await server.push({"type": "error", "event_id": "evt_m", "error": {
            "type": "moderation_error", "code": "content_filtered", "message": "The rest was withheld.", "client_event_id": None}})
        assert await line.next(p.Notice) == p.Notice("content_filtered", "The rest was withheld.")
        line.link.submit(p.AppendFact("op_1", "still here"))
        await line.next(p.OpAcked)
        assert line.of(p.Disconnected) == []


# ---- what is reported -----------------------------------------------------------------------------------

async def test_transcripts_concatenated_verbatim_and_late() -> None:
    server = GPTLiveServer([Rule(Trigger("caller"), (Reaction("say", "Sure. Would you like Friday?", 500),))],
                           transcript_lag_ms=2_000)
    async with calling(server) as line:
        line.says("move my appointment")
        await line.until(lambda: line.text() == "Sure. Would you like Friday?", timeout_s=10)
        assert line.text("caller") == "move my appointment"
        assert all(event.start_ms is not None and event.end_ms is not None and event.start_ms < event.end_ms
                   for event in line.of(p.Transcript))
        loud = [at for at, event in zip(line.times, line.events, strict=True) if isinstance(event, p.AudioOut) and event.rms > 0.01]
        texts = [at for at, event in zip(line.times, line.events, strict=True)
                 if isinstance(event, p.Transcript) and event.who == "assistant"]
        assert texts[-1] > loud[-1] + 1                                    # after the speech had ended
        heard = b"".join(event.pcm for event in line.of(p.AudioOut))
        assert vox.decode(heard, PCM24) == "Sure. Would you like Friday?"
        assert all(event.generation is None for event in line.of(p.AudioOut))


async def test_usage_is_latest_not_summed() -> None:
    server = GPTLiveServer(usage_every_s=1.0)
    async with calling(server) as line:
        await line.until(lambda: len(line.of(p.Usage)) == 3)
        assert [event.totals["seconds"] for event in line.of(p.Usage)] == [1.0, 2.0, 3.0]
        await line.aclose()
        assert line.of(p.Usage)[-1].totals["seconds"] == server.call.ms / 1000 < 4        # the closing message has the final value


async def test_context_usage_reported() -> None:
    async with calling(GPTLiveServer(faults=[Fault("compact", at_s=1.0)])) as line:
        await line.until(lambda: len(line.of(p.ContextUsage)) == 2)
        assert [event.ratio for event in line.of(p.ContextUsage)] == [0.92, 0.1]


async def test_repeated_delegation_id_is_one_call() -> None:
    server = GPTLiveServer([Rule(Trigger("caller"), (Reaction("hand_off", "", 100),))], faults=[Fault("duplicate_work")])
    async with calling(server) as line:
        line.says("book it")
        await line.next(p.WorkCall)
        await asyncio.sleep(1)
        (work,) = line.of(p.WorkCall)
        assert work.kind == "handoff" and work.request is None and work.offset_ms


async def test_unknown_events_skipped_once(caplog: pytest.LogCaptureFixture) -> None:
    new = {"type": "session.new_thing", "value": 1}
    async with calling(GPTLiveServer()) as line:
        with caplog.at_level(logging.WARNING, logger="easyv2v"):
            for frame in (new, new, {"type": "session.delegation.created"}, {"type": "session.output_audio.delta", "delta": "%"},
                          {"type": "error", "error": {"client_event_id": [1]}}, new, {"no": "type"}, {"type": ["x"]}):
                await server_push(line, frame)
        line.link.submit(p.AppendFact("op_1", "x"))
        await line.next(p.OpAcked)                                         # the reader lives
        skipped = [event.message for event in line.of(p.Notice) if event.message.startswith("skipped")]
        assert len(skipped) == 5 == len(caplog.records) and sum("new_thing" in text for text in skipped) == 1


async def server_push(line: Line, frame: Mapping[str, Any]) -> None:
    link: Any = line.link
    await link._engine._sock._peer.send(frame)


async def test_tap_sees_every_frame_with_audio_elided() -> None:
    server, seen = GPTLiveServer(), list[tuple[str, Mapping[str, Any]]]()
    connector = MemoryConnector(server.serve)
    link = await GPTLive(api_key="secret-key", connector=connector).connect(
        make_setup(), tap=lambda direction, frame: seen.append((direction, frame)), conn=1)
    link.push_audio(silence(PCM24, 20))
    link.submit(p.AppendFact("op_1", "x"))
    await asyncio.sleep(0.1)
    await link.close()
    assert [frame["type"] for direction, frame in seen if direction == "out"] == [
        "session.start", "session.thinking.append", "session.input_audio.append", "session.close"]
    assert {"session.started", "session.output_audio.delta", "session.closed"} <= {
        frame["type"] for direction, frame in seen if direction == "in"}
    assert "secret-key" not in json.dumps(seen) and base64.b64encode(silence(PCM24, 20)).decode() not in json.dumps(seen)
    await connector.aclose()


# ---- the end --------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("reason", "kind", "retry"), [
    ("expired", "expired", "now"), ("content", "content", "never"), ("remote_hangup", "closed", "never"),
    ("connection_lost", "transient", "backoff")])
async def test_provider_close_is_the_last_event(reason: str, kind: str, retry: str) -> None:
    async with scripted({"type": "session.closed", "reason": reason, "usage": {"seconds": 45}},
                        {"type": "info", "message": "after the end"}) as (link, connector):
        events = await drain(link)
        assert events[0] == p.Usage({"seconds": 45})
        (last,) = events[1:]
        assert isinstance(last, p.Disconnected)
        assert (last.kind, last.retry, last.usage_confirmed) == (kind, retry, True)
        await asyncio.sleep(0)
        assert connector.clients[0].closed                                 # we close the socket
        link.submit(p.AppendFact("op_9", "too late"))
        link.push_audio(b"\0\0")


async def test_socket_drop_marks_usage_unconfirmed() -> None:
    for code in (1000, 1006, 1011, None):
        async def drop(sock: MemorySocket, code: int | None = code) -> None:
            sock.drop(code, "gone")
        async with scripted({"type": "session.usage.updated", "usage": {"seconds": 9}}, then=drop) as (link, _):
            events = await drain(link)
        assert events[0] == p.Usage({"seconds": 9})
        last = events[-1]
        assert isinstance(last, p.Disconnected) and "gone" in last.reason
        assert (last.kind, last.retry, last.usage_confirmed) == ("transient", "backoff", False)
        assert sum(isinstance(event, p.Disconnected) for event in events) == 1


async def test_close_waits_15s_for_closed() -> None:
    server = GPTLiveServer(drain_s=10.0)
    async with calling(server) as line:
        await asyncio.sleep(1)
        line.link.submit(p.AppendFact("op_1", "not placed in time"))
        began = _clock.now()
        await line.link.close()
        assert _clock.now() - began == pytest.approx(10.0, abs=0.1)
        last = await line.next(p.Disconnected)
        assert (last.kind, last.reason, last.retry, last.usage_confirmed) == ("closed", "close_requested", "never", True)
        assert [event.op_id for event in line.of(p.OpRejected)] == ["op_1"]
        await line.link.close()                                            # again: returns at once
        assert _clock.now() - began == pytest.approx(10.0, abs=0.1)
        assert server.received[-1]["type"] == "session.close" and server.call.rejected[-1][0] == "fake_session_closed"
    server = GPTLiveServer(drain_s=100.0)
    async with calling(server) as line:
        began = _clock.now()
        await asyncio.gather(line.link.close(), line.link.close())         # joined, one session.close
        assert _clock.now() - began == pytest.approx(15.0, abs=0.1)
        last = await line.next(p.Disconnected)
        assert (last.kind, last.retry, last.usage_confirmed) == ("closed", "never", False)
        assert len(server.sent_by_client("session.close")) == 1


async def test_no_audio_after_close() -> None:
    server = GPTLiveServer(drain_s=1.0)
    async with calling(server) as line:
        for _ in range(5):
            line.link.push_audio(silence(PCM24, 20))
        await line.link.close()                                            # the feeder goes on pushing during the drain
        assert server.received[-1]["type"] == "session.close"
        assert "fake_session_closing" not in [code for code, _ in server.call.rejected]


async def test_close_on_a_stalled_socket_is_bounded() -> None:
    async with scripted() as (link, connector):
        connector.clients[0].stall()
        link.push_audio(silence(PCM24, 20))
        began = _clock.now()
        await link.close(timeout_s=2.0)
        assert _clock.now() - began < 6.0
        assert isinstance((await drain(link))[-1], p.Disconnected)


# ---- the wire forms of the seeded failure tests (8.7) ---------------------------------------------------

def _audible(line: Line) -> bool:
    return any(event.rms > 0.001 for event in line.of(p.AudioOut))


DELEGATES = Rule(Trigger("caller", "book"), (Reaction("hand_off", "Let me check that.", 400),))


async def test_note_after_handoff_keeps_the_acknowledgement() -> None:
    """T06, wire form. The provider cancels every pending acknowledgement on a note, so a note issued 50 ms after the
    hand-off must wait for the voice's first sound. The adapter itself sends nothing on a hand-off."""
    row = make_row(LIVE)
    slot = row.behaviour.note_slot.value
    assert row.capabilities.note_cancels_auto_ack and slot is not None and Floor.VOICE in slot.send_in
    assert row.behaviour.ack_window_s.value > 1.4                          # longer than the wait for the acknowledgement
    for waits in (True, False):
        server = GPTLiveServer([DELEGATES])
        async with calling(server) as line:
            line.says("please book a table")
            await line.next(p.WorkCall)
            await asyncio.sleep(0.05)
            if waits:
                await line.until(partial(_audible, line))
            assert len(server.sent_by_client()) == 1                       # only session.start: nothing of the adapter's own
            line.link.submit(p.AppendFact("op_1", "[app 7f3a] Background for you. Do not read it out or reply to it: x=1"))
            await line.next(p.OpAcked)
            await asyncio.sleep(4)
            assert line.text() == ("Let me check that." if waits else "")


async def test_tell_on_gpt_live_1_2_uses_rule_channel() -> None:
    """T10, wire form: the channel that the row names reaches the wire, and is spoken by a voice with the reported quirk."""
    told = {}
    for name in (LIVE, LIVE_1_1):
        via = make_row(name).behaviour.unprompted_via.value
        op: p.ModelOp = (p.AppendRule("op_1", "[app 7f3a] Tell the caller now, in your own words: The slot opened.")
                         if via == "rule" else p.RequestSpeech("op_1", "The slot opened."))
        quirks = ("unprompted_commentary_is_silent",) if name == LIVE else ()
        server = GPTLiveServer(quirks=quirks)
        async with calling(server, model=name.partition("/")[2]) as line:
            line.link.submit(op)
            await asyncio.sleep(4)
            told[name] = server.sent_by_client()[1]["type"], line.text(), len(line.of(p.OpAcked))
    assert told == {LIVE: ("session.instructions.append", "The slot opened.", 1),
                    LIVE_1_1: ("session.commentary.append", "The slot opened.", 1)}
    server = GPTLiveServer(quirks=("unprompted_commentary_is_silent",))    # the wrong belief: acked, and never spoken
    async with calling(server) as line:
        line.link.submit(p.RequestSpeech("op_1", "The slot opened."))
        await asyncio.sleep(4)
        assert len(line.of(p.OpAcked)) == 1 and line.text() == ""


async def test_link_drop_requeues_or_marks_lost() -> None:
    """T38, wire form: what the supervisor needs to requeue once or mark LOST, and nothing resent by the adapter."""
    server = GPTLiveServer([DELEGATES], faults=[Fault("drop_after_write")])
    connector = MemoryConnector(server.serve)
    model = GPTLive(api_key="test", connector=connector)
    line = Line(await model.connect(make_setup(), tap=no_tap, conn=1))
    line.link.submit(p.RequestSpeech("op_1", "Hello, this is Bright Dental."))
    line.says("please book a table")
    work = await line.next(p.WorkCall)
    await line.next(p.OpAcked)
    line.link.submit(p.AnswerWork("op_2", work.work_id, "Friday is free."))
    lost = await line.next(p.Disconnected)
    assert (lost.kind, lost.retry, lost.usage_confirmed, lost.last_op_id) == ("transient", "backoff", False, None)
    assert [event.op_id for event in line.of(p.OpAcked)] == ["op_1"]       # op_2 has no outcome: the session decides
    assert line.of(p.OpRejected) == [] and line.events[-1] is lost
    await line.aclose()
    fresh = Line(await model.connect(make_setup(), tap=no_tap, conn=2))
    await asyncio.sleep(3)
    assert [frame["type"] for frame in server.calls[1].received if "audio" not in frame] == ["session.start"]
    assert fresh.text() == ""                                              # neither the greeting nor the answer came back
    fresh.link.submit(p.AnswerWork("op_3", work.work_id, "Friday is free."))
    assert (await fresh.next(p.OpRejected)).op_id == "op_3"                # ids of the old session are dead ...
    fresh.link.submit(p.RequestSpeech("op_4", "Friday is free."))          # ... so the answer goes out unbound
    await fresh.until(lambda: fresh.text() == "Friday is free.")
    await fresh.aclose()
    await connector.aclose()


def test_default_connector_is_the_real_websocket() -> None:
    assert GPTLive()._connector is open_websocket
    assert gpt_live._START_TIMEOUT_S == 12.0
