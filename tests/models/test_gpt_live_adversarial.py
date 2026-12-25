"""Attempts to break the GPT-Live link: slow sockets, odd frames, races around the end, and outcomes that come twice."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any

import pytest

from easyv2v import _clock
from easyv2v.audio.pcm import silence
from easyv2v.errors import EasyV2VError
from easyv2v.models import gpt_live_wire as wire, protocol as p
from easyv2v.models.gpt_live import GPTLive
from tests.fakes.gpt_live_server import GPTLiveServer
from tests.fakes.memory_socket import MemoryConnector, MemorySocket
from tests.support import make_setup
from tests.support.build import PCM24

pytestmark = pytest.mark.virtual_time
STARTED = {"type": "session.started", "event_id": "evt_s1", "client_event_id": "op_0", "session": {"id": "live_1"}}
THINKING, RULE, SPEECH = "session.thinking.appended", "session.instructions.appended", "session.commentary.appended"


def no_tap(direction: str, frame: Mapping[str, Any]) -> None:
    pass


@asynccontextmanager
async def linked(serve: Callable[[MemorySocket], Awaitable[None]]) -> AsyncIterator[tuple[p.ModelLink, MemoryConnector]]:
    connector = MemoryConnector(serve)
    link = await GPTLive(api_key="test", connector=connector).connect(make_setup(), tap=no_tap, conn=1)
    try:
        yield link, connector
    finally:
        await link.close(timeout_s=0.1)
        await connector.aclose()


def saying(*frames: Mapping[str, Any], before: tuple[Mapping[str, Any], ...] = (), drop: int | None = None,
           wait_for: int = 0) -> Callable[[MemorySocket], Awaitable[None]]:
    """A server that starts the session, reads `wait_for` client frames, says these frames, and then drops or waits."""
    async def serve(sock: MemorySocket) -> None:
        await sock.recv()
        for frame in (*before, STARTED):
            await sock.send(frame)
        for _ in range(wait_for):
            await sock.recv()
        for frame in frames:
            await sock.send(frame)
        if drop is not None:
            sock.drop(drop, "gone")
        while True:
            await sock.recv()
    return serve


async def drain(link: p.ModelLink) -> list[p.ModelEvent]:
    async with asyncio.timeout(60):
        return [event async for event in link.events()]


async def take(link: p.ModelLink, count: int) -> list[p.ModelEvent]:
    events: list[p.ModelEvent] = []
    async with asyncio.timeout(60):
        async for event in link.events():
            events.append(event)
            if len(events) == count:
                break
    return events


def wire_tasks() -> list[str]:
    return [task.get_name() for task in asyncio.all_tasks() if task.get_name().startswith(("wire:", "gpt-live:"))]


# ---- the close ------------------------------------------------------------------------------------------

async def test_close_is_written_after_the_audio_and_the_ops_that_wait() -> None:
    """On a socket that writes slowly, audio that was queued must not follow `session.close`: the provider refuses every
    command after it."""
    server = GPTLiveServer(drain_s=1.0)
    connector = MemoryConnector(server.serve)
    link = await GPTLive(api_key="test", connector=connector).connect(make_setup(), tap=no_tap, conn=1)
    await asyncio.sleep(0.1)
    connector.clients[0].stall()
    for _ in range(5):
        link.push_audio(silence(PCM24, 20))
    link.submit(p.AppendFact("op_1", "x"))
    closing = asyncio.create_task(link.close())
    await asyncio.sleep(0.5)
    link.push_audio(silence(PCM24, 20))                                    # the uplink does not know yet
    link.submit(p.AppendFact("op_2", "too late"))
    connector.clients[0].unstall()
    await closing
    kinds = [frame["type"] for frame in server.received]
    assert kinds[-1] == "session.close" and kinds.count("session.close") == 1
    assert kinds.index("session.thinking.append") < kinds.index("session.close")
    assert kinds.count("session.input_audio.append") == 5 and kinds.count("session.thinking.append") == 1
    assert [code for code, _ in server.call.rejected] == ["fake_session_closed"]      # op_1 was not placed in time
    events = await drain(link)
    assert [event for event in events if isinstance(event, p.OpRejected)] == [
        p.OpRejected("op_1", "fake_session_closed", "the session closed before the append was placed")]
    assert isinstance(events[-1], p.Disconnected) and events[-1].usage_confirmed
    await connector.aclose()


async def test_close_with_no_time_left_reports_an_unconfirmed_close() -> None:
    async with linked(saying()) as (link, connector):
        began = _clock.now()
        await link.close(timeout_s=0.0)
        assert _clock.now() - began < 5.0 and connector.clients[0].closed
        (last,) = [event for event in await drain(link) if isinstance(event, p.Disconnected)]
        assert (last.kind, last.retry, last.usage_confirmed) == ("closed", "never", False)
        await link.close()                                                 # again: nothing to do
    assert wire_tasks() == []


async def test_cancelled_close_leaves_no_task_and_no_open_socket() -> None:
    async with linked(saying()) as (link, connector):
        closing = asyncio.create_task(link.close())
        await asyncio.sleep(1.0)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert connector.clients[0].closed and wire_tasks() == []
        events = await drain(link)
        assert sum(isinstance(event, p.Disconnected) for event in events) == 1 and isinstance(events[-1], p.Disconnected)


async def test_provider_end_and_our_close_at_the_same_moment_give_one_disconnected() -> None:
    closed = {"type": "session.closed", "reason": "expired", "usage": {"seconds": 7}}
    async with linked(saying(closed, wait_for=1)) as (link, _):
        link.push_audio(silence(PCM24, 20))                                # the server answers it with the close
        await asyncio.gather(link.close(), link.close())
        events = await drain(link)
        assert [type(event) for event in events[-2:]] == [p.Usage, p.Disconnected]
        last = events[-1]
        assert isinstance(last, p.Disconnected) and (last.kind, last.usage_confirmed) == ("expired", True)
        assert sum(isinstance(event, p.Disconnected) for event in events) == 1
    assert wire_tasks() == []


async def test_events_after_the_end_returns_at_once() -> None:
    async with linked(saying(drop=1006)) as (link, _):
        first = await drain(link)
        assert isinstance(first[-1], p.Disconnected)
        assert await drain(link) == []                                     # not a wait for ever
        link.submit(p.AppendFact("op_1", "x"))
        link.push_audio(silence(PCM24, 20))
        with pytest.raises(EasyV2VError) as caught:                        # E402 does not depend on the state of the link
            link.submit(p.CancelGeneration("op_2"))
        assert caught.value.code == "EASYV2V_E402" and await drain(link) == []


# ---- outcomes -------------------------------------------------------------------------------------------

def test_error_is_matched_on_the_top_level_id_when_the_nested_one_is_not_ours() -> None:
    waiting = {"op_1": THINKING}
    for nested in ("evt_other", None, ["op_1"], 7):
        frame = {"type": "error", "client_event_id": "op_1", "error": {"client_event_id": nested, "code": "c", "message": "m"}}
        assert wire.decode(frame, PCM24, waiting) == (p.OpRejected("op_1", "c", "m"),)
    neither = {"type": "error", "client_event_id": "op_8", "error": {"client_event_id": "op_9", "code": "c", "message": "m"}}
    assert wire.decode(neither, PCM24, waiting) == (p.Notice("c", "m"),)
    assert wire.read_error(neither) == ("c", "m", "op_9")                  # with nothing to match: the nested one


@pytest.mark.parametrize("odd", [float("nan"), float("inf"), -float("inf"), True, 10 ** 400, "12", [1], {"ms": 1}, None])
def test_an_odd_number_never_costs_the_rest_of_its_frame(odd: Any) -> None:
    waiting = {"op_1": THINKING}
    assert wire.decode({"type": THINKING, "client_event_id": "op_1", "start_ms": odd, "end_ms": 40}, PCM24, waiting) == (
        p.OpAcked("op_1", None, 40),)
    assert wire.decode({"type": "session.output_transcript.delta", "delta": " hi", "start_ms": 1, "end_ms": odd}, PCM24, {}) == (
        p.Transcript("assistant", " hi", 1, None),)
    assert wire.decode({"type": "session.delegation.created", "offset_ms": odd, "delegation": {"id": "d1"}}, PCM24, {}) == (
        p.WorkCall("d1", "handoff"),)
    closed = wire.decode({"type": "session.closed", "reason": "expired", "usage": {"seconds": odd, "tokens": 3},
                          "context_window": {"usage_ratio": odd}}, PCM24, {})
    assert closed == (p.Usage({"tokens": 3.0}), p.Disconnected("expired", "expired", "now", usage_confirmed=True))
    assert wire.expires_at({"session": {"expires_at": odd}}) is None


async def test_acks_without_ids_settle_the_oldest_op_of_their_channel() -> None:
    frames = ({"type": RULE, "start_ms": 1, "end_ms": 2}, {"type": THINKING},
              {"type": "error", "error": {"client_event_id": "op_3", "code": None, "message": "no"}},
              {"type": THINKING}, {"type": SPEECH}, {"type": THINKING, "client_event_id": "op_4"}, {"type": THINKING})
    async with linked(saying(*frames, wait_for=4)) as (link, _):
        for op in (p.AppendFact("op_1", "a"), p.AppendRule("op_2", "b"), p.AppendFact("op_3", "c"), p.AppendFact("op_4", "d")):
            link.submit(op)
        assert await take(link, 4) == [p.OpAcked("op_2", 1, 2), p.OpAcked("op_1"), p.OpRejected("op_3", None, "no"),
                                       p.OpAcked("op_4")]
        await link.close(timeout_s=0.1)
        rest = await drain(link)                                           # the acks with nothing left to settle gave nothing
        assert [type(event) for event in rest] == [p.Disconnected]


async def test_rejected_op_with_a_fatal_code_makes_the_drop_final() -> None:
    refused = {"type": "error", "error": {"client_event_id": "op_1", "code": "insufficient_quota", "message": "No credit."}}
    async with linked(saying(refused, wait_for=1, drop=1006)) as (link, _):
        link.submit(p.AppendFact("op_1", "x"))
        events = await drain(link)
        assert events[0] == p.OpRejected("op_1", "insufficient_quota", "No credit.")
        last = events[-1]
        assert isinstance(last, p.Disconnected) and (last.kind, last.retry, last.usage_confirmed) == ("refused", "never", False)
        assert "insufficient_quota" in last.reason


async def test_frames_before_started_are_reported_in_order() -> None:
    early = ({"type": "info", "code": "notice", "message": "first"},
             {"type": "session.usage.updated", "usage": {"seconds": 0}}, {"type": "session.new_thing"})
    async with linked(saying(before=early)) as (link, _):
        events = await take(link, 3)
        assert events == [p.Notice("notice", "first"), p.Usage({"seconds": 0.0}),
                          p.Notice(None, "skipped: unknown event 'session.new_thing'")]


async def test_a_second_started_and_a_frame_that_is_no_object_do_not_end_the_reader() -> None:
    async with linked(saying(STARTED, STARTED, {"type": THINKING, "client_event_id": "op_1"}, wait_for=1)) as (link, _):
        link.submit(p.AppendFact("op_1", "x"))
        events = await take(link, 2)
        assert events == [p.Notice(None, "skipped: unknown event 'session.started'"), p.OpAcked("op_1")]
        take_frame: Any = link
        take_frame._take(["not", "an", "object"])                          # no socket of ours delivers one; still no crash
        take_frame._take({"type": THINKING, "client_event_id": {"a": 1}})
        (notice,) = await take(link, 1)
        assert isinstance(notice, p.Notice) and notice.message.startswith("skipped: a malformed list")


async def test_ops_keep_their_order_and_audio_stays_bounded_on_a_slow_socket() -> None:
    server = GPTLiveServer()
    connector = MemoryConnector(server.serve)
    link = await GPTLive(api_key="test", connector=connector).connect(make_setup(), tap=no_tap, conn=1)
    connector.clients[0].stall()
    for number in range(1, 201):
        link.push_audio(silence(PCM24, 20))
        link.submit(p.AppendFact(f"op_{number}", f"fact {number}"))
    await asyncio.sleep(0.2)
    connector.clients[0].unstall()
    await asyncio.sleep(0.2)
    sent = server.received[1:]
    assert [frame["event_id"] for frame in sent if "event_id" in frame] == [f"op_{number}" for number in range(1, 201)]
    audio = [index for index, frame in enumerate(sent) if frame["type"] == "session.input_audio.append"]
    assert 1 <= len(audio) <= 11                                           # one that was being written, and a lane of 200 ms
    assert audio[1:] == list(range(len(sent) - len(audio) + 1, len(sent))) # control went first
    await link.close()
    await connector.aclose()


# ---- anything at all ------------------------------------------------------------------------------------

_KINDS = ["session.output_audio.delta", "session.output_transcript.delta", "session.input_transcript.delta", THINKING, RULE,
          SPEECH, "error", "info", "session.delegation.created", "session.usage.updated", "session.started",
          "session.updated", "response.event", "x", None, 7]
_VALUES: list[Any] = [None, "", "AAAA", "AAA", "op_1", "op_2", "del_1", 3, -1.5, 1e308, 10 ** 400, True, [], ["a"], {},
                      {"id": "del_1"}, {"id": 4}, {"id": "del_2", "target": "client"}, {"seconds": "x"}, {"seconds": 4},
                      {"usage_ratio": 0.5}, {"client_event_id": []}, {"client_event_id": "op_1", "code": "c"},
                      {"client_event_id": "op_2", "code": "invalid_api_key", "message": 5}]
_NAMES = ["delta", "start_ms", "end_ms", "client_event_id", "error", "delegation", "offset_ms", "usage", "context_window",
          "reason", "message", "code", "session"]


@pytest.mark.parametrize("seed", range(8))
async def test_no_stream_of_frames_breaks_the_rules_of_a_link(seed: int) -> None:
    """Rule 1 and rule 3 of 5.2 under random frames: one Disconnected, last; at most one outcome per op; one call per id."""
    rng = random.Random(seed)
    frames: list[Mapping[str, Any]] = []
    for _ in range(400):
        frame = {name: rng.choice(_VALUES) for name in rng.sample(_NAMES, rng.randrange(len(_NAMES)))}
        frames.append({"type": rng.choice(_KINDS), **frame})
    ending = rng.choice(["closed", "drop", "ours"])
    if ending == "closed":
        frames.append({"type": "session.closed", "reason": rng.choice(["expired", "content", 5, None]), "usage": rng.choice(_VALUES)})
    async with linked(saying(*frames, wait_for=2, drop=1006 if ending == "drop" else None)) as (link, _):
        link.submit(p.AppendFact("op_1", "x"))
        link.submit(p.AppendRule("op_2", "y"))
        if ending == "ours":
            await asyncio.sleep(1.0)
            await link.close(timeout_s=0.5)
        events = await drain(link)
        assert all(isinstance(event, p.ModelEvent) for event in events)
        assert isinstance(events[-1], p.Disconnected) and sum(isinstance(event, p.Disconnected) for event in events) == 1
        assert events[-1].usage_confirmed == (ending == "closed")
        outcomes = [str(event.op_id) for event in events if isinstance(event, p.OpAcked | p.OpRejected)]
        assert sorted(outcomes) == sorted(set(outcomes)) and set(outcomes) <= {"op_1", "op_2"}
        calls = [event.work_id for event in events if isinstance(event, p.WorkCall)]
        assert sorted(calls) == sorted(set(calls)) and set(calls) <= {"del_1", "del_2"}
        skipped = [event.message for event in events if isinstance(event, p.Notice) and event.message.startswith("skipped")]
        assert len(skipped) == len(set(skipped))                           # each kind of trouble once
    assert wire_tasks() == []
