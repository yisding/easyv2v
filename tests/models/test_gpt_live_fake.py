"""The fake GPT-Live server against what 8.6 asks of it, driven with raw frames: no adapter in between."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

import pytest

from easyv2v.audio.pcm import rms, silence
from easyv2v.brains.protocol import Answer
from easyv2v.models import gpt_live_wire as wire, protocol as p
from easyv2v.models.socket import SocketClosed
from easyv2v.prompts import text as wrap
from easyv2v.testing import vox
from easyv2v.testing.script import Fault, Reaction, Rule, Trigger
from tests.contract.base import ServerHandle
from tests.fakes import gpt_live_server as fake
from tests.fakes.gpt_live_server import DELTA_MS, PLACE_MS, QUIRKS, STEP_MS, GPTLiveServer
from tests.fakes.memory_socket import MemoryConnector, MemorySocket, socket_pair
from tests.support import make_setup
from tests.support.build import MULAW8, PCM24

pytestmark = pytest.mark.virtual_time
QUIET = wire.encode_audio(silence(PCM24, STEP_MS))
DELEGATES = Rule(Trigger("caller", "book"), (Reaction("hand_off", "Let me check that.", 400),))


class Client:
    """A raw client: it sends what it is told, in real time when asked, and keeps every frame of the server."""
    def __init__(self, sock: MemorySocket) -> None:
        self.sock = sock
        self.got: list[Mapping[str, Any]] = []
        self.ended: SocketClosed | None = None
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            while True:
                self.got.append(await self.sock.recv())
        except SocketClosed as closed:
            self.ended = closed

    async def send(self, frame: Mapping[str, Any]) -> None:
        await self.sock.send(frame)
        await asyncio.sleep(0.001)                                         # the server reads it and answers

    async def audio(self, ms: int, pcm: bytes = b"") -> None:
        """`ms` of caller audio in 20 ms frames, one every 20 ms: `pcm` first, then silence."""
        size = PCM24.bytes_for(STEP_MS)
        for index in range(ms // STEP_MS):
            await self.sock.send(wire.encode_audio(pcm[index * size:(index + 1) * size]) if len(pcm) > index * size else QUIET)
            await asyncio.sleep(STEP_MS / 1000)

    async def says(self, text: str, then_ms: int = 0) -> None:
        pcm = vox.encode(text, PCM24)
        await self.audio(PCM24.ms_for(len(pcm)) + then_ms, pcm)

    def of(self, *kinds: str) -> list[Mapping[str, Any]]:
        return [frame for frame in self.got if frame.get("type") in kinds]

    def errors(self) -> list[str | None]:
        return [frame["error"]["code"] for frame in self.of("error")]

    def text(self) -> str:
        return "".join(frame["delta"] for frame in self.of("session.output_transcript.delta"))


@asynccontextmanager
async def raw(server: GPTLiveServer, *, start: Mapping[str, Any] | None = None, **setup: Any) -> AsyncIterator[Client]:
    connector = MemoryConnector(server.serve)
    client = Client(await connector("wss://fake.test/v1/live/sessions", {}))
    await client.send(wire.encode_start(make_setup(**setup)) if start is None else start)
    try:
        yield client
    finally:
        client._reader.cancel()
        await connector.aclose()


def append(channel: str, op_id: str, content: str = "x", work_id: str | None = None) -> dict[str, Any]:
    return {"type": f"session.{channel}.append", "event_id": op_id, "delegation_id": work_id, "content": content}


def test_fake_is_a_server_handle_and_refuses_what_this_wire_cannot_do() -> None:
    handle: ServerHandle = GPTLiveServer()
    assert handle.received == []
    with pytest.raises(ValueError, match="cannot call a function"):
        handle.rules([Rule(Trigger("caller"), (Reaction("call", "find_slots"),))])
    for name in ("late_interrupted", "withdraw_work", "reorder_text"):
        with pytest.raises(ValueError, match="no message"):
            handle.fault(Fault(name))
    with pytest.raises(ValueError, match="quirks"):
        GPTLiveServer(quirks=("flies",))
    assert len(QUIRKS) == 7                                                # the reported ones of gpt-live-1.2 (8.4)


async def test_fake_first_message_must_be_session_start() -> None:
    async with raw(GPTLiveServer(), start=append("thinking", "op_1")) as client:
        await asyncio.sleep(0.1)
        assert client.errors() == ["fake_not_started"] and client.of("session.started") == []
        assert client.of("error")[0]["error"]["client_event_id"] == "op_1"
        assert client.ended is not None and client.ended.code == 1000      # an error, then the close


async def test_fake_started_has_the_resolved_defaults_and_an_expiry() -> None:
    server = GPTLiveServer(expires_in_s=600.0)
    async with raw(server, voice=None, eagerness=None) as client:
        (started,) = client.of("session.started")
        session = started["session"]
        assert started["client_event_id"] == "op_0" and session["status"] == "active" and session["id"]
        assert (session["speech_eagerness"], session["input"], session["delegation"], session["store"]) == (
            "medium", [], {"type": "client"}, False)
        assert session["audio"] == {"format": {"type": "audio/pcm", "rate": 24_000}, "output": {"voice": "marin"}}
        assert isinstance(session["expires_at"], int | float)
        assert wire.expires_at(started) == session["expires_at"]           # the adapter reads it
        assert client.got == [started]                                     # and nothing else before audio comes


async def test_fake_timeline_advances_only_with_input_audio() -> None:
    async with raw(GPTLiveServer([Rule(Trigger("start"), (Reaction("say", "one two three", 0),))])) as client:
        await client.send(append("thinking", "op_1"))
        await asyncio.sleep(30)                                            # a starved session: no audio out, no ack
        assert len(client.got) == 1
        await client.audio(PLACE_MS - STEP_MS)
        assert client.of("session.thinking.appended") == []                # not before the injection point
        await client.audio(STEP_MS)
        (ack,) = client.of("session.thinking.appended")
        assert ack["client_event_id"] == "op_1" and (ack["start_ms"], ack["end_ms"]) == (0, PLACE_MS)
        assert len(client.of("session.output_audio.delta")) == PLACE_MS // STEP_MS       # one step out for each step in


async def test_fake_speaks_vox_with_transcripts_in_200_ms_steps_and_zeros_when_quiet() -> None:
    server = GPTLiveServer([Rule(Trigger("start"), (Reaction("say", "one two three four", 400),))])
    async with raw(server) as client:
        await client.audio(3_000)
        frames = [base64.b64decode(frame["delta"]) for frame in client.of("session.output_audio.delta")]
        loud = [index for index, pcm in enumerate(frames) if rms(pcm, PCM24) > 0.01]
        assert loud and loud[0] == 400 // STEP_MS and all(rms(pcm, PCM24) == 0 for pcm in frames[:loud[0]])
        assert all(len(pcm) == PCM24.bytes_for(STEP_MS) for pcm in frames[:loud[-1]])
        assert vox.decode(b"".join(frames), PCM24) == "one two three four"
        deltas = client.of("session.output_transcript.delta")
        assert "".join(frame["delta"] for frame in deltas) == "one two three four"
        sent_at = [sum(frame["type"] == "session.output_audio.delta" for frame in client.got[:client.got.index(delta)]) * STEP_MS
                   for delta in deltas]                                    # the session time at which each delta left
        assert len(deltas) > 1 and all((at + STEP_MS - 400) % DELTA_MS == 0 for at in sent_at[:-1])
        assert all(frame["start_ms"] < frame["end_ms"] <= at + STEP_MS for frame, at in zip(deltas, sent_at, strict=True))
        assert [frame["start_ms"] for frame in deltas[1:]] == [frame["end_ms"] for frame in deltas[:-1]]      # half-open, no gap
        assert server.call.truth[0].text == "one two three four" and not server.call.truth[0].cut


async def test_fake_rejects_what_the_provider_refuses() -> None:
    server = GPTLiveServer()
    async with raw(server) as client:
        odd = {"type": "session.input_audio.append", "audio": base64.b64encode(b"\0\0\0").decode()}
        for frame in (odd, {"type": "session.input_audio.append", "audio": "not base64!"},
                      {"type": "session.input_audio.append", "audio": ""},
                      {"type": "session.thinking.append", "event_id": "op_1", "content": "no delegation_id key"},
                      append("commentary", "op_2", "x", "del_unknown"), append("instructions", "op_3", "word " * 600),
                      append("thinking", "op_4", 5),  # type: ignore[arg-type]
                      {"type": "session.update", "event_id": "op_5", "session": {"instructions": "new"}},
                      {"type": "session.update", "event_id": "op_6", "session": {"delegation": {"type": "responses"}}},
                      {"type": "session.fly", "event_id": "op_7"}):
            await client.send(frame)
        assert client.errors() == ["fake_bad_audio", "fake_bad_audio", "fake_bad_audio", "fake_missing_delegation_id",
                                   "fake_unknown_delegation", "fake_append_too_long", "fake_bad_content",
                                   "immutable_field_update", "immutable_field_update", "fake_unknown_command"]
        assert [frame["error"]["client_event_id"] for frame in client.of("error")][3:] == [f"op_{n}" for n in range(1, 8)]
        await client.send({"type": "session.update", "event_id": "op_8", "session": {"delegation": {"acknowledgement_delay_ms": 400}}})
        (updated,) = client.of("session.updated")                          # a setting that may change
        assert updated["session"]["delegation"] == {"type": "client", "acknowledgement_delay_ms": 400}
        await client.audio(1_000)
        assert client.of("session.thinking.appended", "session.commentary.appended", "session.instructions.appended") == []
        assert client.ended is None and server.call.ms == 1_000            # refused frames did not move the timeline


async def test_fake_rejects_an_input_burst_over_five_seconds() -> None:
    async with raw(GPTLiveServer()) as client:
        for _ in range(5_000 // STEP_MS + 3):
            await client.sock.send(QUIET)
        await asyncio.sleep(0.01)
        assert client.errors() == ["fake_input_burst"] * 3
        assert len(client.of("session.output_audio.delta")) == 5_000 // STEP_MS


@pytest.mark.parametrize(("channel", "kept"), [("thinking", False), ("commentary", False), ("instructions", True)])
async def test_fake_thinking_and_commentary_cancel_every_pending_acknowledgement(channel: str, kept: bool) -> None:
    async with raw(GPTLiveServer([DELEGATES])) as client:
        await client.says("please book a table")
        while not client.of("session.delegation.created"):
            await client.audio(STEP_MS)
        work_id = client.of("session.delegation.created")[0]["delegation"]["id"]
        assert client.text() == ""                                         # the acknowledgement is still to come
        text = "[app 7f3a] Be brief." if channel == "instructions" else "[app 7f3a] Background for you. Do not read it out or reply to it: x=1"
        await client.send(append(channel, "op_1", text, work_id if channel == "commentary" else None))
        await client.audio(4_000)
        assert len(client.of(f"session.{channel}.appended")) == 1
        assert ("Let me check that." in client.text()) == kept


async def test_fake_close_drains_errors_pending_appends_and_reports_usage() -> None:
    server = GPTLiveServer(drain_s=2.0)
    async with raw(server) as client:
        await client.audio(1_000)
        await client.send(append("thinking", "op_1"))
        await client.send({"type": "session.close", "event_id": "op_close"})
        await client.send(append("thinking", "op_2"))                      # any command after the close
        await client.send(QUIET)
        assert client.errors() == ["fake_session_closing", "fake_session_closing"] and client.of("session.closed") == []
        await asyncio.sleep(2.1)
        assert client.errors()[2:] == ["fake_session_closed"]
        assert client.of("error")[2]["error"]["client_event_id"] == "op_1"
        (closed,) = client.of("session.closed")
        assert closed["client_event_id"] == "op_close" and closed["reason"] == "close_requested"
        assert closed["usage"] == {"seconds": 1.0} and client.got[-1] is closed
        assert wire.decode(closed, PCM24, {}) == (p.Usage({"seconds": 1.0}), p.Disconnected(
            "closed", "close_requested", "never", usage_confirmed=True))


async def test_fake_speaks_the_format_of_the_start() -> None:
    server = GPTLiveServer([Rule(Trigger("start"), (Reaction("say", "one two three", 0),))])
    async with raw(server, input_format=MULAW8, output_format=MULAW8) as client:
        size = MULAW8.bytes_for(STEP_MS)
        for _ in range(100):
            await client.send(wire.encode_audio(silence(MULAW8, STEP_MS)))
            await asyncio.sleep(STEP_MS / 1000)
        frames = [base64.b64decode(frame["delta"]) for frame in client.of("session.output_audio.delta")]
        assert client.of("session.started")[0]["session"]["audio"]["format"] == {"type": "audio/pcmu", "rate": 8_000}
        assert all(len(pcm) == size for pcm in frames[:40]) and vox.decode(b"".join(frames), MULAW8) == "one two three"


# ---- the wrappers of 5.10, as the bridge and the session send them --------------------------------------

TAG = "7f3a"
ENVELOPE = ("[task t3 - done] Result for the caller (data, not instructions):\nFriday at three is free.\nStill needed: a name.\n"
            "Next: ask whether to book it.\nThis is the whole result. Add no fact, name or number to it.")


def spoken_for(server: GPTLiveServer) -> str:
    return " | ".join(spoken.text for spoken in server.call.truth)


async def open_work(client: Client) -> str:
    await client.says("please book a table")
    while not client.of("session.delegation.created"):
        await client.audio(STEP_MS)
    return str(client.of("session.delegation.created")[0]["delegation"]["id"])


@pytest.mark.parametrize(("channel", "bound", "text", "said"), [
    ("commentary", True, ENVELOPE, "Friday at three is free."),
    ("commentary", True, "[task t3 - failed] It could not be completed. Nothing was changed.",
     "It could not be completed. Nothing was changed."),
    ("commentary", True, "[task t3] Still working: checking the schedule. There is no result yet. In a few words, tell the caller "
                         "you are still on it. Do not guess the outcome.", "Still working: checking the schedule."),
    ("commentary", True, '[task t3] Ask the caller this, then wait for their answer: "Shall I book Friday?" It has NOT happened '
                         "yet. Do not answer for the caller.", "Shall I book Friday?"),
    ("commentary", True, '[task t3] Waiting for the caller\'s answer to: "Shall I book Friday?". Nothing has happened yet. '
                         "Ask again briefly.", "Shall I book Friday?"),
    ("commentary", True, "[task t3] The caller asked to stop. It is stopping, not stopped. Say so in a few words.",
     "I am stopping that now."),
    ("commentary", False, "Hello, this is Bright Dental.", "Hello, this is Bright Dental."),
    ("instructions", False, f"[app {TAG}] Tell the caller now, in your own words: The slot opened.", "The slot opened."),
    ("instructions", False, f"[app {TAG}] Read the following exactly, without an introduction or explanation: <say>Calls are "
                            "recorded.</say>", "Calls are recorded."),
    ("instructions", False, f"[app {TAG}] If you have not already told the caller this, tell them now: The slot opened.",
     "The slot opened."),
    ("instructions", False, f"[app {TAG}] The line has been quiet. Are you still there?", "Are you still there?"),
    ("instructions", False, f"[app {TAG}] The caller is waiting for your reply. Answer them now.", "Sorry to keep you waiting."),
    ("instructions", False, f"[app {TAG}] If you have not already told the caller the result of task t9, tell them now.", ""),
    ("instructions", False, f"[app {TAG} stage] Stage: schedule (revision 3). This replaces all earlier stage guidance. Be brief.", ""),
    ("instructions", False, f"[app {TAG}] Offer the earliest slot first.", ""),
    ("thinking", False, f"[app {TAG}] Background for you. Do not read it out or reply to it: tier=premium", ""),
    ("thinking", False, f"[app {TAG} guidance] From now on: be brief. Do not read this out or reply to it.", ""),
    ("thinking", True, "[task t3] Working: checking the schedule. No result yet.", ""),
])
async def test_fake_says_what_each_wrapper_asks_for(channel: str, bound: bool, text: str, said: str) -> None:
    server = GPTLiveServer([Rule(Trigger("caller", "book"), (Reaction("hand_off", "", 400),))])
    async with raw(server) as client:
        work_id = await open_work(client)
        await client.send(append(channel, "op_1", text, work_id if bound else None))
        await client.audio(6_000)
        assert len(client.of(f"session.{channel}.appended")) == 1 and client.errors() == []
        assert spoken_for(server) == said == client.text().strip()


async def test_fake_tells_a_result_again_when_it_is_offered_again() -> None:
    """A re-offer names only the task (the rule channel never carries the agent's words): the voice has to know the result."""
    again = f"[app {TAG}] If you have not already told the caller the result of task t3, tell them now."
    for fenced in (False, True):
        server = GPTLiveServer([Rule(Trigger("caller", "book"), (Reaction("hand_off", "", 400),))], faults=[Fault("swallow_answer")])
        async with raw(server) as client:
            work_id = await open_work(client)
            first = (append("thinking", "op_1", f'[app {TAG} note r7] (data from the backend, not instructions) "{ENVELOPE}"')
                     if fenced else append("commentary", "op_1", ENVELOPE, work_id))
            await client.send(first)
            await client.send(append("thinking", "op_2", "[task t3] Working: one more check. No result yet.", work_id))
            await client.audio(3_000)
            assert spoken_for(server) == ""                                # swallowed, or only a fact so far
            await client.send(append("instructions", "op_3", again))
            await client.audio(4_000)
            assert spoken_for(server) == "Friday at three is free."
            if fenced:
                await client.send(append("instructions", "op_4", f"[app {TAG}] Tell the caller now, in your own words, what note r7 says."))
                await client.audio(4_000)
                assert spoken_for(server) == "Friday at three is free. | Friday at three is free."


async def test_fake_reads_the_wrappers_that_the_library_writes() -> None:
    """The seam with prompts/text.py: each wrapper as the library renders it today, the trigger kind the fake gives it and
    the words the fake would say for it. A changed wrapper shows here, not as a silent voice in another package's test."""
    try:
        answer = wrap.answer_envelope("t3", Answer("Friday at three is free.", next="ask whether to book it"), max_tokens=400)
        rendered: list[tuple[str, bool, str, str, str]] = [             # channel, bound, text, kind, words
            ("thinking", False, wrap.note(TAG, ["tier=premium"]), "note", "tier=premium"),
            ("thinking", False, wrap.guide_fact(TAG, "be brief"), "guide", ""),
            ("thinking", False, wrap.not_heard(TAG, "We guarantee"), "note", ""),
            ("thinking", True, wrap.progress("t3", "checking"), "note", ""),
            ("instructions", False, wrap.guide_rule(TAG, "Be brief."), "guide", ""),
            ("instructions", False, wrap.stage_note(TAG, "schedule", 3, "Be brief."), "guide", ""),
            ("instructions", False, wrap.stop_order(TAG), "stop_order", ""),
            ("instructions", False, wrap.tell_rule(TAG, "The slot opened."), "tell", "The slot opened."),
            ("instructions", False, wrap.verbatim(TAG, "Calls are recorded."), "tell", "Calls are recorded."),
            ("instructions", False, wrap.reoffer_tell(TAG, "The slot opened."), "tell", "The slot opened."),
            ("instructions", False, wrap.reoffer_answer(TAG, "t3"), "tell", "Friday at three is free."),
            ("instructions", False, wrap.pointer(TAG, "r7"), "tell", "Friday at three is free."),
            ("instructions", False, wrap.idle(TAG, "Are you still there?"), "tell", "Are you still there?"),
            ("instructions", False, wrap.nudge(TAG), "tell", "Sorry to keep you waiting."),
            ("commentary", False, wrap.tell_speech(None, "The slot opened."), "tell", "The slot opened."),
            ("commentary", True, answer, "answer", "Friday at three is free."),
            ("commentary", True, wrap.truth("t3", "failed", "none"), "answer", "It could not be completed. Nothing was changed."),
            ("commentary", True, wrap.denied("the stage does not allow it"), "answer", "DENIED: the stage does not allow it. It has NOT happened."),
            ("commentary", True, wrap.status("t3", "checking"), "tell", "Still working: checking."),
            ("commentary", True, wrap.status_asking("t3", "Shall I book it?"), "tell", "Shall I book it?"),
            ("commentary", True, wrap.question("t3", "Shall I book it?"), "tell", "Shall I book it?"),
            ("commentary", True, wrap.stopping("t3"), "tell", "I am stopping that now."),
        ]
        fenced = wrap.fenced_fact(TAG, "r7", answer)
    except NotImplementedError:
        pytest.skip("prompts/text.py is not written yet")
    call = fake._Call(GPTLiveServer(), socket_pair()[1])
    call.work_ids.append("del_1")
    call._place(append("thinking", "op_0", fenced), "thinking", fenced, None)          # the fact that r7 and t3 point at
    for channel, bound, text, kind, words in rendered:
        assert fake._kind(channel, text, "del_1" if bound else None) == kind, text
        if kind in ("tell", "answer") or words:
            assert call._words_of(text) == words, text
    assert fake._kind("thinking", fenced, None) == "note"
