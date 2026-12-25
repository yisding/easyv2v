"""A fake Live Interactions server for gemini-live-duplex-1.

Its frames are hand-written from the documentation, not recorded. It refuses what the provider documents as refused.
Error codes that are not documented begin with `fake_`."""

from __future__ import annotations

import asyncio
import base64
import random
from collections import deque
from collections.abc import Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

from easyv2v._clock import now
from easyv2v.audio.formats import AudioFormat
from tests.fakes.gemini_bidi_server import DELEGATE, OUT, WORD_MS, Ear, FakeCall, Frame, GeminiFake, speech

if TYPE_CHECKING:
    from easyv2v.testing.script import Fault, Reaction, Rule
    from tests.fakes.memory_socket import MemorySocket

TICK_MS = 100
_noise = random.Random(0)                                  # 100 ms between two utterances: RMS below 0.0007
_NOISE = b"".join(_noise.randint(-20, 20).to_bytes(2, "little", signed=True) for _ in range(OUT.bytes_for(TICK_MS) // 2))


class FakeLiveInteractionsServer(GeminiFake):
    """gemini-live-duplex-1. Audio never stops: zeros, then faint noise, then speech. Nothing interrupts it.

    ahead_ms: how much earlier than real time speech is delivered. batches: put the events of one step into one
    {"events": [...]} frame."""
    supported = frozenset({
        "slow_start", "start_error", "reject_op", "drop_link", "drop_after_write", "expire", "go_away", "mute_transcript",
        "late_transcript", "skip_handoff", "late_handoff", "empty_handoff", "duplicate_work", "swallow_answer",
        "never_yield", "no_reply", "speak_before_switch"})

    def __init__(self, rules: Sequence[Rule] = (), faults: Sequence[Fault] = (), *, ahead_ms: int = 2_500,
                 batches: bool = False) -> None:
        super().__init__(rules, faults)
        self.ahead_ms, self.batches = ahead_ms, batches
        self.calls: list[DuplexCall] = []
        self.interactions: dict[str, Interaction] = {}

    @property
    def call(self) -> DuplexCall:
        return self.calls[-1]

    def is_audio(self, frame: Mapping[str, Any]) -> bool:
        return frame.get("event_type") == "input.audio.append"

    async def serve(self, sock: MemorySocket) -> None:
        self.calls.append(DuplexCall(self, sock))
        await self.call.serve()


class Interaction:
    """What survives a reconnect with the same id."""
    def __init__(self, id: str, created: Mapping[str, Any]) -> None:
        self.id, self.created = id, created
        self.tools = _names(created.get("tools", ()))
        self.open: dict[str, str] = {}                     # calls that wait for a result
        self.results: list[Mapping[str, Any]] = []
        self.attached: DuplexCall | None = None
        self.over = False


class DuplexCall(FakeCall):
    def __init__(self, server: FakeLiveInteractionsServer, sock: MemorySocket) -> None:
        super().__init__(sock)
        self.server = server
        self.interaction = Interaction("", {})
        self._ear = Ear(AudioFormat("pcm16", 16_000), 500)
        self._words: deque[tuple[str, str]] = deque()      # (word, transcript id or "" for none) still to be spoken
        self._pcm = bytearray()                            # speech that is due, in the output format
        self._lead_ms = 0                                  # how far the delivered audio is ahead of real time
        self._heard_audio_at = 0.0
        self._transcripts = 0

    # ---- receiving ----
    async def run(self) -> None:
        if not await self._open_session():
            return
        while True:
            event = await self._next()
            kind = event["event_type"]
            if kind == "input.audio.append":
                self._hear(base64.b64decode(event["data"], validate=True))
                continue
            if self.server.due("drop_link") or self.server.due("drop_after_write"):
                return self.sock.drop(1006, "fake: the connection was lost")
            if kind == "interaction.complete":
                self.interaction.over = True
                await self.send({"event_type": "interaction.completed", "usage": {"total_tokens": 99}})
                return await self.sock.close(1000)
            if self.server.due("reject_op"):
                await self._error("fake_refused", f"This {kind} was refused.")
            elif kind == "interaction.update":
                await self._update(event)
            elif kind == "function_result":
                await self._result(event)
            elif kind == "input":
                await self._error("invalid_argument", "Text input events are not supported for this model.")
            else:
                self.server.unknown.append(event)
                await self._error("invalid_argument", f"Unknown event {kind}.")

    async def _next(self) -> Mapping[str, Any]:
        frame = await self.sock.recv()
        self.server._received.append(frame)
        return frame

    async def _open_session(self) -> bool:
        event = await self._next()
        kind, server = event.get("event_type"), self.server
        if slow := server.due("slow_start"):
            await asyncio.sleep(slow.ms / 1000)
        if server.due("start_error"):
            return await self._reject("permission_denied", "fake: this account has no access to the model.")
        if kind == "interaction.create":
            if problem := _create_problem(event):
                return await self._reject("invalid_argument", problem)
            self.interaction = Interaction(server.new_id("int_"), event)
            server.interactions[self.interaction.id] = self.interaction
            await self.send({"event_type": "interaction.created", "interaction_id": self.interaction.id})
        elif kind == "interaction.connect":
            known = server.interactions.get(event["id"])
            if known is None or known.over:
                return await self._reject("not_found", "The interaction was not found.")
            if known.attached is not None and known.attached.sock.closed is None:
                return await self._reject("failed_precondition", "Another client is attached to this interaction.")
            self.interaction = known
            await self.send({"event_type": "interaction.connected"})
        else:
            return await self._reject("invalid_argument", "The first event must create or connect an interaction.")
        self.interaction.attached = self
        if kind == "interaction.create":                   # after a reconnect it is not sent again
            await self.send({"event_type": "output.audio.start", "mime_type": "audio/pcm;rate=24000", "stream_id": "out_0"})
        self._heard_audio_at = now()
        self.spawn(self._stream())
        if kind == "interaction.create":
            self.react("start", "")
        for fault in server.scheduled():
            self.later(fault.at_s or 0.0, partial(self._strike, fault))
        for rule in server.timed_rules():
            self.later(rule.trigger.seconds, partial(self._act, rule.reactions))
        return True

    async def _reject(self, code: str, message: str) -> bool:
        await self._error(code, message)
        await self.sock.close(1000)
        return False

    async def _error(self, code: str, message: str) -> None:
        await self.send({"event_type": "error", "error": {"code": code, "message": message}})

    async def _update(self, event: Mapping[str, Any]) -> None:
        """A valid update gets no reply at all."""
        if "system_instruction" in event:
            await self._error("invalid_argument",
                              "Mid-session system_instruction updates are not supported for this model.")
        elif any(tool.get("type") != "function" for tool in event.get("tools", ())):
            await self._error("invalid_argument", "This mid-session tools update is not supported for this model.")
        elif "tools" in event:
            self.interaction.tools = _names(event["tools"])

    async def _result(self, event: Mapping[str, Any]) -> None:
        interaction = self.interaction
        if interaction.open.pop(event["call_id"], None) is None:
            return await self._error("invalid_argument", f"There is no open function_call {event['call_id']}.")
        if not isinstance(event["result"], Mapping) or not isinstance(event["is_error"], bool):
            return await self._error("invalid_argument", "function_result needs an object and is_error.")
        interaction.results.append(event["result"])
        if interaction.open:
            return
        told = [str(result.get("result") or result.get("reason") or result.get("question") or "")
                for result in interaction.results if result.get("status") not in ("working", "closed")]
        interaction.results.clear()
        if told and self.server.due("swallow_answer") is None:
            self.react("answer", "\n".join(told))

    def _hear(self, pcm: bytes) -> None:
        self._heard_audio_at = now()
        began, words = self._ear.hear(pcm)
        if began and self.server.due("never_yield") is None:
            self._words.clear()                            # it yields in its own stream; no event says so
        if words is not None:
            self.spawn(self._caller_said(words))

    async def _caller_said(self, words: str) -> None:
        late = self.server.due("late_transcript")
        if late is None:
            await self._caller_transcript(words)
        self.react("caller", words)
        if late is not None:
            await asyncio.sleep(late.ms / 1000)
            await self._caller_transcript(words)

    async def _caller_transcript(self, words: str) -> None:
        if words:
            id = self._transcript_id()
            await self.send({"event_type": "output.transcript.start", "transcript_id": id, "source": "user"},
                            {"event_type": "output.transcript.delta", "transcript_id": id, "text": words,
                             "transcription_type": "final"},
                            {"event_type": "output.transcript.stop", "transcript_id": id})

    # ---- acting ----
    def react(self, kind: str, text: str) -> None:
        reactions = self.server.answer_to(kind, text, self.interaction.tools)
        if reactions and not (kind != "start" and self.server.due("no_reply")):
            self.begin(self._perform(reactions, text))

    def _act(self, reactions: Sequence[Reaction]) -> None:
        self.begin(self._perform(reactions, ""))

    async def _perform(self, reactions: Sequence[Reaction], heard: str) -> None:
        for what, given, ms, shown in self.server.steps(reactions, heard):
            await asyncio.sleep(ms / 1000)
            if what == "calls":
                await self._call(given)
            else:
                await self._say(given, transcript=shown and self.server.due("mute_transcript") is None)

    async def _say(self, words: Sequence[str], *, transcript: bool) -> None:
        id = self._transcript_id() if transcript else ""
        if id:
            await self.send({"event_type": "output.transcript.start", "transcript_id": id, "source": "model",
                             "stream_id": "out_0"})
        self._words.extend((word, id) for word in words)
        while self._words or self._pcm:
            await asyncio.sleep(TICK_MS / 1000)
        if id:
            await self.send({"event_type": "output.transcript.stop", "transcript_id": id})

    async def _call(self, calls: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        made: list[Frame] = []
        for name, args in calls:
            id = self.server.new_id("call_")
            self.interaction.open[id] = name
            made.append({"event_type": "function_call", "call_id": id, "name": name, "arguments": dict(args)})
            if name == DELEGATE and self.server.due("duplicate_work"):
                made.append(made[-1])
        await self.send(*made)

    def _transcript_id(self) -> str:
        self._transcripts += 1
        return f"tr_{self._transcripts}"

    async def _stream(self) -> None:
        """The output stream: always there, speech ahead of real time."""
        spoke = False
        while True:
            if now() - self._heard_audio_at >= 60:         # it documents the end, not the event that tells
                self.interaction.over = True
                await self.send({"event_type": "interaction.completed", "status": {"code": 0, "message": "no input audio"}})
                return await self.sock.close(1000)
            while self._lead_ms <= 0 or (self._words or self._pcm) and self._lead_ms < self.server.ahead_ms:
                spoken: list[Frame] = []
                if not self._pcm and self._words:
                    word, id = self._words.popleft()
                    self._pcm += speech(word)
                    spoke = True
                    if id:
                        spoken.append({"event_type": "output.transcript.delta", "transcript_id": id, "text": word + " ",
                                       "transcription_type": "final"})
                size = OUT.bytes_for(TICK_MS)
                pcm = bytes(self._pcm[:size]) or (_NOISE[:size] if spoke else b"\x00" * size)
                del self._pcm[:size]
                await self.send({"event_type": "output.audio.append", "stream_id": "out_0",
                                 "data": base64.b64encode(pcm).decode()}, *spoken)
                self._lead_ms += TICK_MS
            await asyncio.sleep(TICK_MS / 1000)
            self._lead_ms -= TICK_MS

    def _strike(self, fault: Fault) -> None:
        if fault.name in ("drop_link", "drop_after_write"):
            self.sock.drop(1006, "fake: the connection was lost")
        elif fault.name in ("go_away", "expire"):
            self.spawn(self._drain(fault.ms / 1000))
        else:
            raise ValueError(f"{fault.name} cannot be placed in time: use nth")

    async def _drain(self, seconds: float) -> None:
        await self.send({"event_type": "interaction.requires_reconnection"})
        await asyncio.sleep(seconds)
        await self.sock.close(1000)

    async def send(self, *events: Frame) -> None:
        if self.server.batches:
            await self.sock.send({"events": list(events)})
        else:
            for event in events:
                await self.sock.send(event)


assert WORD_MS % TICK_MS == 0                              # a word is a whole number of steps


def _names(tools: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(tool["name"] for tool in tools if tool.get("type") == "function")


def _create_problem(event: Mapping[str, Any]) -> str | None:
    config = event.get("generation_config", {})
    audio = config.get("audio_config", {})
    for wrong, why in (
            (event.get("store") is not False, "store must be false for live interactions."),
            (config.get("thinking_level", "medium") not in ("low", "medium", "high"), "thinking_level is not supported."),
            (not isinstance(config.get("speech_config", []), list), "speech_config must be an array."),
            (bool(set(audio) - {"input_stream"}), "Voice activity settings are not supported for this model."),
            ("previous_interaction_id" in event, "previous_interaction_id is not supported.")):
        if wrong:
            return why
    return None
