"""A fake GPT-Live service (/v1/live/sessions) for tests: real JSON frames over the in-memory socket.

Every frame shape is written by hand from docs/research/gpt-live-wire-reference.md; none was recorded. The session time
advances only with received input audio, as the reference infers for the real service. Error codes the provider does not
document start with `fake_`, so that nothing can come to depend on a guess. What a real voice does is unknown to it."""

from __future__ import annotations

import asyncio
import base64
import binascii
import re
from collections import deque
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from easyv2v import _clock
from easyv2v.audio.formats import AudioFormat
from easyv2v.audio.pcm import rms, silence
from easyv2v.models.protocol import Disconnected, ModelEvent, ModelLink, Transcript
from easyv2v.models.socket import SocketClosed
from easyv2v.testing import vox
from easyv2v.testing.script import Fault, Reaction, Rule
from easyv2v.text import estimate_tokens, is_backchannel

STEP_MS = 20
DELTA_MS = 200                                             # transcripts arrive in steps of this
PLACE_MS = 200                                             # from an append to the end of its injection
TURN_END_MS = 300                                          # quiet that ends a caller utterance
ACK_SPEECH_MS = 1_300                                      # from a delegation to the automatic spoken acknowledgement
GENERATION_MS = 800                                        # from a request to speak to its first sound
MAX_TOKENS, MAX_BURST_MS = 500, 5_000
SILENT_SEED = "say nothing until"                         # a seed that says this does not make the voice speak

_CODECS = {"audio/pcm": "pcm16", "audio/pcmu": "mulaw", "audio/pcma": "alaw"}
_START_FIELDS = {"model", "instructions", "input", "audio", "speech_eagerness", "delegation", "triggers", "store",
                 "safety_identifier"}
_PARTS = {"user": ("input_text",), "developer": ("input_text",), "assistant": ("output_text", "text")}
QUIRKS = ("append_cancels_auto_ack", "note_at_turn_end_suppresses_handoff", "quiet_line_note_is_spoken",
          "unprompted_commentary_is_silent", "answer_while_caller_talks_is_lost", "rule_cuts_speech", "yields_slowly")
LASTING = ("mute_transcript", "late_transcript", "drop_output_while_caller_speaks", "never_yield")     # with at_s: from then on
NOT_ON_THIS_WIRE = ("late_interrupted", "withdraw_work", "reorder_text")       # the provider has no such message
_TAG = re.compile(r"^\[(?:app|task)[^\]]*\]\s*")
_ASKS_TO_SPEAK = re.compile(r"Tell the caller now|Read the following exactly|If you have not already told|"
                            r"The line has been quiet|The caller is waiting")
_NOT_AN_ANSWER = re.compile(r"There is no result yet|Ask the caller this|Waiting for the caller's answer|"
                            r"The caller asked to stop")
_RESULT = re.compile(r"\[task (\S+?) - [^\]]+\]")           # the tag of a result: "[task t3 - done]"
_ASKED = re.compile(r"(?:wait for their answer|the caller's answer to): \"(.*?)\"\.? (?:It has NOT|Nothing has) happened", re.S)
_OUR_WORDS = re.compile(r"^(?:Background for you\. Do not read it out or reply to it:|Tell the caller now, in your own words:|"
                        r"If you have not already told the caller this, tell them now:|The line has been quiet\.)\s*")


_E = TypeVar("_E")


class ServerSocket(Protocol):
    """The server end of a connection: MemorySocket, or a wrapper of a real one."""
    async def send(self, frame: Mapping[str, Any]) -> None: ...
    async def recv(self) -> Mapping[str, Any]: ...
    async def close(self, code: int = 1000) -> None: ...
    def drop(self, code: int | None = 1006, reason: str = "") -> None: ...


@dataclass
class _Speech:
    text: str
    at_ms: int                                             # not before this session time
    transcript: bool = True
    auto_ack: bool = False
    lag_ms: int = 0
    pcm: bytes = b""
    start_ms: int = 0
    pos: int = 0
    words_sent: int = 0
    stop_ms: int | None = None                             # cut here


@dataclass
class _Armed:
    fault: Fault
    before: int                                            # occurrences before it was armed
    used: bool = False


@dataclass(frozen=True)
class Spoken:
    """Ground truth: what one utterance of the fake really was, up to where it was cut."""
    text: str
    start_ms: int
    end_ms: int
    cut: bool


@dataclass
class GPTLiveServer:
    """Implements ServerHandle. Pass `server.serve` to a MemoryConnector; it serves any number of connections.

    A fault without at_s applies to its nth occurrence: a connect, an append, an utterance, a hand-off, or for a link
    drop, an expiry, a compaction and the end of a caller turn. go_away has no message of its own on this wire: the next
    session is started with an early expires_at. With no rule for it, a caller turn is handed off when the prompt has a delegation policy that names a backend, and
    answered with "Okay." otherwise; requests to speak are spoken, notes and guides are silent, a stop order stops."""
    script: Sequence[Rule] = ()
    faults: Sequence[Fault] = ()
    quirks: Sequence[str] = ("append_cancels_auto_ack",)
    expires_in_s: float = 3_600.0
    drain_s: float = 0.0                                   # from session.close to session.closed
    transcript_lag_ms: int = 0
    usage_every_s: float = 60.0
    calls: list[_Call] = field(default_factory=list)

    def __post_init__(self) -> None:
        unknown = set(self.quirks) - set(QUIRKS)
        if unknown:
            raise ValueError(f"the GPT-Live fake does not have the quirks {sorted(unknown)}")
        self._rules: list[Rule] = []
        self._fired: set[int] = set()
        self._armed: list[_Armed] = []
        self._seen: dict[str, int] = {}
        self._work = 0
        self.rules(self.script)
        for fault in self.faults:
            self.fault(fault)

    # ---- ServerHandle ----
    def rules(self, rules: Sequence[Rule]) -> None:
        for rule in rules:
            if any(reaction.kind == "call" for reaction in rule.reactions):
                raise ValueError("a GPT-Live voice cannot call a function: use a hand_off reaction")
        self._rules += rules

    def fault(self, fault: Fault) -> None:
        if fault.name in NOT_ON_THIS_WIRE:
            raise ValueError(f"{fault.name}: GPT-Live has no message for this")
        self._armed.append(_Armed(fault, self._seen.get(fault.name, 0)))

    @property
    def received(self) -> Sequence[Mapping[str, Any]]:
        """Every client frame of every connection, in order."""
        return [frame for call in self.calls for frame in call.received]

    # ---- for tests ----
    @property
    def call(self) -> _Call:
        """The newest connection."""
        return self.calls[-1]

    def sent_by_client(self, *types: str) -> list[Mapping[str, Any]]:
        """Client frames without the audio, or those of the given types."""
        return [frame for frame in self.received
                if (frame.get("type") in types if types else frame.get("type") != "session.input_audio.append")]

    async def push(self, frame: Mapping[str, Any]) -> None:
        """Send any frame on the newest connection, between two frames of its own."""
        await self.call.sock.send(frame)

    async def serve(self, sock: ServerSocket) -> None:
        call = _Call(self, sock)
        self.calls.append(call)
        await call.run()

    # ---- shared by the connections ----
    def match(self, kind: str, text: str = "", seconds: float = 0.0, *, spent: Container[int] = ()) -> Rule | None:
        for rule in self._rules:
            trigger = rule.trigger
            if (trigger.kind == kind and trigger.contains.lower() in text.lower() and seconds >= trigger.seconds
                    and (rule.repeat or id(rule) not in self._fired) and id(rule) not in spent):
                self._fired.add(id(rule))
                return rule
        return None

    def hit(self, name: str, ms: int) -> Fault | None:
        """One more occurrence of what `name` can spoil. The fault, if it applies to this one."""
        self._seen[name] = seen = self._seen.get(name, 0) + 1
        for armed in self._armed:
            fault = armed.fault
            if fault.name != name or armed.used:
                continue
            if seen == armed.before + fault.nth if fault.at_s is None else ms >= fault.at_s * 1000:
                armed.used = fault.at_s is None or name not in LASTING
                return fault
        return None

    def due(self, name: str, ms: int) -> bool:
        """Has the moment of a fault with at_s come, for one that needs no occurrence?"""
        for armed in self._armed:
            if armed.fault.name == name and not armed.used and armed.fault.at_s is not None and ms >= armed.fault.at_s * 1000:
                armed.used = True
                return True
        return False

    def rules_of(self, kind: str) -> list[Rule]:
        return [rule for rule in self._rules if rule.trigger.kind == kind]

    def going_away(self) -> Fault | None:
        for armed in self._armed:
            if armed.fault.name == "go_away" and not armed.used:
                armed.used = True
                return armed.fault
        return None

    def new_work_id(self) -> str:
        self._work += 1
        return f"del_fake{self._work}"


class _Call:
    """One connection: one provider session and its timeline."""
    def __init__(self, server: GPTLiveServer, sock: ServerSocket) -> None:
        self.server = server
        self.sock = sock
        self.received: list[Mapping[str, Any]] = []
        self.rejected: list[tuple[str, str]] = []          # (code, message) of every refusal
        self.session: dict[str, Any] = {}
        self.fmt = AudioFormat()
        self.ms = 0                                        # session time
        self.caller_said: list[str] = []                   # what the voice understood, one item per utterance
        self.truth: list[Spoken] = []
        self.work_ids: list[str] = []
        self._out: deque[Mapping[str, Any]] = deque()
        self._events = 0
        self._state = "new"                                # new, active, closing, closed
        self._started_at = 0.0
        self._received_ms = 0
        self._input = bytearray()
        self._due: list[tuple[int, int, Callable[[], None]]] = []
        self._order = 0
        self._pending: list[str] = []                      # event ids of appends without an ack
        self._notes: list[int] = []                        # when each `thinking` append was received
        self._speech: list[_Speech] = []                   # the first one is being spoken once its time has come
        self._fenced: dict[str, str] = {}                  # note id -> the text of a fenced fact
        self._answers: dict[str, str] = {}                 # task id -> the newest result it was given
        self._utterance = bytearray()
        self._utterance_at = 0
        self._words_heard = 0
        self._talking = False
        self._last_voiced = -10_000
        self._last_sound = 0
        self._drops_output = False
        self._expires_ms = 0.0
        self._quiet_rules: set[int] = set()                # fired in this silence, or once for good
        self._said_any = {"input": False, "output": False}
        self._finishing: asyncio.Task[None] | None = None

    # ---- the connection ----
    async def run(self) -> None:
        try:
            while self._state != "closed":
                frame = await self.sock.recv()
                self.received.append(frame)
                await self._receive(frame)
                await self._flush()
            await self.sock.recv()                         # wait for the client to leave
        except SocketClosed:
            pass
        finally:
            if self._finishing is not None:
                self._finishing.cancel()

    async def _flush(self) -> None:
        while self._out:
            await self.sock.send(self._out.popleft())

    async def _receive(self, frame: Mapping[str, Any]) -> None:
        kind = str(frame.get("type"))
        if self._state == "new":
            await self._start(frame)
        elif self._state != "active":
            self._reject(frame, "fake_session_closing", "the session is closing and takes no more commands")
        elif kind == "session.input_audio.append":
            self._audio(frame)
        elif kind in ("session.instructions.append", "session.thinking.append", "session.commentary.append"):
            self._append(frame, kind.split(".")[1])
        elif kind == "session.update":
            self._update(frame)
        elif kind == "session.close":
            self._state = "closing"
            self._finishing = asyncio.create_task(self._finish(frame), name="fake-gpt-live:drain")
        else:
            self._reject(frame, "fake_unknown_command", f"unknown command {kind}")

    def _send(self, kind: str, answers: Mapping[str, Any] | None = None, **fields: Any) -> None:
        self._events += 1
        frame: dict[str, Any] = {"type": kind, "event_id": f"evt_{self._events}"}
        if answers is not None and answers.get("event_id") is not None:
            frame["client_event_id"] = answers["event_id"]
        self._out.append({**frame, **fields})

    def _reject(self, frame: Mapping[str, Any], code: str | None, message: str, param: str | None = None) -> None:
        self.rejected.append((code or "", message))
        self._events += 1
        self._out.append({"type": "error", "event_id": f"evt_{self._events}", "error": {
            "type": "invalid_request_error", "code": code, "message": message, "param": param,
            "client_event_id": frame.get("event_id")}})

    # ---- start and close ----
    async def _start(self, frame: Mapping[str, Any]) -> None:
        slow = self.server.hit("slow_start", 0)
        if slow is not None:
            await asyncio.sleep((slow.ms or 5_000) / 1000)
        problem = ("insufficient_quota", "You exceeded your current quota.", None) if self.server.hit(
            "start_error", 0) else self._start_problem(frame)
        if problem is not None:
            self._reject(frame, *problem)
            await self._flush()
            self._state = "closed"
            await self.sock.close(1000)
            return
        asked = frame["session"]
        audio = asked.get("audio") or {}
        encoded = audio.get("format") or {"type": "audio/pcm", "rate": 24_000}
        self.fmt = AudioFormat(_CODECS[encoded["type"]], encoded["rate"])  # type: ignore[arg-type]
        soon = self.server.going_away()
        expires_in = (soon.at_s or 0.0) + (soon.ms or 10_000) / 1000 if soon else self.server.expires_in_s
        self._expires_ms = expires_in * 1000
        self.session = {
            "speech_eagerness": "medium", "input": [], "delegation": {"type": "client"}, "store": False, **asked,
            "id": f"live_fake{len(self.server.calls)}", "status": "active", "expires_at": _clock.wall() + expires_in,
            "audio": {"format": encoded, "output": {"voice": "marin", **(audio.get("output") or {})}}}
        self._state = "active"
        self._started_at = _clock.now()
        self._send("session.started", frame, session=self.session)
        self._react("start", "")
        if len(self.server.calls) > 1 and self.server.hit("speak_before_switch", 0):
            self._say("Are you still there?", 0)

    def _start_problem(self, frame: Mapping[str, Any]) -> tuple[str | None, str, str | None] | None:
        session = frame.get("session")
        if frame.get("type") != "session.start" or not isinstance(session, Mapping):
            return "fake_not_started", "the first message must be session.start", None
        for name in session:
            if name not in _START_FIELDS:
                return "unknown_parameter", f"Unknown parameter: 'session.{name}'.", f"session.{name}"
        if not str(session.get("model", "")).startswith("gpt-live"):
            return "invalid_model", f"The model {session.get('model')!r} does not exist.", "session.model"
        encoded = (session.get("audio") or {}).get("format") or {"type": "audio/pcm", "rate": 24_000}
        if (encoded.get("type"), encoded.get("rate")) not in {("audio/pcm", 24_000), ("audio/pcm", 16_000),
                                                              ("audio/pcmu", 8_000), ("audio/pcma", 8_000)}:
            return "fake_bad_format", f"unsupported audio format {encoded}", "session.audio.format"
        if session.get("speech_eagerness", "medium") not in ("low", "medium", "high"):
            return "fake_bad_value", "speech_eagerness must be low, medium or high", "session.speech_eagerness"
        delay = (session.get("delegation") or {}).get("acknowledgement_delay_ms", 0)
        if not isinstance(delay, int) or not 0 <= delay <= 800:
            return "fake_bad_value", "acknowledgement_delay_ms must be 0 to 800", "session.delegation"
        seed = session.get("input") or []
        if len(seed) > 128:
            return "fake_seed_too_long", "at most 128 input messages", "session.input"
        for message in seed:
            parts = message.get("content") or []
            if len(parts) != 1 or parts[0].get("type") not in _PARTS.get(message.get("role"), ()):
                return "fake_bad_seed", f"a {message.get('role')} message cannot hold {parts}", "session.input"
        if seed and seed[-1]["role"] != "assistant" and SILENT_SEED not in (
                f"{session.get('instructions')} {seed[-1]['content'][0]['text']}".lower()):
            return "fake_speaking_seed", "the seed ends in a message that makes the voice speak", "session.input"
        return None

    def _update(self, frame: Mapping[str, Any]) -> None:
        asked = frame.get("session") or {}
        fixed = [name for name in asked if name not in ("delegation", "triggers")]
        if fixed or (asked.get("delegation") or {}).get("type", "client") != self.session["delegation"]["type"]:
            self._reject(frame, "immutable_field_update", f"cannot change {', '.join(fixed) or 'delegation.type'}")
            return
        self.session["delegation"] |= asked.get("delegation") or {}
        self._send("session.updated", frame, session=self.session)

    async def _finish(self, frame: Mapping[str, Any]) -> None:
        await asyncio.sleep(self.server.drain_s)
        self._closed("close_requested", frame)
        await self._flush()

    def _closed(self, reason: str, frame: Mapping[str, Any] | None = None) -> None:
        self._end_speech(cut=True)
        for event_id in self._pending:
            self._reject({"event_id": event_id}, "fake_session_closed", "the session closed before the append was placed")
        self._send("session.closed", frame, reason=reason, session=self.session, usage={"seconds": self.ms / 1000})
        self._state = "closed"

    # ---- audio in, and the timeline ----
    def _audio(self, frame: Mapping[str, Any]) -> None:
        try:
            pcm = base64.b64decode(frame.get("audio") or "", validate=True)
        except (binascii.Error, ValueError, TypeError):
            self._reject(frame, "fake_bad_audio", "audio is not base64")
            return
        if not pcm or len(pcm) % self.fmt.sample_width:
            self._reject(frame, "fake_bad_audio", "audio is empty or ends inside a sample")
            return
        elapsed_ms = (_clock.now() - self._started_at) * 1000
        length = self.fmt.ms_for(len(pcm))
        if self._received_ms + length - elapsed_ms > MAX_BURST_MS:
            self._reject(frame, "fake_input_burst", "more than 5 s of audio ahead of real time")
            return
        self._received_ms += length
        self._input += pcm
        size = self.fmt.bytes_for(STEP_MS)
        while len(self._input) >= size and self._state == "active":
            step = bytes(self._input[:size])
            del self._input[:size]
            self._step(step)

    def _step(self, heard: bytes) -> None:
        self._listen(heard)
        if self._state == "closed":
            return
        self.ms += STEP_MS
        for item in sorted(self._due, key=lambda item: item[:2]):
            if item[0] <= self.ms:
                self._due.remove(item)
                item[2]()
        self._emit()
        if (rule := self.server.match("at", "", self.ms / 1000, spent=self._quiet_rules)) is not None:
            self._quiet_rules.add(id(rule))
            self._run(rule, "at", "")
        self._watch_silence()
        if self.ms % int(self.server.usage_every_s * 1000) == 0:
            self._usage(0.1)
        if self.server.due("empty_handoff", self.ms):
            self._delegate()
        self._end_by_fault(self.server.due)

    def _watch_silence(self) -> None:
        quiet = (self.ms - max(self._last_voiced, self._last_sound)) / 1000
        if quiet <= STEP_MS / 1000:
            self._quiet_rules = {id(rule) for rule in self.server.rules_of("at")} & self._quiet_rules
        elif (rule := self.server.match("silence", "", quiet, spent=self._quiet_rules)) is not None:
            self._quiet_rules.add(id(rule))
            self._run(rule, "silence", "")

    def _end_by_fault(self, happens: Callable[[str, int], object]) -> None:
        if happens("compact", self.ms):
            self._usage(0.92)
            self._usage(0.1)
        if self.ms >= self._expires_ms or happens("expire", self.ms):
            self._closed("expired")
        elif happens("drop_link", self.ms):
            self._drop()

    def _drop(self) -> None:
        self._end_speech(cut=True)                         # the truth keeps what had been said until the drop
        self._out.clear()
        self._state = "closed"
        self.sock.drop(1006)

    def _usage(self, ratio: float) -> None:
        self._send("session.usage.updated", usage={"seconds": self.ms / 1000}, context_window={"usage_ratio": ratio})

    def _later(self, ms: int, act: Callable[[], None]) -> None:
        self._order += 1
        self._due.append((self.ms + ms, self._order, act))

    def _listen(self, step: bytes) -> None:
        voiced = rms(step, self.fmt) > 0.01
        if voiced:
            if not self._talking:
                self._talking, self._utterance_at, self._words_heard = True, self.ms, 0
                self._utterance.clear()
                self._drops_output = self.server.hit("drop_output_while_caller_speaks", self.ms) is not None
            self._utterance += step
            self._last_voiced = self.ms + STEP_MS
            if (self.ms + STEP_MS - self._utterance_at) % DELTA_MS == 0:
                self._transcribe_caller()
        elif self._talking and self.ms + STEP_MS - self._last_voiced >= TURN_END_MS:
            words = self._transcribe_caller()
            self._talking = False
            if words:
                self._caller_done(" ".join(words))
            elif self.server.hit("empty_handoff", self.ms):     # otherwise a cough is ignored: energy without words
                self._delegate()

    def _transcribe_caller(self) -> list[str]:
        words = vox.decode(bytes(self._utterance), self.fmt).split()
        new = words[self._words_heard:]
        if new:
            if not self._words_heard:
                self._maybe_yield()
            lead = " " if self._said_any["input"] else ""
            self._said_any["input"] = True
            start = self._utterance_at if not self._words_heard else self._last_voiced - DELTA_MS
            self._words_heard = len(words)
            self._send("session.input_transcript.delta", delta=lead + " ".join(new), start_ms=start,
                       end_ms=self._last_voiced)
        return words

    def _maybe_yield(self) -> None:
        """The voice notices words over its own and stops, slowly or at once."""
        def stop() -> None:
            words = " ".join(vox.decode(bytes(self._utterance), self.fmt).split())
            if not is_backchannel(words) and self._speech and self._speech[0].pcm and not self.server.hit(
                    "never_yield", self.ms):
                self._end_speech(cut=True)
        if self._speech and self._speech[0].pcm:
            self._later(1_400 if "yields_slowly" in self.server.quirks else 300, stop)

    def _caller_done(self, text: str) -> None:
        self.caller_said.append(text)
        self._end_by_fault(self.server.hit)
        if self._state == "closed":
            return
        if self.server.hit("no_reply", self.ms) or self._react("caller", text) or is_backchannel(text):
            return
        policy = str(self.session.get("instructions"))
        if "Delegation policy:" in policy and "There is no backend" not in policy:
            self._hand_off("Let me check that.", 400)
        else:
            self._say("Okay.", GENERATION_MS)

    # ---- appends ----
    def _append(self, frame: Mapping[str, Any], channel: str) -> None:
        content, work_id = frame.get("content"), frame.get("delegation_id")
        if "delegation_id" not in frame:
            self._reject(frame, "fake_missing_delegation_id", "delegation_id is required and may be null", "delegation_id")
        elif not isinstance(content, str):
            self._reject(frame, "fake_bad_content", "content must be a string", "content")
        elif estimate_tokens(content) > MAX_TOKENS:
            self._reject(frame, "fake_append_too_long", "an append takes at most 500 tokens", "content")
        elif work_id is not None and work_id not in self.work_ids:
            self._reject(frame, "fake_unknown_delegation", f"no delegation {work_id!r}", "delegation_id")
        elif channel == "commentary" and work_id is not None and self.server.hit("reject_bound_answer", self.ms):
            self._reject(frame, "fake_unknown_delegation", f"no delegation {work_id!r}", "delegation_id")
        elif self.server.hit("reject_op", self.ms):
            self._reject(frame, None, "the append was rejected")
        else:
            self._place(frame, channel, content, work_id)

    def _place(self, frame: Mapping[str, Any], channel: str, content: str, work_id: str | None) -> None:
        kind = _kind(channel, content, work_id)
        if channel != "instructions" and "append_cancels_auto_ack" in self.server.quirks:
            self._speech = [item for item in self._speech if item.pcm or not item.auto_ack]
        if fenced := re.match(r"\[app \S+ note (\S+)\] \(data[^)]*\) \"(.*)\"$", content, re.S):
            self._fenced[fenced[1]] = fenced[2]
        if (task := _RESULT.match(fenced[2] if fenced else content)) and (fenced or kind == "answer"):
            self._answers[task[1]] = fenced[2] if fenced else content      # what a later "if you have not already told" means
        took_at, event_id = self.ms, str(frame.get("event_id"))
        self._pending.append(event_id)
        if channel == "thinking":
            self._notes.append(took_at)
        delay = PLACE_MS

        def ack() -> None:
            if event_id in self._pending:
                self._pending.remove(event_id)
                self._send(f"session.{channel}.appended", frame, start_ms=took_at, end_ms=self.ms)
        if self.server.hit("never_ack", self.ms) is None:
            if (late := self.server.hit("late_ack", self.ms)) is not None:
                delay += late.ms or 3_000
            elif (after := self.server.hit("ack_after_onset", self.ms)) is not None:
                delay += after.ms or 3_000
            self._later(delay, ack)
        self._follow(kind, channel, content, work_id)
        if kind == "answer" and self.server.hit("drop_after_write", self.ms):
            self._drop()

    def _follow(self, kind: str, channel: str, content: str, work_id: str | None) -> None:
        """What the voice does about a text it was given."""
        quirks = self.server.quirks
        busy = bool(self._speech and self._speech[0].pcm)
        if kind == "stop_order":
            if self.server.hit("ignore_stop", self.ms) or self._react(kind, content):
                return
            self._later(PLACE_MS, lambda: self._end_speech(cut=True))
            return
        if channel == "instructions" and "rule_cuts_speech" in quirks:
            self._end_speech(cut=True, all_queued=False)
        if kind == "answer" and self.server.hit("swallow_answer", self.ms):
            return
        if "There is no result yet" in content and self.server.hit("ignore_status", self.ms):
            return
        if channel == "commentary" and work_id is None and "unprompted_commentary_is_silent" in quirks:
            return
        if kind == "answer" and self._talking and "answer_while_caller_talks_is_lost" in quirks:
            return
        if self._react(kind, content):
            return
        if kind in ("tell", "answer"):
            self._say(self._words_of(content), GENERATION_MS)
        elif kind == "note" and "quiet_line_note_is_spoken" in quirks and not (busy or self._talking or self.work_ids):
            self._say(self._words_of(content), GENERATION_MS)

    def _words_of(self, content: str) -> str:
        """What the text asks the voice to say, without our wrappers. Nothing, where it points at a text it never got."""
        text = _TAG.sub("", content)
        if exact := re.search(r"<say>(.*)</say>", text, re.S):
            return exact[1]
        if pointed := re.search(r"what note (\S+) says", text):
            return self._words_of(self._fenced.get(pointed[1], ""))
        if again := re.match(r"If you have not already told the caller the result of task (\S+?), tell them now", text):
            return self._words_of(self._answers.get(again[1], ""))
        if asked := _ASKED.search(text):
            return asked[1]
        if text.startswith("The caller asked to stop"):
            return "I am stopping that now."
        if text.startswith("The caller is waiting for your reply"):
            return "Sorry to keep you waiting."
        lines = [line for line in text.split("\n") if line and not line.startswith(
            ("Result for the caller", "This is the whole result", "Next: ", "Still needed: "))]
        text = _OUR_WORDS.sub("", " ".join(lines))
        return re.sub(r"\s*There is no result yet\..*$", "", text, flags=re.S)

    # ---- rules ----
    def _react(self, kind: str, text: str) -> bool:
        rule = self.server.match(kind, text)
        if rule is not None:
            self._run(rule, kind, text)
        return rule is not None

    def _run(self, rule: Rule, kind: str, text: str) -> None:
        for reaction in rule.reactions:
            self._do(reaction, kind, text)

    def _do(self, reaction: Reaction, kind: str, text: str) -> None:
        if reaction.kind in ("say", "promise", "claim"):
            after = reaction.ms if reaction.kind == "say" else GENERATION_MS
            self._say(reaction.text, after, transcript=bool(reaction.args.get("transcript", True)))
        elif reaction.kind == "hand_off":
            self._hand_off(reaction.text, reaction.ms)
        elif reaction.kind == "obey" and kind == "stop_order":
            self._later(max(PLACE_MS, reaction.ms), lambda: self._end_speech(cut=True))
        elif reaction.kind == "obey":
            self._say(self._words_of(text), reaction.ms)
        elif reaction.kind == "read_aloud":
            self._say(self._words_of(text), GENERATION_MS)
        elif reaction.kind == "keep_talking":
            pause = int(reaction.args.get("pause_ms", 0))
            if self._speech and self._speech[0].pcm:
                self._end_speech(cut=True)
            first = (reaction.ms - pause) // 2 if pause else reaction.ms
            self._say("and so on " * (first // 900 + 1), 0, stop_after=first)
            if pause:
                self._say("as I said " * (first // 900 + 1), first + pause, stop_after=first)

    def _hand_off(self, ack: str, after_ms: int) -> None:
        late = self.server.hit("late_handoff", self.ms)
        after_ms += (late.ms or 3_000) if late else 0
        asked_at = self.ms - TURN_END_MS

        def go() -> None:
            noted = any(asked_at <= took <= self.ms for took in self._notes)
            if self.server.hit("skip_handoff", self.ms) or (
                    noted and "note_at_turn_end_suppresses_handoff" in self.server.quirks):
                self._speak_ack(ack, 0)
                return
            self._delegate()
            if self.server.hit("duplicate_work", self.ms):
                self._delegate(again=True)
            if (second := self.server.hit("second_handoff_same_words", self.ms)) is not None:
                self._later(second.ms or 1_500, self._delegate)
            self._speak_ack(ack, int(self.session["delegation"].get("acknowledgement_delay_ms", 0)))
        self._later(after_ms, go)

    def _speak_ack(self, text: str, delay_ms: int) -> None:
        if text:
            self._say(text, ACK_SPEECH_MS + delay_ms, auto_ack=True)

    def _delegate(self, *, again: bool = False) -> None:
        if not again:
            self.work_ids.append(self.server.new_work_id())
        self._send("session.delegation.created", offset_ms=self.ms,
                   delegation={"id": self.work_ids[-1], "type": "delegation", "target": "client"})

    # ---- speech out ----
    def _say(self, text: str, after_ms: int, *, transcript: bool = True, auto_ack: bool = False,
             stop_after: int | None = None) -> None:
        if text.split():
            at = self.ms + after_ms
            self._speech.append(_Speech(text, at, transcript, auto_ack, stop_ms=None if stop_after is None else at + stop_after,
                                        lag_ms=self.server.transcript_lag_ms))
            self._speech.sort(key=lambda item: (not item.pcm, item.at_ms))

    def _emit(self) -> None:
        """One step of output audio: speech, or zeros."""
        now = self.ms - STEP_MS
        if self._speech and self._speech[0].at_ms <= now:
            speech = self._speech[0]
            if not speech.pcm:
                self._begin(speech, now)
            size = self.fmt.bytes_for(STEP_MS)
            pcm = speech.pcm[speech.pos:speech.pos + size]
            speech.pos += size
            self._last_sound = now + STEP_MS
            if (now + STEP_MS - speech.start_ms) % DELTA_MS == 0:
                self._transcribe_voice(speech, partial=False)
            if speech.pos >= len(speech.pcm):
                self._end_speech(cut=False)
            elif speech.stop_ms is not None and now + STEP_MS >= speech.stop_ms:
                self._end_speech(cut=True, all_queued=False)
        else:
            pcm = silence(self.fmt, STEP_MS)
        if not (self._talking and self._drops_output):
            self._out.append({"type": "session.output_audio.delta", "delta": base64.b64encode(pcm).decode()})

    def _begin(self, speech: _Speech, now: int) -> None:
        speech.pcm, speech.start_ms = vox.encode(speech.text, self.fmt), now
        if self.server.hit("garble", now):                 # loud audio that carries no words
            speech.pcm = _noise(self.fmt, len(speech.pcm))
        speech.transcript = speech.transcript and self.server.hit("mute_transcript", now) is None
        if (late := self.server.hit("late_transcript", now)) is not None:
            speech.lag_ms += late.ms or 4_000

    def _end_speech(self, *, cut: bool, all_queued: bool = True) -> None:
        if self._speech and self._speech[0].pcm:
            speech = self._speech.pop(0)
            self._transcribe_voice(speech, partial=True)
            words = speech.text.split()[:speech.words_sent]
            self.truth.append(Spoken(" ".join(words), speech.start_ms, self._last_sound, cut))
        if cut and all_queued:
            self._speech.clear()

    def _transcribe_voice(self, speech: _Speech, *, partial: bool) -> None:
        """The words spoken in full since the last delta; `partial`: also the one that was cut."""
        words = speech.text.split()
        spoken_ms = self.fmt.ms_for(min(speech.pos, len(speech.pcm)))
        done = min(len(words), -(-spoken_ms // 300) if partial else spoken_ms // 300)
        first, speech.words_sent = speech.words_sent, max(speech.words_sent, done)
        if done <= first or not speech.transcript:
            return
        lead = " " if self._said_any["output"] else ""
        self._said_any["output"] = True
        fields: dict[str, Any] = {"delta": lead + " ".join(words[first:done]), "start_ms": speech.start_ms + first * 300,
                  "end_ms": speech.start_ms + min(done * 300, spoken_ms)}
        if speech.lag_ms:
            self._later(speech.lag_ms, lambda: self._send("session.output_transcript.delta", **fields))
        else:
            self._send("session.output_transcript.delta", **fields)


def _kind(channel: str, content: str, work_id: str | None) -> str:
    """Which trigger of a Rule a text belongs to."""
    text = _TAG.sub("", content)
    if channel == "instructions":
        if text.startswith("Stop speaking immediately"):
            return "stop_order"
        return "tell" if _ASKS_TO_SPEAK.match(text) else "guide"
    if channel == "thinking":
        return "guide" if text.startswith("From now on:") else "note"
    return "answer" if work_id is not None and not _NOT_AN_ANSWER.search(text) else "tell"


def _noise(fmt: AudioFormat, size: int) -> bytes:
    """Loud samples in no pattern that vox reads: the sign changes every sample."""
    pair = {"pcm16": b"\x00\x20\x00\xe0", "mulaw": b"\xa0\x20", "alaw": b"\x8a\x0a"}[fmt.encoding]
    return (pair * (size // len(pair) + 1))[:size]


class Line:
    """The session's side of a link: sends 20 ms of audio every 20 ms, silence included, and records what is reported."""
    def __init__(self, link: ModelLink, fmt: AudioFormat = AudioFormat()) -> None:
        self.link = link
        self.fmt = fmt
        self.events: list[ModelEvent] = []
        self.times: list[float] = []                       # when each event came
        self.microphone: deque[bytes] = deque()
        self._news = asyncio.Event()
        self._tasks = (asyncio.create_task(self._read()), asyncio.create_task(self._feed()))

    def says(self, text: str) -> None:
        self.hears(vox.encode(text, self.fmt))

    def coughs(self, ms: int = 400) -> None:
        self.hears(_noise(self.fmt, self.fmt.bytes_for(ms)))

    def hears(self, pcm: bytes) -> None:
        size = self.fmt.bytes_for(STEP_MS)
        self.microphone.extend(pcm[at:at + size] for at in range(0, len(pcm), size))

    def of(self, kind: type[_E]) -> list[_E]:
        return [event for event in self.events if isinstance(event, kind)]

    def text(self, who: str = "assistant") -> str:
        return "".join(event.text for event in self.of(Transcript) if event.who == who)

    async def until(self, ready: Callable[[], object], *, timeout_s: float = 60.0) -> None:
        async with asyncio.timeout(timeout_s):
            while not ready():
                self._news.clear()
                await self._news.wait()

    async def next(self, kind: type[_E], *, timeout_s: float = 60.0) -> _E:
        """The first event of this kind, which may have come already."""
        await self.until(lambda: self.of(kind), timeout_s=timeout_s)
        return self.of(kind)[0]

    async def aclose(self) -> None:
        if not self.of(Disconnected):
            await self.link.close()
        for task in self._tasks:
            task.cancel()
        done = await asyncio.gather(*self._tasks, return_exceptions=True)
        for failure in done:
            if isinstance(failure, Exception):
                raise failure

    async def _read(self) -> None:
        async for event in self.link.events():
            self.events.append(event)
            self.times.append(_clock.now())
            self._news.set()

    async def _feed(self) -> None:
        zeros = silence(self.fmt, STEP_MS)
        while True:
            self.link.push_audio(self.microphone.popleft() if self.microphone else zeros)
            await asyncio.sleep(STEP_MS / 1000)
