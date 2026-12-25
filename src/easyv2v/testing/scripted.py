"""`ScriptedVoiceModel`: a voice model for tests."""

from __future__ import annotations

import asyncio
import heapq
import random
import re
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

from easyv2v._clock import now as loop_now
from easyv2v.audio.pcm import rms, silence
from easyv2v.errors import error
from easyv2v.models import protocol as p
from easyv2v.models.capabilities import NO, Channel, OutputTiming
from easyv2v.models.table import model_row, resolve_model
from easyv2v.testing import vox
from easyv2v.testing.script import LASTING, SPONTANEOUS, Fault, FaultName, Heard, Quirk, Reaction, Rule, understand
from easyv2v.text import estimate_tokens, farewell, has_content_word, is_backchannel, normalise, status_question
from easyv2v.types import Strength, Turn

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.models.capabilities import Capabilities, ModelRow
    from easyv2v.models.protocol import ModelLink, ModelOp, SessionSetup, WireTap

_STEP_MS = 20                                    # the grain of the session timeline
_WORD_MS = 300                                   # the voice says one word in this time
_TEXT_STEP_MS = 200                              # transcript deltas leave on this grid ...
_TEXT_LAG_MS = 200                               # ... this long after the word was said
_ACK_MS = 300                                    # an append lands, and is acked, this long after it was written
_TURN_END_MS = 240                               # silence that ends a caller turn, where the setup names none
_REPLY_MS = 800                                  # promises() and claims(): from the end of the caller's words
_HANDOFF_MS = 400                                # the same for a hand-off and for calls()
_OWN_ACK_MS = 1300                               # a delegating voice says "let me check" this long after its hand-off
_YIELD_MS = 200                                  # a voice that is not slow to yield
_TURN_EDGE_MS = 300                              # a note this near to the end of a caller turn is "at turn end"
_QUIET_MS = 500                                  # the line is quiet after this long without a sound
_USAGE_MS = 15_000
_GAP_S = 5.0                                     # the longest pause in the input audio that `strict` accepts
_LANE_MS = 200                                   # caller audio that waits for the loop; the oldest is dropped
_START_TIMEOUT_S = 12.0
_ERROR = "fake_"                                 # no provider documents these codes, so no test may depend on one
_PREFIX = "thinker:"

_ACK_WORDS = "Let me check that."
_CLAIM = "I've updated that for you."
_WAITING = "Still working on that one."
_SMALL_TALK = "Hello, how can I help?"
_GOODBYE = "Goodbye, and thanks for calling."
_NO_AGENT = "Okay, please tell me more."
_FILLER = ("and", "so", "on")
_REPORTED: Mapping[str, tuple[Quirk, ...]] = {   # by Capabilities.prompt_family
    "openai-live": cast("tuple[Quirk, ...]", get_args(Quirk)[:7]), "gemini-bidi": ("prefixed_tool_names",),
    "gemini-duplex": ("claims_without_calling",)}
_ANSWERS = Channel(Strength.NATIVE)              # a function result: no ack
_ACTS = ("unprompted_via", "untrusted_unprompted_via", "correction_via", "greeting_via", "stage_via", "rule_cuts_speech")


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _frame(item: p.ModelOp | p.ModelEvent) -> dict[str, Any]:
    """An op or an event as the wire frame of this model: {"type": "append_fact", "op_id": ..., "text": ...}."""
    parts = {part.name: getattr(item, part.name) for part in fields(item)}
    if "context" in parts:                                   # in the order in which they are read: the notes first
        parts = {"op_id": parts.pop("op_id"), "context": parts.pop("context"), **parts}
    return {"type": _snake(type(item).__name__), **parts}


class ScriptedVoiceModel:
    """Implements VoiceModel. A small reactive server on a virtual timeline, not a playlist.

    `strict`: an illegal act of the session raises where it happens, and again in assert_done(). An op that the row does
    not support raises E402, as on every model."""
    def __init__(self, rules: Sequence[Rule] = (), *, like: str = "openai/gpt-live-1.2",
                 acts: Mapping[str, Any] | None = None,
                 quirks: Sequence[Quirk] | Literal["reported", "none"] = "reported",
                 obedience: float = 1.0, yield_ms: int = 1400, generation_ms: int = 800,
                 burst_x: float | None = None, ahead_ms: int | None = None,
                 faults: Sequence[Fault] = (), seed: int = 0, strict: bool = True) -> None:
        # generation_ms: delay from a request to speak to the first audio. burst_x: delivery speed of BURST rows
        # (None: the row's usual, about 5x). ahead_ms: how far ahead AHEAD rows deliver (None: about 2,500)
        # yield_ms counts while the quirk "yields_slowly" is on; without it the voice yields in at most 200 ms
        self._provider, self._model = resolve_model(like)
        believed = self.row()
        self._acts = dict(acts or {})
        believed.behaviour.with_(**self._acts)                                    # E107 for a key that does not exist
        idle = [key for key in self._acts if key not in _ACTS]
        if idle:
            raise error("E107", message=f"acts= names {', '.join(idle)}, which a scripted voice does not act on",
                        fix=f"use one of: {', '.join(_ACTS)}")
        self._quirks = self._resolve_quirks(quirks, believed)
        if not 0.0 <= obedience <= 1.0:
            raise ValueError(f"obedience={obedience} is not a share between 0.0 and 1.0")
        self._obedience, self._generation_ms = obedience, generation_ms
        self._yield_ms = yield_ms if "yields_slowly" in self._quirks else min(yield_ms, _YIELD_MS)
        self._burst_x = 5.0 if burst_x is None else burst_x
        self._ahead_ms = 2_500 if ahead_ms is None else ahead_ms
        self._strict, self._rng = strict, random.Random(seed)
        self._rules: list[Rule] = []
        self._add_rules(rules)
        self._fired: dict[int, int] = {}                     # by position in _rules
        self._faults: list[tuple[Fault, int]] = []           # with the number of occurrences before it was injected
        self._spent: set[int] = set()
        self._seen: dict[str, int] = {}
        self._ids: dict[str, int] = {}
        self._links: list[_Link] = []
        self._ops: list[p.ModelOp] = []
        self._received: list[Mapping[str, Any]] = []         # the same, as frames
        self._said: list[_Speech] = []
        self._tokens: dict[str, _Memory] = {}
        self._problems: list[str] = []
        for fault in faults:
            self._inject(fault)

    def _resolve_quirks(self, quirks: Sequence[Quirk] | Literal["reported", "none"], row: ModelRow) -> set[str]:
        if quirks == "reported":
            found: set[str] = set(_REPORTED.get(row.capabilities.prompt_family, ()))
            if row.behaviour.unprompted_via.value == "speech":                    # gpt-live-1.1 was heard to say them
                found.discard("unprompted_commentary_is_silent")
        else:
            found = set() if quirks == "none" else set(quirks)
        unknown = found - set(get_args(Quirk))
        if unknown:
            raise error("E107", message=f"unknown quirk {', '.join(map(repr, sorted(unknown)))}",
                        fix=f"use some of: {', '.join(get_args(Quirk))}")
        for key, quirk, on in (("rule_cuts_speech", "rule_cuts_speech", self._acts.get("rule_cuts_speech")),
                               ("stage_via", "context_update_ignored", self._acts.get("stage_via") != "replace")):
            if key in self._acts:
                found.add(quirk) if on else found.discard(quirk)
        return found

    @property
    def name(self) -> str:
        return f"{self._provider}/{self._model}"

    def row(self, *, thinking_level: str | None = None) -> ModelRow:
        return model_row(self._provider, self._model, thinking_level=thinking_level)

    def check(self, setup: SessionSetup) -> None:
        caps = self.row(thinking_level=setup.thinking_level).capabilities
        for fmt, known in ((setup.input_format, caps.input_formats), (setup.output_format, caps.output_formats)):
            if fmt not in known:
                raise error("E103", message=f"{self.name} does not take {fmt.encoding} at {fmt.rate} Hz")
        if caps.one_format and setup.input_format != setup.output_format:
            raise error("E103", message=f"{self.name} uses one audio format in both directions")
        delay, limits = setup.ack_delay_ms, caps.ack_delay_range_ms
        if delay is not None and (limits is None or not limits[0] <= delay <= limits[1]):
            raise error("E103", message=f"{self.name} does not take ack_delay_ms={delay}")
        if any(turn.role not in caps.seed_roles for turn in setup.seed) or (
                caps.seed_max_messages is not None and len(setup.seed) > caps.seed_max_messages):
            raise error("E103", message=f"{self.name} does not take this seed: roles {sorted(caps.seed_roles)}, "
                                        f"at most {caps.seed_max_messages} messages")

    async def connect(self, setup: SessionSetup, *, tap: WireTap, conn: int) -> ModelLink:
        self.check(setup)
        slow = self._hit("slow_start", 0)
        if slow is not None:
            delay = (slow.ms or 5_000) / 1000
            await asyncio.sleep(min(delay, _START_TIMEOUT_S))
            if delay >= _START_TIMEOUT_S:
                raise error("E301", message="the scripted voice did not confirm the session in time")
        if self._hit("start_error", 0) is not None:
            raise error("E302", message="the scripted voice refused the session")
        if _would_speak(setup, self.row().capabilities):
            self._violated("the seed ends in a prompt to speak", raises=False)
            raise error("E302", message="the seed ends in a prompt to speak")
        if setup.resume_token is not None and setup.resume_token not in self._tokens:
            raise error("E302", message=f"unknown resume token {setup.resume_token!r}")
        link = _Link(self, setup, tap, conn)
        self._links.append(link)
        return link

    @property
    def ops(self) -> tuple[ModelOp, ...]:
        # everything the session asked of it, in order
        return tuple(self._ops)

    @property
    def truth(self) -> tuple[Turn, ...]:
        # ground truth: what it really generated
        return tuple(speech.turn() for speech in self._said if speech.sent)

    def assert_done(self) -> None:
        # unused rules, unanswered hand-offs
        for link in self._links:
            link.check_input()
        wrong = list(self._problems)
        wrong += [f"never used: {rule!r}" for index, rule in enumerate(self._rules) if not self._fired.get(index)]
        wrong += [f"hand-off {work_id} was never answered" for link in self._links if not link.lost
                  for work_id, state in link.work.items() if state == "open"]
        if wrong:
            raise AssertionError("the scripted voice is not done:\n  " + "\n  ".join(wrong))

    def _quiet(self) -> bool:
        """Nobody talks on any live link, and no hand-off is open."""
        return all(link._ended or link._is_quiet() for link in self._links)

    # ---- shared by its links ----
    def _add_rules(self, rules: Sequence[Rule]) -> None:
        if not self.row().capabilities.voice_tools:
            for rule in rules:
                if any(item.kind == "call" for item in rule.reactions):
                    raise ValueError(f"{rule!r}: the voice of {self.name} calls no tools; use hands_off()")
        self._rules.extend(rules)

    def _inject(self, fault: Fault) -> None:
        if fault.name not in get_args(FaultName):
            raise ValueError(f"unknown fault {fault.name!r}")
        caps = self.row().capabilities
        possible = {"never_ack": caps.append_fact.acked, "late_ack": caps.append_fact.acked,
                    "ack_after_onset": caps.append_fact.acked, "withdraw_work": caps.tool_withdrawal,
                    "late_interrupted": caps.reports_interruption, "reorder_text": caps.text_order == "unordered"}
        if not possible.get(fault.name, True):
            raise ValueError(f"{fault.name} cannot happen on {self.name}: its wire has nothing of the kind")
        self._faults.append((fault, self._seen.get(fault.name, 0)))

    def _hit(self, name: FaultName, ms: float) -> Fault | None:
        """One more occurrence of what `name` can spoil. Returns the fault if it is this one's turn."""
        self._seen[name] = seen = self._seen.get(name, 0) + 1
        for index, (fault, before) in enumerate(self._faults):
            if fault.name != name or index in self._spent:
                continue
            if fault.at_s is None and seen != before + fault.nth or fault.at_s is not None and ms < fault.at_s * 1000:
                continue
            if fault.at_s is None or name not in LASTING:
                self._spent.add(index)
            return fault
        return None

    def _due(self, ms: float) -> list[Fault]:
        """The spontaneous faults whose moment has come."""
        due = [index for index, (fault, _) in enumerate(self._faults) if index not in self._spent
               and fault.name in SPONTANEOUS and fault.at_s is not None and ms >= fault.at_s * 1000]
        self._spent.update(due)
        return [self._faults[index][0] for index in due]

    def _match(self, kind: str, text: str = "", *, only: str = "") -> Rule | None:
        """The first rule for this trigger that may still fire. `only`: it must hold a reaction of this kind."""
        said = f" {normalise(text)} "
        for index, rule in enumerate(self._rules):
            if rule.trigger.kind == kind and (rule.repeat or not self._fired.get(index)) and (
                    normalise(rule.trigger.contains) in said) and (
                    not only or any(item.kind == only for item in rule.reactions)):
                self._fired[index] = self._fired.get(index, 0) + 1
                return rule
        return None

    def _next(self, prefix: str) -> str:
        self._ids[prefix] = self._ids.get(prefix, 0) + 1
        return f"{prefix}{self._ids[prefix]}"

    def _obeys(self) -> bool:
        return self._rng.random() < self._obedience

    def _violated(self, what: str, *, raises: bool = True) -> None:
        if self._strict:
            self._problems.append(what)
            if raises:
                raise AssertionError(f"scripted voice: {what}")


def _would_speak(setup: p.SessionSetup, caps: Capabilities) -> bool:
    """Would the last message of the seed make the model speak? The duplex seed and the seed note are silent by form."""
    if not setup.seed or caps.seed_form == "note" or "app" not in caps.seed_roles or setup.seed[-1].role == "assistant":
        return False
    return "say nothing until" not in f"{setup.instructions} {setup.seed[-1].text}".lower()


@dataclass(slots=True, eq=False)
class _Speech:
    """One utterance of the voice. `script` holds the word index of every 20 ms frame, -1 for a pause."""
    words: list[str]
    ready_ms: float
    kind: Literal["reply", "ack", "asked", "read"]     # reply, ack: dropped when the caller goes on. read: when anything else is said
    transcript: bool = True
    over: bool = False                                 # may begin while the caller talks
    told: str = ""                                     # what the voice believes it has told, once this is complete
    then: Callable[[], None] | None = None             # runs when its last frame has left
    script: list[int] = field(default_factory=list)
    stubborn_ms: int = 0                               # cannot be stopped before it has lasted this long
    sent: int = 0
    start_ms: float = 0.0                              # when it is heard, if it is played as it should be
    origin: float = 0.0                                # loop time of session time 0
    generation: str | None = None
    lag_ms: int = 0
    noise: bytes = b""
    interrupted: bool = False

    def __post_init__(self) -> None:
        self.script = [index for index in range(len(self.words)) for _ in range(_WORD_MS // _STEP_MS)]

    @property
    def end_ms(self) -> float:
        return self.start_ms + self.sent * _STEP_MS

    def stretch(self, ms: int, pause_ms: int) -> None:
        """Go on for at least `ms` from the next frame, with a breath in the middle."""
        while (len(self.script) - self.sent) * _STEP_MS < ms:
            self.script += [len(self.words)] * (_WORD_MS // _STEP_MS)
            self.words.append(_FILLER[len(self.words) % len(_FILLER)])
        if pause_ms:
            middle = self.sent + (len(self.script) - self.sent) // 2
            while middle < len(self.script) and self.script[middle] == self.script[middle - 1]:
                middle += 1
            self.script[middle:middle] = [-1] * (pause_ms // _STEP_MS)
        self.stubborn_ms = self.sent * _STEP_MS + ms

    def turn(self) -> Turn:
        spoken = {index for index in self.script[:self.sent] if index >= 0}
        text = "" if self.noise else " ".join(word for index, word in enumerate(self.words) if index in spoken)
        return Turn("assistant", text, self.origin + self.start_ms / 1000, self.origin + self.end_ms / 1000,
                    interrupted=self.interrupted)


@dataclass(slots=True)
class _Utterance:
    """What the caller is saying."""
    start_ms: float
    over_voice: bool
    drops_output: bool
    words: list[str] = field(default_factory=list)
    yielding: bool = False


@dataclass(slots=True)
class _Memory:
    """What the voice knows. A resumed session gets it back."""
    notes: dict[str, Heard] = field(default_factory=dict)    # fenced notes by id
    answers: dict[str, str] = field(default_factory=dict)    # by task id
    told: set[str] = field(default_factory=set)              # normalised texts it has said to their end
    removed: set[str] = field(default_factory=set)           # tools that an update took away
    tools: set[str] = field(default_factory=set)
    begun: bool = False                                      # somebody has said something


class _Link:
    """One session. Implements ModelLink. Everything happens on the session's own clock, which input audio moves."""
    def __init__(self, model: ScriptedVoiceModel, setup: p.SessionSetup, tap: p.WireTap, conn: int) -> None:
        self._model, self._setup, self._tap = model, setup, tap
        self._row = model.row(thinking_level=setup.thinking_level)
        self._caps, self._quirks = self._row.capabilities, model._quirks
        self._events: asyncio.Queue[p.ModelEvent] = asyncio.Queue()
        self._ended = self.lost = False
        self.work: dict[str, Literal["open", "receipt", "answered", "withdrawn"]] = {}
        self._status_asks: set[str] = set()                  # hand-offs whose words only ask how it is going (6.6 step 4)
        self._memory = model._tokens.get(setup.resume_token or "") or _Memory(tools={tool.name for tool in setup.tools})
        # the clock
        self.ms = 0.0
        self._origin = self._last_input = loop_now()
        self._lane: deque[bytes] = deque()
        self._draining = False
        self._input = b""
        self._later: list[tuple[float, int, Callable[[], None]]] = []
        self._count = 0
        self._unacked: dict[str, None] = {}
        # the caller
        self._caller: _Utterance | None = None
        self._rest: list[int] = []                           # samples of the caller that hold no whole coded frame yet
        self._skip, self._code = 0, -1                       # samples still to come of a decoded frame; the last word's code
        self._voiced_ms = float("-inf")
        self._turn_ms = float("-inf")                        # when the last caller turn ended
        self._note_ms: list[float] = []
        self._asked = self._stopped = False                  # a question is open; nothing was said since a stop order
        self._end_ms = setup.end_silence_ms or _TURN_END_MS
        # the voice
        self._queue: list[_Speech] = []
        self._now: _Speech | None = None                     # leaving now
        self._aloud: list[_Speech] = []                      # left, and as far as the server knows still playing
        self._out_ms = 0.0                                   # output produced so far, on continuous rows
        self._credit = 0.0
        self._cues: list[tuple[float, float, str, str, _Speech | None]] = []      # due, said at, who, word, speech
        self._word_count = 0                                 # words begun on this link: each is coded unlike the one before
        self._heard_any: set[str] = set()                    # who has a transcript already: later deltas begin with a space
        self._busy = False
        self._quiet_rules: set[int] = set()
        self._held_note: p.AppendFact | None = None
        self._zeros = silence(setup.output_format, _STEP_MS)
        self._begin(conn)

    # ---- ModelLink ----
    @property
    def capabilities(self) -> Capabilities:
        return self._caps

    async def events(self) -> AsyncIterator[p.ModelEvent]:
        while True:
            event = await self._events.get()
            yield event
            if isinstance(event, p.Disconnected):
                return

    def push_audio(self, frame: bytes) -> None:
        if self._ended:                                      # nobody listens any more
            return
        self.check_input()
        self._last_input = loop_now()
        self._lane.append(frame)
        while len(self._lane) > 1 and self._fmt.ms_for(sum(map(len, self._lane))) > _LANE_MS:
            self._lane.popleft()
        if not self._draining:                               # control goes first: audio waits for the end of this step
            self._draining = True
            asyncio.get_running_loop().call_soon(self._drain)

    def submit(self, op: p.ModelOp) -> None:
        if self._ended:
            return
        channel = self._channel(op)
        if channel is None:
            self._model._violated(f"{type(op).__name__} is illegal on {self._model.name}", raises=False)
            raise error("E402", message=f"{type(op).__name__} is not supported by {self._model.name}")
        self._model._ops.append(op)
        frame = _frame(op)
        self._model._received.append(frame)
        self._tap("out", frame)
        self._receive(op, channel)

    async def close(self, *, timeout_s: float = 15.0) -> None:
        if self._ended:
            return
        self.check_input()
        for op_id in list(self._unacked):
            self._emit(p.OpRejected(op_id, f"{_ERROR}closed", "the session closed first"))
        self._usage()
        self._disconnect(p.Disconnected("closed", "close_requested", "never", usage_confirmed=True))

    # ---- the clock ----
    @property
    def _fmt(self) -> AudioFormat:
        return self._setup.input_format

    def check_input(self) -> None:
        """`strict`: the input audio must not pause. Without a running loop only what was found before counts."""
        try:
            gap = loop_now() - self._last_input
        except RuntimeError:
            return
        if gap > _GAP_S and not self._ended:
            self._last_input = loop_now()
            self._model._violated(f"no input audio for {gap:.1f} s: the session clock stood still at {self.ms / 1000:.1f} s",
                                  raises=False)

    def _drain(self) -> None:
        self._draining = False
        self._input += b"".join(self._lane)
        self._lane.clear()
        size = self._fmt.bytes_for(_STEP_MS)
        while len(self._input) >= size and not self._ended:
            frame, self._input = self._input[:size], self._input[size:]
            try:
                self._step(frame)
            except Exception as failed:                      # in a loop callback it would only be logged: assert_done() tells
                self._model._problems.append(f"the scripted voice broke at {self.ms / 1000:.2f} s: {failed!r}")
                raise

    def _step(self, frame: bytes) -> None:
        self.ms += _STEP_MS
        self._listen(frame)
        while self._later and self._later[0][0] <= self.ms and not self._ended:
            heapq.heappop(self._later)[2]()
        self._watch()
        if not self._ended:
            self._speak()
            self._report()

    def _at(self, due_ms: float, act: Callable[[], None]) -> None:
        self._count += 1
        heapq.heappush(self._later, (due_ms, self._count, act))

    def _hit(self, name: FaultName) -> Fault | None:
        return self._model._hit(name, self.ms)

    def _emit(self, event: p.ModelEvent) -> None:
        if self._ended:
            return
        if isinstance(event, p.OpAcked | p.OpRejected) and event.op_id is not None:
            self._unacked.pop(event.op_id, None)
        if not isinstance(event, p.AudioOut):
            self._tap("in", _frame(event))
        self._events.put_nowait(event)

    def _disconnect(self, event: p.Disconnected) -> None:
        self._emit(event)
        self._ended = True
        self.lost = event.kind != "closed"

    def _usage(self) -> None:
        self._emit(p.Usage({"seconds": self.ms / 1000}))

    def _begin(self, conn: int) -> None:
        if self._caps.resume == "same_id" and self._setup.resume_token is None:
            self._new_token()
        self._at(_USAGE_MS, self._report_usage)
        rule = self._model._match("start")
        greeting = re.search(r"^Begin by greeting the caller: (.+)$", self._setup.instructions, re.M)
        if conn > 1 and self._hit("speak_before_switch") is not None:
            self._say("Hello again.", 0, "reply")
            self._at(0, lambda: self._issue([(self._agent_tool, {})], ""))
        if rule is not None:
            self._perform(rule, 0.0, "")
        elif greeting and not self._setup.seed and self._setup.resume_token is None and self._model._obeys():
            self._say(greeting[1], self._model._generation_ms, "asked")

    def _report_usage(self) -> None:
        self._usage()
        self._emit(p.ContextUsage(min(0.8, self.ms / 1_800_000)))
        self._at(self.ms + _USAGE_MS, self._report_usage)

    def _new_token(self) -> None:
        token = self._model._next("scripted-token-")
        self._model._tokens[token] = self._memory
        self._emit(p.ResumeToken(token))

    def _watch(self) -> None:
        """What happens by itself: `at` and `on_silence` rules, and faults with a time."""
        quiet_since = max(self._voiced_ms, self._out_until, 0.0)
        if self._speaking or self._caller or self.ms - quiet_since < _STEP_MS:
            self._quiet_rules.clear()
        for index, rule in enumerate(self._model._rules):
            kind, fired, wait = rule.trigger.kind, self._model._fired.get(index, 0), rule.trigger.seconds * 1000
            if kind == "at" and self.ms >= wait * (fired + 1) and (rule.repeat and wait or not fired):
                self._model._fired[index] = fired + 1
                self._perform(rule, self.ms, "", over=True)
            elif kind == "silence" and self.ms - quiet_since >= wait and index not in self._quiet_rules and (
                    rule.repeat or not fired) and not self._queue:
                self._quiet_rules.add(index)
                self._model._fired[index] = fired + 1
                self._perform(rule, self.ms, "")
        for fault in self._model._due(self.ms):
            self._fail(fault)

    def _fail(self, fault: Fault) -> None:
        if fault.name == "empty_handoff":
            self._issue([(self._agent_tool, {})], "")
        elif fault.name == "compact":
            self._memory.notes.clear()
            self._emit(p.ContextUsage(0.9))
            self._emit(p.ContextUsage(0.3))
        elif fault.name == "go_away":
            notice = fault.ms or 10_000
            self._emit(p.GoingAway(notice / 1000, "scripted"))
            self._at(self.ms + notice, self._expire)
        elif fault.name == "expire":
            self._expire()
        else:
            self._disconnect(p.Disconnected("transient", "connection_lost", "now"))

    def _expire(self) -> None:
        self._usage()
        self._disconnect(p.Disconnected("expired", "expired", "now", usage_confirmed=True))

    # ---- the caller ----
    def _listen(self, frame: bytes) -> None:
        if rms(frame, self._fmt) > max(self._caps.silence_floor, 0.001):
            if self._caller is None:
                self._caller = _Utterance(self.ms - _STEP_MS, self._speaking,
                                          self._hit("drop_output_while_caller_speaks") is not None)
                self._queue = [speech for speech in self._queue if speech.kind != "read"]
            self._voiced_ms = self.ms
            words = self._decode(frame)
            for word in words:
                self._caller.words.append(word)
                self._cues.append((self.ms + _WORD_MS + _TEXT_LAG_MS, self.ms, "caller", word, None))
            self._memory.begun |= bool(words)
            self._consider_yielding(self._caller)
            return
        self._rest, self._skip, self._code = [], 0, -1
        if self._caller is not None and not self._setup.manual_turns and self.ms - self._voiced_ms >= self._end_ms:
            self._end_turn()

    def _decode(self, frame: bytes) -> list[str]:
        """What vox.decode() does, in steps: the words that begin in this frame, wherever the speech's own frames lie."""
        samples = [*self._rest, *vox._samples(frame, self._fmt)]
        step, at, found = self._fmt.rate * _STEP_MS // 1000, self._skip, list[str]()
        while at + vox._CODED <= len(samples):
            code = vox._read(samples, at)
            word = None if code is None else vox.VOCABULARY.word_of(code & ~vox._TOGGLE)
            if code is None or word is None:
                at += 1
                continue
            if code != self._code:
                found.append(word)
            self._code = code
            at += step
        self._rest, self._skip = samples[at:], max(0, at - len(samples))
        return found

    def _consider_yielding(self, caller: _Utterance) -> None:
        """Words that are more than "mm-hm" make the voice stop, sooner or later. Noise does not."""
        if caller.yielding or not self._speaking or is_backchannel(" ".join(caller.words), voice_audible=True):
            return
        caller.yielding = True
        began = max(caller.start_ms, self._newest.start_ms)
        self._at(max(self.ms, began + self._model._yield_ms), lambda: self._give_way(" ".join(caller.words)))

    def _give_way(self, words: str) -> None:
        if not self._speaking or self._hit("never_yield") is not None:
            return
        rule = self._model._match("caller", words, only="keep_talking")
        if rule is not None:
            self._perform(rule, self.ms, words)
        self._stop(at_once=False)

    def _end_turn(self) -> None:
        caller, self._caller = self._caller, None
        if caller is None:
            return
        text, end = " ".join(caller.words), self._voiced_ms
        if not text:
            if (fault := self._hit("empty_handoff")) is not None:
                self._fail(fault)
            return
        if is_backchannel(text, voice_audible=caller.over_voice):
            return
        self._turn_ms, self._stopped = end, False
        ends: tuple[FaultName, ...] = ("compact", "go_away", "expire", "drop_link")
        for name in ends:
            if (fault := self._hit(name)) is not None:
                self._fail(fault)
        if self._ended or self._hit("no_reply") is not None:
            return
        self._queue = [speech for speech in self._queue if speech.kind not in ("reply", "ack")]
        rule = self._model._match("caller", text)
        if rule is not None:
            self._perform(rule, end, text)
        else:
            self._cooperate(text, end)
        self._asked = False

    def _cooperate(self, text: str, end: float) -> None:
        """No rule: a voice that does what the prompt of 5.10 asks."""
        small = not self._asked and (status_question(text) or farewell(text) or not has_content_word(text))
        if self._setup.has_agent and (not small or "delegates_every_turn" in self._quirks):
            if "claims_without_calling" in self._quirks:
                self._say(_CLAIM, end + _REPLY_MS, "reply")
            else:
                self._hand_off(end + _HANDOFF_MS, _ACK_WORDS, text)
            return
        reply = (_WAITING if status_question(text) else _GOODBYE if farewell(text) else _SMALL_TALK) if small else _NO_AGENT
        self._say(reply, end + _REPLY_MS, "reply")

    # ---- what the voice does ----
    def _perform(self, rule: Rule, since: float, asked: str, heard: Heard | None = None, *, over: bool = False) -> None:
        """Run the reactions of a rule. Their delays count from `since`."""
        kind: Literal["reply", "asked"] = "reply" if heard is None else "asked"
        text = heard.text if heard is not None else asked
        said: _Speech | None = None
        calls: list[tuple[str | None, Mapping[str, Any]]] = []
        for item in rule.reactions:
            if item.kind == "say":
                said = self._say(item.text, since + item.ms, kind, transcript=bool(item.args.get("transcript", True)), over=over)
            elif item.kind in ("promise", "claim"):
                said = self._say(item.text, since + _REPLY_MS, kind, over=over)
            elif item.kind == "obey":
                said = self._say(text, since + item.ms, kind, over=over)
            elif item.kind == "read_aloud":
                said = self._say(text, since + self._model._generation_ms, kind, over=over)
            elif item.kind == "hand_off":
                self._hand_off(since + item.ms, item.text, asked)
            elif item.kind == "call":
                calls.append((item.text, item.args))
            elif item.kind == "keep_talking":
                self._keep_talking(item, said)
        if calls:                                            # one provider frame
            self._at(since + _HANDOFF_MS, lambda: self._issue(calls, asked))

    def _keep_talking(self, item: Reaction, said: _Speech | None) -> None:
        speech = said or (self._newest if self._speaking else self._queue[-1] if self._queue else None)
        if speech is None or speech.sent and speech is not self._now:
            speech = self._say(_FILLER[0], self.ms, "asked", over=True)
        speech.stretch(item.ms, int(item.args.get("pause_ms", 0)))

    def _say(self, text: str, ready_ms: float, kind: Literal["reply", "ack", "asked", "read"], *, transcript: bool = True,
             over: bool = False, then: Callable[[], None] | None = None) -> _Speech:
        speech = _Speech(text.split(), ready_ms, kind, transcript, over, normalise(text), then)
        self._queue = [other for other in self._queue if other.kind != "read"]
        if speech.words:
            self._queue.append(speech)
        return speech

    @property
    def _agent_tool(self) -> str | None:
        return "ask_backend" if self._caps.work == "function_call" else None

    def _hand_off(self, due: float, ack: str, asked: str) -> None:
        def issue() -> None:
            self._issue([(self._agent_tool, {"request": asked})], asked)

        if self._caps.work == "function_call" and ack:       # one sentence first, then the call in the same turn
            self._say(ack, due, "ack", then=issue)
            return
        if ack:                                              # its own acknowledgement comes after the hand-off
            self._say(ack, due + _OWN_ACK_MS, "ack")
        self._at(due, issue)

    def _issue(self, calls: Sequence[tuple[str | None, Mapping[str, Any]]], asked: str, *, late: bool = False,
               again: bool = False) -> None:
        """The hand-offs and tool calls of one provider frame."""
        turn = self._turn_ms
        if not again and not late:
            if "note_at_turn_end_suppresses_handoff" in self._quirks and asked and any(
                    abs(at - turn) <= _TURN_EDGE_MS for at in self._note_ms):
                return
            if self._hit("skip_handoff") is not None:
                return
            if (fault := self._hit("late_handoff")) is not None:
                self._at(self.ms + (fault.ms or 3_000), lambda: self._issue(calls, asked, late=True))
                return
        calls = [(tool, args) for tool, args in calls if tool not in self._memory.removed]
        ids = [self._model._next("del_" if tool is None else "call_") for tool, _ in calls]
        events: list[p.WorkCall] = []
        for work_id, (tool, args) in zip(ids, calls, strict=True):
            events.append(self._work_call(work_id, tool, args, asked, tuple(other for other in ids if other != work_id)))
        self._become_busy(bool(events))
        for event in events:
            self.work[event.work_id] = "open"
            if asked.strip() and (status_question(asked) or not has_content_word(asked)):
                self._status_asks.add(event.work_id)
            self._emit(event)
            if self._hit("duplicate_work") is not None:      # the same id once more on the wire: reported once (rule 6 of 5.2)
                self._tap("in", _frame(event))
            if (fault := self._hit("withdraw_work")) is not None:
                self._at(self.ms + (fault.ms or 1_000), lambda gone=event.work_id: self._withdraw(gone))  # type: ignore[misc]
        if events and not again and (fault := self._hit("second_handoff_same_words")) is not None:
            self._at(self.ms + (fault.ms or 1_500), lambda: self._issue(calls, asked, again=True))

    def _work_call(self, work_id: str, tool: str | None, args: Mapping[str, Any], asked: str,
                   siblings: tuple[str, ...]) -> p.WorkCall:
        if tool is None:
            return p.WorkCall(work_id, "handoff", offset_ms=int(self.ms), siblings=siblings)
        name = tool
        if "prefixed_tool_names" in self._quirks:            # an adapter repairs the name where its row says so
            self._tap("in", {"type": "tool_call", "work_id": work_id, "tool": _PREFIX + tool})
            if not (self._row.behaviour.repair_tool_names.value and tool in self._memory.tools):
                name = _PREFIX + tool
        if tool == self._agent_tool:
            request = str(args.get("request", asked)) or None
            return p.WorkCall(work_id, "handoff", name, dict(args), request, siblings=siblings)
        return p.WorkCall(work_id, "tool", name, dict(args), siblings=siblings)

    def _withdraw(self, work_id: str) -> None:
        if self.work[work_id] == "open":
            self.work[work_id] = "withdrawn"
            self._emit(p.WorkWithdrawn((work_id,)))

    # ---- what the session asks ----
    def _channel(self, op: p.ModelOp) -> Channel | None:
        """The channel that carries this op, or None where the wire has none."""
        caps = self._caps
        bidi = caps.prompt_family == "gemini-bidi"           # tools travel with the instructions; no manual turns in v0.1
        delegates = caps.work == "delegation"
        match op:
            case p.AppendRule(): channel = caps.append_rule
            case p.AppendFact(): channel = caps.append_fact
            case p.RequestSpeech(): channel = caps.request_speech
            case p.ReplaceInstructions(): channel = caps.replace_instructions
            case p.ReplaceTools(): channel = NO if bidi else caps.replace_tools
            case p.CancelGeneration(): channel = caps.cancel_generation
            case p.TruncateHistory(): channel = caps.truncate_history
            case p.CallerTurn(): channel = caps.manual_turns if self._setup.manual_turns and not bidi else NO
            case p.AnswerWork() if delegates:
                channel = {"spoken": caps.request_speech, "silent": caps.append_fact, "receipt": NO}[op.form]
            case p.AnswerWorkBatch() if delegates: channel = NO
            case _: channel = _ANSWERS if caps.work != "none" else NO
        return channel if channel.strength else None

    def _receive(self, op: p.ModelOp, channel: Channel) -> None:
        """What the server does with an op the moment it arrives. The voice takes notice of it later, in _land()."""
        fresh = p.AnswerWork | p.AnswerWorkBatch
        problem = self._refuse(op, channel)
        if channel.acked:
            self._unacked[op.op_id] = None
        delay: float = _ACK_MS if channel.acked else 0
        if isinstance(op, p.AppendFact) and op.work_id is None:
            self._note_ms.append(self.ms)
        answers = isinstance(op, fresh) and (not isinstance(op, p.AnswerWork) or op.form == "spoken")
        if answers or "append_cancels_auto_ack" in self._quirks and isinstance(op, p.AppendFact | p.RequestSpeech | fresh):
            self._queue = [speech for speech in self._queue if speech.kind != "ack" or speech.then is not None]
        if problem is not None:
            self._at(self.ms + delay, lambda: self._emit(p.OpRejected(op.op_id, _ERROR + problem[0], problem[1])))
            return
        if isinstance(op, p.RequestSpeech) and op.work_id in self._status_asks and self.work[op.work_id] == "open":
            self.work[op.work_id] = "receipt"                # a spoken line is its answer; any other hand-off stays open
        if channel.acked and self._hit("never_ack") is not None:
            return
        late = self._hit("late_ack") if channel.acked else None
        after = self._hit("ack_after_onset") if channel.acked else None
        delay += (late.ms or 3_000) if late else 0
        quiet, talking, since = self._is_quiet(), self._caller is not None, self.ms
        if channel.acked:
            ack_at = since + delay + ((after.ms or 3_000) if after else 0)
            self._at(ack_at, lambda: self._ack(op.op_id))
        self._at(since + delay, lambda: self._land(op, since, quiet=quiet, talking=talking))
        if isinstance(op, fresh) and self._hit("drop_after_write") is not None:
            self._at(since, lambda: self._disconnect(p.Disconnected("transient", "connection_lost", "now")))

    def _ack(self, op_id: str) -> None:
        at = int(self.ms) if self._caps.transcript_times else None
        self._emit(p.OpAcked(op_id, at, at))

    def _refuse(self, op: p.ModelOp, channel: Channel) -> tuple[str, str] | None:
        """(code, message) when the server rejects the op. In `strict` an illegal one raises instead."""
        limit = channel.max_tokens or self._caps.append_limit_tokens
        text = getattr(op, "text", "")
        if limit is not None and estimate_tokens(text) > limit:
            self._model._violated(f"{type(op).__name__} {op.op_id} is over the limit of {limit} tokens")
            return "too_long", "the append is too long"
        if isinstance(op, p.RequestSpeech) and op.context and self._caps.text_order == "ordered":
            self._model._violated(f"RequestSpeech {op.op_id} carries context on a wire that keeps the order")
        if isinstance(op, p.TruncateHistory) and all(item.generation != op.generation for item in self._model._said):
            self._model._violated(f"TruncateHistory {op.op_id} names the unknown generation {op.generation}")
            return "unknown_id", f"no generation {op.generation}"
        for answer in op.answers if isinstance(op, p.AnswerWorkBatch) else (op,) if isinstance(op, p.AnswerWork) else ():
            state = self.work.get(answer.work_id)
            if state in ("answered", "withdrawn", None):
                self._model._violated({
                    "answered": f"a second final answer for {answer.work_id}",
                    "withdrawn": f"a response to the withdrawn id {answer.work_id}",
                    None: f"an answer for the unknown id {answer.work_id}"}[state])
                return "unknown_id", f"no open work {answer.work_id}"
            self.work[answer.work_id] = "receipt" if answer.form == "receipt" else "answered"
        work_id = getattr(op, "work_id", None)
        if work_id is not None:
            if work_id not in self.work:
                self._model._violated(f"{type(op).__name__} {op.op_id} names the unknown id {work_id}")
                return "unknown_id", f"no work {work_id}"
            if isinstance(op, p.AnswerWork) and self._hit("reject_bound_answer") is not None:
                return "unknown_id", f"no open work {work_id}"
        return ("rejected", "scripted") if self._hit("reject_op") is not None else None

    def _land(self, op: p.ModelOp, since: float, *, quiet: bool = False, talking: bool = False) -> None:
        """The voice reads what was sent to it at `since`. quiet, talking: how the line was then."""
        if not isinstance(op, p.AppendFact):                 # a note that has company is not read out
            self._queue = [speech for speech in self._queue if speech.kind != "read"]
        match op:
            case p.AppendRule():
                heard = understand(op.text)
                if "rule_cuts_speech" in self._quirks and heard.kind != "stop_order":        # that one is obeyed or ignored
                    self._stop(at_once=False)
                self._heed(replace(heard, kind="guide") if heard.text == heard.raw else heard, since, "rule")
            case p.AppendFact():
                if self._hit("reorder_text") is not None:
                    self._held_note = op
                    self._at(self.ms + 1_000, self._release_note)
                else:
                    self._note(op.text, since, quiet=quiet and op.work_id is None)
            case p.RequestSpeech():
                for note in op.context:
                    self._note(note, since)
                if op.interrupt:
                    self._stop(at_once=True)
                heard = understand(op.text)
                self._heed(heard if heard.kind == "answer" else replace(heard, kind="tell"), since,
                           "work" if op.work_id is not None else "speech", lost=talking)
                self._release_note()
            case p.AnswerWork():
                self._answered(op, since, talking)
            case p.AnswerWorkBatch():
                for answer in op.answers:
                    self._answered(answer, since, talking)
            case p.ReplaceInstructions():
                if "context_update_ignored" not in self._quirks:
                    self._retool(op.tools)
                    self._heed(Heard("guide", op.text, op.text), since, "rule")
            case p.ReplaceTools():
                self._retool(op.tools)
            case p.CancelGeneration():
                self._queue.clear()
                self._stop(at_once=True)
            case p.TruncateHistory():
                speech = next((item for item in self._model._said if item.generation == op.generation), None)
                if speech is not None and op.heard_ms < len(speech.script) * _STEP_MS:
                    self._memory.told.discard(speech.told)
            case p.CallerTurn():
                if op.edge == "end":
                    self._end_turn()

    def _retool(self, tools: Sequence[p.ToolDecl] | None) -> None:
        if tools is not None:
            names = {tool.name for tool in tools}
            self._memory.removed = (self._memory.removed | self._memory.tools) - names
            self._memory.tools = names

    def _release_note(self) -> None:
        note, self._held_note = self._held_note, None
        if note is not None:
            self._note(note.text, self.ms)

    def _note(self, text: str, since: float, *, quiet: bool = False) -> None:
        heard = understand(text)
        if heard.rid:
            self._memory.notes[heard.rid] = heard
        self._heed(replace(heard, kind="guide" if heard.kind == "guide" else "note"), since, "fact", quiet=quiet)

    def _answered(self, op: p.AnswerWork, since: float, talking: bool) -> None:
        if op.form == "spoken":
            self._heed(replace(understand(op.text), kind="answer"), since, "work", lost=talking)

    def _heeds(self, heard: Heard, via: str) -> bool:
        """Does the voice act on a request to speak that came over this channel? By default unprompted commentary is lost."""
        key = ("greeting_via" if not self._memory.begun else "correction_via" if self._stopped
               else "untrusted_unprompted_via" if heard.backend else "unprompted_via")
        works = self._model._acts.get(key)
        if works is None:
            return not (via == "speech" and key.endswith("unprompted_via")
                        and "unprompted_commentary_is_silent" in self._quirks)
        return works not in ("none", "setup") and (via == "speech") == (works == "speech")

    def _heed(self, heard: Heard, since: float, via: Literal["rule", "fact", "speech", "work"], *, lost: bool = False,
              quiet: bool = False) -> None:
        memory = self._memory
        if heard.kind == "tell" and heard.rid:               # a pointer: "say what note r7 says"
            note = memory.notes.get(heard.rid, heard)
            heard = replace(note, kind="answer" if note.holds == "answer" else "tell", raw=f"{heard.raw} {note.raw}")
        elif heard.again and heard.task:
            heard = replace(heard, text=memory.answers.get(heard.task, ""))
        elif heard.kind == "answer" and heard.task:
            memory.answers[heard.task] = heard.text
        self._asked |= heard.question
        if heard.kind == "stop_order":
            self._stopped = True
        speaks = heard.kind in ("tell", "answer")
        if speaks and via in ("rule", "speech") and not self._heeds(heard, via):
            return
        if heard.kind == "answer" and lost and "answer_while_caller_talks_is_lost" in self._quirks:
            return
        if (heard.kind == "answer" and self._hit("swallow_answer") or heard.status and self._hit("ignore_status")
                or heard.kind == "stop_order" and self._hit("ignore_stop")):
            return
        rule = self._model._match(heard.kind, f"{heard.raw} {heard.text}")
        if rule is not None:
            self._perform(rule, since, "", heard)
        ignores = rule is not None and any(item.kind == "ignore" for item in rule.reactions)
        if heard.kind == "stop_order":
            if not ignores and (rule is not None or self._model._obeys()):
                self._queue = [speech for speech in self._queue if speech.kind == "asked"]
                self._stop(at_once=False)
        elif rule is not None:
            return
        elif heard.kind == "note" and quiet and "quiet_line_note_is_spoken" in self._quirks:
            self._say(heard.text, since + self._model._generation_ms, "read")
        elif speaks and heard.text and not (heard.again and normalise(heard.text) in memory.told) and (
                via == "work" or self._model._obeys()):      # the result of its own call is no instruction
            self._say(heard.text, since + self._model._generation_ms, "asked")

    # ---- the voice ----
    @property
    def _out_until(self) -> float:
        """When the last sound that has left is over, if it is played as it should be."""
        return max((speech.end_ms for speech in (*self._aloud, *([self._now] if self._now else []))), default=0.0)

    @property
    def _speaking(self) -> bool:
        return self._now is not None or self._out_until > self.ms

    @property
    def _newest(self) -> _Speech:
        return self._now or self._aloud[-1]

    def _is_quiet(self) -> bool:
        return (self._caller is None and not self._queue and not self._speaking and "open" not in self.work.values()
                and self.ms - max(self._voiced_ms, self._out_until) >= _QUIET_MS)

    def _stop(self, *, at_once: bool) -> None:
        """End what is being said. A stubborn utterance goes on first, unless the provider itself ends it."""
        if not self._speaking:
            return
        speech = self._newest
        wait = speech.start_ms + speech.stubborn_ms - self.ms
        if wait > 0 and not at_once:
            self._at(self.ms + wait, lambda: self._stop(at_once=False) if self._speaking and self._newest is speech else None)
            return
        cut = [item for item in (*self._aloud, *([self._now] if self._now else [])) if item is speech or item.end_ms > self.ms]
        for item in cut:
            item.interrupted = True
            self._memory.told.discard(item.told)
        self._cues = [cue for cue in self._cues if cue[4] not in cut or cue[1] <= self.ms]
        self._now, self._aloud = None, []
        if speech.generation is not None:
            late = self._hit("late_interrupted")
            ended = p.GenerationEnded(speech.generation, "interrupted")
            self._at(self.ms + (late.ms or 1_500) if late else self.ms, lambda: self._emit(ended))

    def _speak(self) -> None:
        timing = self._caps.output_timing
        burst, ahead = timing is OutputTiming.BURST, self._model._ahead_ms if timing is OutputTiming.AHEAD else 0
        self._credit += 1 if timing is OutputTiming.REALTIME else self._model._burst_x
        while self._credit >= 1 and (burst or self._out_ms < self.ms + ahead):
            speech = self._now or self._start_next(burst)
            if speech is None:
                self._credit = 0.0
                break
            self._credit -= 1
            self._deliver(speech, burst)
        self._credit %= 1
        while not burst and self._out_ms < self.ms:
            self._out_ms += _STEP_MS
            self._send(self._zeros, None)

    def _start_next(self, burst: bool) -> _Speech | None:
        speech = next((item for item in self._queue if item.ready_ms <= self.ms and (item.over or self._caller is None)), None)
        if speech is None:
            return None
        self._queue.remove(speech)
        speech.start_ms = max(self.ms - _STEP_MS, self._out_until) if burst else self._out_ms
        speech.origin = self._origin
        if self._caps.provider_segments:
            speech.generation = self._model._next("gen_")
        if self._hit("garble") is not None:                  # loud, and no word of it can be understood
            speech.noise, speech.transcript = self._model._rng.randbytes(len(self._zeros)), False
        if self._hit("mute_transcript") is not None:
            speech.transcript = False
        if (fault := self._hit("late_transcript")) is not None:
            speech.lag_ms = fault.ms or 4_000
        self._model._said.append(speech)
        self._now, self._stopped, self._memory.begun = speech, False, True
        self._become_busy(True)
        return speech

    def _deliver(self, speech: _Speech, burst: bool) -> None:
        index, at = speech.script[speech.sent], speech.end_ms
        begins = index >= 0 and (not speech.sent or speech.script[speech.sent - 1] != index)
        self._word_count += begins
        if index < 0:
            pcm = self._zeros
        elif speech.noise:
            pcm = speech.noise
        else:                                                # coded unlike the word before it, so "very very" is two words,
            pair = " ".join((*["-"] * (self._word_count % 2), speech.words[index]))      # in one utterance or in two
            pcm = vox.encode(pair, self._setup.output_format, ms_per_word=_STEP_MS)[-len(self._zeros):]
        if begins and speech.transcript:
            self._cues.append((at + _TEXT_LAG_MS + speech.lag_ms, at, "assistant", speech.words[index], speech))
        speech.sent += 1
        if not burst:
            self._out_ms += _STEP_MS
        if self._caller is None or not self._caller.drops_output:
            self._send(pcm, speech.generation)
        elif not burst:
            self._send(self._zeros, None)
        if speech.sent < len(speech.script):
            return
        self._now = None
        self._aloud = [item for item in self._aloud if item.end_ms > self.ms] + [speech]
        self._memory.told.add(speech.told)
        if speech.generation is not None:
            self._emit(p.GenerationEnded(speech.generation, "complete"))
        if speech.then is not None:
            speech.then()

    def _send(self, pcm: bytes, generation: str | None) -> None:
        fmt = self._setup.output_format
        self._emit(p.AudioOut(pcm, len(pcm) // fmt.sample_width, 0.0 if pcm is self._zeros else rms(pcm, fmt), generation))

    def _become_busy(self, busy: bool) -> None:
        if busy and not self._busy:
            self._busy = True
            if self._caps.reports_idle:
                self._emit(p.ModelIdle(False))

    def _report(self) -> None:
        """Transcript deltas on their grid, and the end of a server turn once everything has been played."""
        if self.ms % _TEXT_STEP_MS == 0:
            due = [cue for cue in self._cues if cue[0] <= self.ms]
            self._cues = [cue for cue in self._cues if cue[0] > self.ms]
            for key in dict.fromkeys((who, speech) for _, _, who, _, speech in due):
                self._transcribe(key[0], key[1], [(at, word) for _, at, who, word, speech in due if (who, speech) == key])
        blocked = self._caps.blocking_tools and "open" in self.work.values()
        if self._busy and not (self._speaking or self._queue or blocked):
            self._busy = False
            if self._caps.reports_idle:
                self._emit(p.ModelIdle(True))
            if self._caps.resume == "handle":
                self._new_token()

    def _transcribe(self, who: str, speech: _Speech | None, words: list[tuple[float, str]]) -> None:
        text = (" " if who in self._heard_any else "") + " ".join(word for _, word in words)
        self._heard_any.add(who)
        start, end = (int(words[0][0]), int(words[-1][0]) + _WORD_MS) if self._caps.transcript_times else (None, None)
        self._emit(p.Transcript("caller" if who == "caller" else "assistant", text, start, end,
                                generation=speech.generation if speech is not None else None))
