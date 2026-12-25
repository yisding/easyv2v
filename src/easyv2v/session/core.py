"""The single synchronous owner of session state (6.1)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import functools
import traceback
from collections import deque
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypeVar, cast

from easyv2v import text as words
from easyv2v._clock import now as loop_now
from easyv2v.errors import error
from easyv2v.events import (
    AssistantSaid,
    AssistantStarted,
    AssistantStopped,
    AssistantText,
    CallerPartial,
    CallerSaid,
    CallerStarted,
    CallerStopped,
    DeadAir,
    DirectiveIssued,
    DirectiveState,
    Event,
    FactsChanged,
    HoldChanged,
    KeyPress,
    MonitorTripped,
    Problem,
    ProviderNotice,
    ReplyTimed,
    StageChanged,
    StageNotApplied,
    StageRefused,
    StopPhrase,
    ToolDenied,
    ToolFinished,
    Underrun,
    journal_name,
)
from easyv2v.models import protocol as p
from easyv2v.models.capabilities import OutputTiming
from easyv2v.oversight import Block, EndCall, GoToStage, Speech, StopHeard, StopWork
from easyv2v.playback.player import Edge
from easyv2v.prompts import text as wrap
from easyv2v.prompts.voice import compose
from easyv2v.session import ports
from easyv2v.session.call import Call
from easyv2v.session.lifecycle import Host, call_later
from easyv2v.session.speech import CORRECT_S, SILENCE_S, SpeechControl
from easyv2v.steering import planner
from easyv2v.steering.delivery import Pending
from easyv2v.steering.directives import (
    Correct,
    Directive,
    Guide,
    HeardNote,
    Kind,
    Note,
    ProgressNote,
    ReofferLine,
    Retraction,
    Say,
    Silence,
    StageNote,
    StateCard,
    StopOrder,
    Tell,
    kind_of,
)
from easyv2v.steering.receipts import Evidence, EvidenceKind, ReceiptState, Route
from easyv2v.steering.stages import StageDecision
from easyv2v.steering.store import DesiredState
from easyv2v.transports.protocol import KeyPressed, Played, TransportClosed
from easyv2v.types import Floor, TaskStatus, Told, Turn
from easyv2v.view import ConversationView

if TYPE_CHECKING:
    from easyv2v._clock import IdSource
    from easyv2v.audio.formats import Clip, Speaker
    from easyv2v.models.protocol import ModelEvent, ModelOp, ToolDecl
    from easyv2v.oversight import Action
    from easyv2v.playback.ledger import Heard
    from easyv2v.playback.player import Cut
    from easyv2v.profiles import BridgePolicy, IdlePolicy, Limits
    from easyv2v.session.lifecycle import Handle
    from easyv2v.session.link import LinkSupervisor
    from easyv2v.session.ports import Input, Parts
    from easyv2v.steering.api import Steering
    from easyv2v.steering.delivery import Release
    from easyv2v.steering.receipts import Receipt
    from easyv2v.steering.stages import Stage
    from easyv2v.steering.verify import Verdict
    from easyv2v.tools import ToolCall
    from easyv2v.transports.protocol import TransportInfo
    from easyv2v.types import FloorState, TaskRecord
    from easyv2v.view import CallHandle, Facts

_HEARD_QUIET_S = 0.25                              # an utterance is over when nothing has been audible for this long
_CUT_IN_S = 0.7                                    # the caller talks over a reply this soon after its onset: a cut-in (3.1)
_DEAD_AIR_S = 3.0                                  # a shorter silence is an ordinary pause
_REMEMBERED = 8                                    # utterances whose late transcripts are still matched
_CALLER_NUMBERS = 1_000_000                        # the caller's utterances are numbered from here, apart from our segments
_ASK_LOOP_S = 2.0                                  # the longest a worker thread waits for the loop (5.5)
_ANSWERS = (p.AnswerWork, p.AnswerWorkBatch)
_PASSING = (ProgressNote, StateCard, HeardNote, StageNote, Retraction, StopOrder)     # said once; never kept in force
_SPOKEN = frozenset({Kind.TELL, Kind.STATUS, Kind.QUESTION, Kind.ANSWER, Kind.GREETING, Kind.SAY, Kind.CORRECT})
_RETRIED = (Note, Guide, Tell, Say)                # exact types: what an app may send again under the same key
_ARRIVED = frozenset({ReceiptState.ACKED, ReceiptState.DELIVERED, ReceiptState.OBSERVED, ReceiptState.FAILED,
                      ReceiptState.CUT_OFF, ReceiptState.INCONCLUSIVE})
T = TypeVar("T")


@dataclass(slots=True, kw_only=True)
class Shell:
    """What the Core is given by the Session: who is calling, the options, and the ways out."""
    session_id: str
    conversation_id: str
    tag: str
    info: TransportInfo
    ids: IdSource
    facts: Facts
    policy: BridgePolicy
    limits: Limits
    write: Callable[[str, Mapping[str, Any], str | None], int]       # Journal.write
    publish: Callable[[Event], None]                                 # to the subscribers' queues; never blocks
    leave: Callable[[str], object]                                   # begin a graceful stop, with its reason
    hang_up: Callable[[str], object]                                 # the transport's hang-up action, then the same
    caller_id: str | None = None
    language: str = "en"
    persona: str = ""
    briefing: str = ""
    prompt_language: str | None = None
    has_agent: bool = False
    agent_can: tuple[str, ...] = ()
    delegate_when: tuple[str, ...] = ()
    dont_delegate_when: tuple[str, ...] = ()
    tools: Callable[[], tuple[ToolDecl, ...]] = tuple                # what the current stage exposes to the voice
    stages: tuple[Stage, ...] = ()
    greeting: str | Clip | Say | None = None
    idle: IdlePolicy | None = None
    speaker: Speaker | None = None
    deps: Any = None
    clock: Callable[[], float] = loop_now
    later: Callable[[float, Callable[[], None]], Handle] = call_later


@dataclass(slots=True)
class Utterance:
    """One segment of assistant speech, as the Core follows it from its onset until the caller has heard it."""
    segment: int
    began: float
    generation: str | None = None
    pieces: list[str] = field(default_factory=list)
    rx_ms: float = 0.0
    played_at: float | None = None
    said: Heard | None = None                                        # what AssistantSaid reported last
    interrupted: bool = False
    voiced: bool = False                                             # its first sound has arrived
    text_at: float | None = None                                     # when text arrived that `said` does not know
    checked: int = -1                                                # length of the text at the monitors' final check
    shown: int = 0                                                   # length of the heard text the verifier has seen
    judged: str = ""                                                 # the heard text recovery has looked at
    held: bool = False                                               # it began while the hold was armed
    unchecked_ms: float = 0.0                                        # ... and this much was released before it was checked

    @property
    def text(self) -> str:
        return "".join(self.pieces)


@dataclass(slots=True)
class CallerWords:
    """The caller's words of one utterance, or of one turn."""
    started_at: float
    number: int = 0                                                  # of an utterance: what monitors know it by
    pieces: list[str] = field(default_factory=list)
    ended_at: float = 0.0                                            # when the newest piece arrived
    stopped: bool = False                                            # it began with a stop phrase, which has been acted on

    @property
    def text(self) -> str:
        return "".join(self.pieces).strip()


@dataclass(slots=True)
class _Sent:
    """Wire operations that left together, until each is acknowledged."""
    receipts: tuple[str, ...]
    waiting: set[str]
    quiet: bool


class Core:
    """Handles one Input at a time, to completion. All session state changes here, on the event loop's thread.
    It is also the Runtime that the components are given."""
    parts: Parts
    link: LinkSupervisor

    def __init__(self, shell: Shell) -> None:
        self.shell = shell
        self.host = Host(shell.clock, shell.later, self._task_failed, self.post)
        self.speech = SpeechControl(self)
        self.call = Call(self)
        self._queue: deque[Input] = deque()
        self._draining = False
        self._waking = False
        self._at = 0.0
        self._t0: float | None = None
        self._out: list[Event | tuple[str, Mapping[str, Any], str | None]] = []
        self._floor: FloorState | None = None
        # receipts
        self._changed: dict[str, Receipt] = {}
        self._announced: set[str] = set()
        self._sent: dict[str, _Sent] = {}
        self._writes_blocked: dict[str, str] = {}                    # receipt id -> the owner whose block ends with it
        self._lasting: dict[str, Receipt] = {}                       # receipts of directives that may be in force
        self._ops: list[ModelOp] = []                                # they leave after the playback effects of this step
        self._wire_open = False
        self._replaced: dict[str, Directive] = {}                    # receipt id -> what it takes the place of, once it leaves
        # the conversation
        self.utterances: dict[int, Utterance] = {}
        self._caller_turns: list[Turn] = []
        self._turn: CallerWords | None = None
        self._utterance: CallerWords | None = None
        self._caller_number = _CALLER_NUMBERS
        self._ended: CallerWords | None = None                       # the last utterance: a late piece still belongs to it
        self._voice_began: float | None = None                       # the caller's newest voice onset
        self._voice_used = True                                      # it already dates an utterance
        self._voiced_since_handoff = False
        self._last_voiced: float | None = None
        self._caller_talking = False
        self._reply_from: float | None = None                        # the first-word clock runs from here
        self._reply: tuple[float, float] | None = None               # (onset, first word in ms) until it cannot be a cut-in
        self._unclocked: float | None = None                         # a reply began before the caller's words had a transcript
        self._timed_for: float | None = None                         # the last voiced frame whose reply has been timed
        self._fresh: set[str] = set()                                # tasks whose answer waits for the caller's new words
        self._silent_from: float | None = None
        self._silent_on = {"agent": False, "voice": False, "explained": False}       # what this silence has been waiting for
        self._heard_since_caller = False
        self._quiet_from: float | None = None
        # the rest
        self.clips_heard: set[str] = set()
        self._tools_done: set[str] = set()
        self._triggers: list[str] = []
        self._guards_due = False
        self._going = False
        self._stage_resent = -1
        self._hold = False
        self._known: dict[str, Any] = {}                             # what the floor tracker was told last
        self._second = 0.0
        self._counts: dict[str, float] = {}
        self._hold_counts = [0, 0, 0]
        self._added_hold_ms = 0.0
        self.received_ms: Callable[[], float] = lambda: 0.0          # caller audio since the start: the uplink's counter
        self.last_voiced: Callable[[], float | None] = lambda: None  # when the last frame with caller speech arrived: the uplink's
        self._received = 0.0
        self._standby_ms = 0.0
        self.model_rate = 24_000                                     # samples per second of the model's output format
        self.caller_left = False
        self.muted = False
        self.closing = False

    def attach(self, parts: Parts, link: LinkSupervisor) -> None:
        """Connect the components. Their optional hooks are set here, because only the Core sees all of them."""
        self.parts, self.link = parts, link
        receipts, stages = parts.receipts, parts.stages
        receipts.on_change = self._receipt_changed
        receipts.waiting_for = parts.delivery.waiting_for
        receipts.on_withdraw = self._withdrawn
        receipts.in_force = parts.store.holds
        parts.verifier.allows = stages.allows
        stages.off_loop = self._any_move
        stages.view_now = self.view
        stages.on_problem = lambda code, message: self.emit(Problem(code=code, message=message, fatal=False))
        parts.oversight.hold_stages = frozenset(stage.name for stage in self.shell.stages if stage.hold)

    # ---- the input loop ----
    def post(self, item: Input) -> None:
        """Append; drain unless already draining. From another thread: do that on the loop."""
        if not self.host.on_loop:
            if self.host.loop is not None and not self.host.loop.is_closed():
                self.host.loop.call_soon_threadsafe(self._post_stamped, item)
            return
        self._queue.append(item)
        self._drain()

    def _post_stamped(self, item: Input) -> None:
        self.post(replace(item, at=self.shell.clock()))              # a worker thread cannot read the loop's clock

    def _drain(self) -> None:
        if self._draining or self._t0 is None:                       # before begin() everything waits
            return
        self._draining = True
        try:
            while self._queue:
                item = self._queue.popleft()
                self._at = item.at
                started = self.shell.clock()
                self._contain(lambda item=item: self._handle(item))  # type: ignore[misc]
                self._finish_step()
                lag = self.shell.clock() - started
                self._counts["loop_lag_ms"] = max(self._counts.get("loop_lag_ms", 0.0), lag * 1000)
                if lag > min(self.shell.info.lead_ms, 100) / 1000:
                    self.emit(Problem(code="loop_lag", message=f"{type(item).__name__} took {lag * 1000:.0f} ms", fatal=False))
        finally:
            self._draining = False

    @contextmanager
    def _as_step(self) -> Iterator[float]:
        """Run a synchronous call from outside, such as `session.stages.go()`, as one step of its own."""
        if self._draining:
            yield self._at
            return
        self._draining, self._at = True, self._clock()
        try:
            yield self._at
            self._finish_step()
        finally:
            self._draining = False
        self._drain()

    def _clock(self) -> float:
        try:
            return self.shell.clock()
        except RuntimeError:                                         # no loop runs: the session has not been started
            return self._at

    def _finish_step(self) -> None:
        self._contain(lambda: self._after(self._at))
        self._contain(self._send_ops)                                # also when the step above failed
        self._wire_open = False
        self.flush()

    def _contain(self, step: Callable[[], object]) -> None:
        """A bug in one step must not end the call: the next input finds a session that still works."""
        try:
            step()
        except Exception as failure:
            self.emit(Problem(code="internal", message=f"{type(failure).__name__}: {failure}", fatal=False))
            self.journal("internal", {"traceback": "".join(traceback.format_exception(failure))})

    def _wake(self) -> None:
        """Something changed outside a step: run one soon, so that it is published and acted on."""
        if not self._draining and not self._waking and self.host.loop is not None:
            self._waking = True
            self.shell.later(0.0, self._awake)

    def _awake(self) -> None:
        self._waking = False
        with self._as_step():
            pass

    # ---- Runtime ----
    @property
    def now(self) -> float:
        return self._at if self._draining or not self.host.on_loop else self._clock()

    @property
    def conn(self) -> int:
        return self.link.conn

    @property
    def tag(self) -> str:
        return self.shell.tag

    @property
    def on_loop(self) -> bool:
        return self.host.on_loop

    def new_id(self, prefix: str) -> str:
        return self.shell.ids.next(prefix)

    def submit(self, op: ModelOp) -> bool:
        """Within a step the wire waits for the last effect on playback (I16). False: it cannot leave."""
        if self._draining and not self._wire_open and self.link.up:
            self._ops.append(op)
            return True
        return self._submit(op)

    def _submit(self, op: ModelOp) -> bool:
        if self.closing and not isinstance(op, _ANSWERS) and getattr(op, "work_id", None) is None:
            sent = False                                             # I17: only answers that are owed
        else:
            sent = self.link.submit(op)
        if not sent:
            self.journal("unsent", {"op": type(op).__name__, "op_id": op.op_id})
        elif isinstance(op, _ANSWERS):
            for answer in op.answers if isinstance(op, p.AnswerWorkBatch) else (op,):
                self.parts.floor.work_answered(answer.work_id, self.now)
            if self.parts.row.capabilities.reports_idle:
                self.parts.floor.model_idle(False, self.now)         # it will generate now
        return sent

    def emit(self, event: Event) -> None:
        if not self.host.on_loop:
            if self.host.loop is not None and not self.host.loop.is_closed():
                self.host.loop.call_soon_threadsafe(self.emit, event)
            return
        self._out.append(event)
        if isinstance(event, ToolFinished):
            if event.ok:
                self._tools_done.add(event.name)
            self._guards_due = True
            self._triggers.append("tool")
        elif isinstance(event, ToolDenied):
            self.call.on_tool_denied(event)
        self._wake()

    def journal(self, name: str, data: Mapping[str, Any], *, cause: str | None = None) -> None:
        if not self.host.on_loop:
            if self.host.loop is not None and not self.host.loop.is_closed():
                self.host.loop.call_soon_threadsafe(lambda: self.journal(name, data, cause=cause))
            return
        self._out.append((name, data, cause))
        self._wake()

    def arm(self, name: str, delay_s: float) -> None:
        self.host.arm(name, delay_s)

    def disarm(self, name: str) -> None:
        self.host.disarm(name)

    def spawn(self, name: str, coro: Coroutine[Any, Any, object]) -> None:
        self.host.spawn(name, coro)

    def cancel(self, name: str) -> None:
        self.host.cancel(name)

    def view(self, trigger: str = "manual") -> ConversationView:
        parts, floor, stage = self.parts, self.floor(), self.parts.stages.current
        player = parts.player
        return ConversationView(
            session_id=self.shell.session_id, conversation_id=self.shell.conversation_id, caller_id=self.shell.caller_id,
            revision=floor.caller_rev, turns=self.turns(), speaking_now=player.heard().unheard if player.audible else "",
            stage=stage.name if stage is not None else None, stage_revision=parts.stages.revision,
            facts=dict(self.shell.facts), tasks=parts.ledger.all, in_force=parts.store.in_force,
            clips_heard=frozenset(self.clips_heard), tools_done=frozenset(self._tools_done), trigger=cast(Any, trigger))

    def floor(self) -> FloorState:
        if self._floor is None or not self._draining:
            self._floor = self.parts.floor.state(self.now)
        return self._floor

    def call_handle(self, tool_call: ToolCall | None = None) -> CallHandle:
        return _Handle(self, tool_call)

    def issue(self, directive: Directive) -> Receipt:
        return self.parts.steering.issue(directive)

    def play_clip(self, clip: Clip, owner: str) -> Receipt:
        return self.issue(Say(clip, key=owner, source="runtime"))

    @property
    def has_speaker(self) -> bool:
        return self.shell.speaker is not None

    async def speak(self, text: str) -> Clip:
        if self.shell.speaker is None:
            raise error("E404", message="there is no speaker= to turn text into audio", fix="pass speaker= or use a Clip")
        return await self.shell.speaker(text)

    # ---- what the session uses ----
    def turns(self) -> tuple[Turn, ...]:
        said = [*self._caller_turns, *self.parts.player.ledger.turns()]
        if self._turn is not None:
            said.append(Turn("caller", self._turn.text, self._turn.started_at, settled=False))
        return tuple(sorted(said, key=lambda turn: turn.started_at))

    def desired(self) -> DesiredState:
        """What a provider session should look like now (6.9)."""
        shell, parts, stage = self.shell, self.parts, self.parts.stages.current
        return DesiredState(
            persona=shell.persona, briefing=shell.briefing, language=shell.prompt_language,
            stage=stage.name if stage is not None else None, stage_rev=parts.stages.revision,
            guidance=stage.guidance if stage is not None else "", in_force=parts.store.in_force,
            shared_facts={name: str(shell.facts[name]) for name in sorted(shell.facts.shared) if name in shell.facts},
            tools=shell.tools(), agent_can=shell.agent_can, delegate_when=shell.delegate_when,
            dont_delegate_when=shell.dont_delegate_when, heard=self.turns(),
            open_tasks=tuple(task for task in parts.ledger.all if task.status not in _ENDED))

    def fences(self) -> dict[str, Any]:
        """The fence values that go into every journal record (5.15)."""
        if not hasattr(self, "parts"):
            return {}
        floor, active = self._floor, self.parts.ledger.active
        return {"conn": self.link.conn, "seg": self.parts.player.segment, "stage_rev": self.parts.stages.revision,
                "caller_rev": floor.caller_rev if floor is not None else 0,
                "task": f"{active.id}.{active.revision}" if active is not None else None}

    def begin(self) -> None:
        """The session's clock starts here."""
        self.host.bind()
        self.shell.facts._attach(asyncio.get_running_loop())
        self._t0 = self._at = self._second = self.shell.clock()
        self.post(ports.Tick(at=self._at))                           # and with it what was asked before

    def elapsed(self) -> float:
        return self.shell.clock() - self._t0 if self._t0 is not None else 0.0

    def begin_call(self) -> None:
        """Everything is open: enter the first stage and greet the caller."""
        with self._as_step() as now:
            if self.shell.stages:
                self.go_to_stage(self.shell.stages[0].name, by="start")
            self._guards_due = True                                  # facts may have been set before the call
            self.consider_hold()
            self.call.begin(now)

    def close_admission(self) -> None:
        """Step 1 of the stop: from here on nothing new is accepted."""
        with self._as_step() as now:
            self.closing = True
            self.parts.steering.closed = True
            self.call.end()
            self.parts.gateway.close("the call is ending")
            self.parts.approvals.close_all("closed", now)

    def still_speaking(self) -> bool:
        return not self.caller_left and (self.parts.player.audible or self.speech.playing_clip)

    def settle(self, reason: str) -> None:
        """Step 7 of the stop: whatever still waits gets its answer."""
        with self._as_step() as now:
            for utterance in list(self.utterances.values()):
                if utterance.said is None and utterance.played_at is not None:
                    self._finish_utterance(utterance, now, interrupted=self.parts.player.audible)
            self._close_caller_turn(now)
            self.parts.receipts.settle_all(now)

    @property
    def feed_silence(self) -> bool:
        """Must the model not hear the caller? Muted, half duplex while the voice is audible, a non-interruptible clip."""
        return self.deaf or self.speech.clip_shields

    @property
    def deaf(self) -> bool:
        """Must our own voice detector not hear the caller either?"""
        return self.muted or (self.shell.info.echo == "open" and self.parts.player.audible)

    # ---- other threads ----
    def on_the_loop(self, fn: Callable[[], T], otherwise: T) -> T:
        """Run fn in a step on the loop and wait for it, from any thread. `otherwise`: what a wait of 2 s ends with."""
        if self.host.on_loop:
            with self._as_step():
                return fn()
        future: concurrent.futures.Future[T] = concurrent.futures.Future()

        def run() -> None:
            if future.set_running_or_notify_cancel():                # False: the thread has given up, so nothing happens
                try:
                    with self._as_step():
                        future.set_result(fn())
                except Exception as failure:
                    if not future.done():
                        future.set_exception(failure)
        if self.host.loop is None or self.host.loop.is_closed():
            return otherwise
        self.host.loop.call_soon_threadsafe(run)
        try:
            return future.result(_ASK_LOOP_S)
        except concurrent.futures.TimeoutError:
            return otherwise if future.cancel() else future.result()

    def go_to_stage(self, name: str, *, reason: str = "", by: str = "app") -> StageDecision:
        """Every stage move passes here. From a worker thread it is posted, and the thread waits for the decision."""
        if not self.host.on_loop:
            future: concurrent.futures.Future[StageDecision] = concurrent.futures.Future()
            self.post(ports.AppCommand(at=self._at, name="go_to_stage",
                                       args={"name": name, "reason": reason, "by": by, "future": future}))
            try:
                return future.result(_ASK_LOOP_S)
            except concurrent.futures.TimeoutError:
                if future.cancel():                                  # the loop has not begun it, and now never will
                    return StageDecision(False, "", 0, "timed out")
                return future.result()
        with self._as_step():
            outer, self._going = self._going, True
            try:
                decision = self.parts.stages.go(name, reason=reason, by=by)
            finally:
                self._going = outer
            if not decision.moved:
                self.emit(StageRefused(stage=decision.stage, to=name, reason=decision.reason))
            return decision

    def _any_move(self, name: str, reason: str, by: str) -> StageDecision | None:
        """StageMachine.off_loop: `session.stages.go()` takes the same way as every other move."""
        return None if self._going and self.host.on_loop else self.go_to_stage(name, reason=reason, by=by)

    def end_call(self, *, after: Clip | str | None = None, reason: str = "") -> None:
        self.post(ports.AppCommand(at=self.now, name="end_call", args={"after": after, "reason": reason}))

    # ---- one input ----
    def _handle(self, item: Input) -> None:
        now = item.at
        if self._second == 0.0:
            self._second = now
        match item:
            case ports.Tick():
                self._tick(now)
            case ports.FromModel():
                self._from_model(item.event, item.conn, now)
            case ports.FromTransport():
                self._from_transport(item.event, now)
            case ports.CallerVoice():
                self._caller_voice(item.speaking, item.last_voiced_at, now)
            case ports.Issued():
                self._issued(self.parts.receipts.get(item.receipt_id), now)
            case ports.BrainUpdate():
                self.parts.bridge.on_brain_update(item.task_id, item.revision, item.update, now)
            case ports.ToolDone():
                self.parts.bridge.on_tool_done(item.task_id, item.call_id, now)
            case ports.ReviewDone():
                self._apply(self.parts.oversight.on_review(item.director, item.based_on, item.stage_rev, item.result,
                                                           self.view(), now), f"director:{item.director}", now)
            case ports.MonitorVerdict():
                self._apply(self.parts.oversight.on_verdict(item.monitor, item.segment, item.result, now),
                            f"monitor:{item.monitor}", now, self.utterances.get(item.segment))
                self._pass_text(self.utterances.get(item.segment))
            case ports.TimerFired():
                self._timer(item, now)
            case ports.LinkChanged():
                self._end_generation(now)
                self.speech.on_link(item.up, now)
                self.call.on_link(item.up, now)
            case ports.AppCommand():
                self._command(item.name, item.args, now)

    def _timer(self, item: ports.TimerFired, now: float) -> None:
        if not self.host.is_current(item):
            return
        parts, name = self.parts, item.name
        owner = name.partition(":")[0]
        if owner == "bridge":
            parts.bridge.on_timer(name, now)
        elif owner == "approvals":
            parts.approvals.on_timer(name, now)
        elif owner == "speech":
            self.speech.on_timer(name, now)
        elif owner == "call":
            self.call.on_timer(name, now)
        elif owner == "link":
            self.link.on_timer(name, now)
        elif owner == "oversight":
            parts.oversight.on_timer(name, self.view(), now)

    def _command(self, name: str, args: Mapping[str, Any], now: float) -> None:
        if name == "start_task":
            self.start_task(str(args["request"]))
        elif name == "stop_task":
            self.parts.bridge.stop(str(args.get("reason", "app")), now)
        elif name == "end_call":
            self.call.end_call(args.get("after"), str(args.get("reason") or ""), now)
        elif name == "resume_gate":
            self.speech.resume(now)
        elif name == "facts_changed":
            self.facts_changed(tuple(args["keys"]))
        elif name == "mute":
            self.muted = bool(args.get("on", True))
        elif name == "adopt_receipt":
            self.parts.receipts.adopt(args["receipt"], now)
            if not args["receipt"].settled:
                self._issued(args["receipt"], now)
        elif name == "go_to_stage":
            future = args.get("future")
            if future is None or future.set_running_or_notify_cancel():
                decision = self.go_to_stage(args["name"], reason=args.get("reason", ""), by=args.get("by", "app"))
                if future is not None:
                    future.set_result(decision)

    def start_task(self, request: str) -> str:
        if self.closing:
            raise error("E408", message="the session has closed; no new task is started", fix="start tasks during the call")
        return self.parts.bridge.start(request, origin="app", optional=False, now=self.now)

    # ---- from the model ----
    def _from_model(self, ev: ModelEvent, conn: int, now: float) -> None:
        if conn != self.link.conn:                                   # I15. A link being prepared is the supervisor's
            if not self.link.on_standby(conn, ev, now):
                self.journal("stale_conn", {"conn": conn, "event": type(ev).__name__})
            return
        parts = self.parts
        if isinstance(ev, p.AudioOut):
            self._audio(ev, now)
        elif isinstance(ev, p.Transcript):
            self._assistant_text(ev, now) if ev.who == "assistant" else self._caller_text(ev, now)
        elif isinstance(ev, p.GenerationEnded):
            self._generation_ended(ev, now)
        elif isinstance(ev, p.ModelIdle):
            parts.floor.model_idle(ev.idle, now)
        elif isinstance(ev, p.WorkCall):
            self._work_call(ev, now)
        elif isinstance(ev, p.WorkWithdrawn):
            parts.bridge.on_work_withdrawn(ev, now)
        elif isinstance(ev, p.OpAcked):
            self._acked(ev, now)
        elif isinstance(ev, p.OpRejected):
            receipt_id = parts.receipts.by_op(ev.op_id) if ev.op_id is not None else None
            self._sent.pop(ev.op_id or "", None)
            if receipt_id is not None:
                parts.receipts.record(receipt_id, Evidence(EvidenceKind.REJECTED, now, ev.message))
            else:
                self.emit(ProviderNotice(code=ev.code, message=ev.message))
        self.link.on_event(ev, now)

    def _generation_ended(self, ev: p.GenerationEnded, now: float) -> None:
        edge = self.parts.player.on_generation_ended(ev, now)
        self.speech.on_generation_ended(ev, now)
        if edge is Edge.OFFSET or ev.reason == "interrupted":
            self._final_check(now)

    def _end_generation(self, now: float) -> None:
        """The link that was sending is gone, so nobody else will end its open generation. What arrived still plays."""
        player = self.parts.player
        utterance = self.utterances.get(player.segment)
        if player.speaking:
            player._break_off()
            if utterance is not None:
                utterance.interrupted = True
        if player.producing and utterance is not None and utterance.generation is not None:
            self._generation_ended(p.GenerationEnded(utterance.generation, "complete"), now)

    def _audio(self, ev: p.AudioOut, now: float) -> None:
        parts = self.parts
        self.speech.before_audio(ev, now)
        edge = parts.player.on_audio(ev, now)
        segment, ms = parts.player.segment, ev.samples * 1000 / self.model_rate
        # silence between two segments is trimmed, not fenced, and before the first segment there is nothing to fence
        fenced = segment > 0 and not parts.player.gate.admits(segment) and (
            ev.rms > parts.row.capabilities.silence_floor or parts.player.producing)
        self._count("rx_ms", ms)
        if fenced:
            self._count("fenced_ms", ms)
        utterance = self.utterances.get(segment)
        if utterance is None:
            utterance = self.utterances[segment] = Utterance(segment, now, ev.generation)
            for old in [number for number in self.utterances if number <= segment - _REMEMBERED]:
                del self.utterances[old]
        # A pause shorter than the gap between segments is not an end: the sentence goes on, with what it has said so far.
        onset = edge is Edge.ONSET and not utterance.voiced
        if onset:
            utterance.voiced, utterance.began, utterance.held = True, now, parts.player.hold_armed
            utterance.generation = utterance.generation or ev.generation
        utterance.rx_ms += ms
        if onset and not fenced:
            parts.floor.voice_onset(segment, now)
            self.speech.on_onset(segment, now)
            self.call.on_voice(now)
            self._judge(parts.verifier.utterance(segment, parts.player.heard(segment), now, False, now), now)
        elif edge is Edge.OFFSET:
            self._final_check(now)

    def _assistant_text(self, ev: p.Transcript, now: float) -> None:
        parts, player = self.parts, self.parts.player
        utterance = self._utterance_of(ev, player.on_transcript(ev, now), now)
        parts.floor.voice_text(now, start_ms=ev.start_ms)
        _add(utterance.pieces, ev)
        self.speech.on_assistant_text(now)
        if utterance.said is not None:
            utterance.text_at = now                                  # the turn is amended and reported again
        if ev.start_ms is not None:
            played_at = player.ledger.played_at(utterance.segment, len(utterance.pieces) - 1)
            self._judge(parts.verifier.piece(utterance.segment, ev.text, ev.start_ms, played_at, now), now)
        self.emit(AssistantText(delta=ev.text, segment=utterance.segment))
        self._check(utterance, ev.text, False, now)

    def _utterance_of(self, ev: p.Transcript, segment: int, now: float) -> Utterance:
        """By generation where the provider names one; else the segment that the player has put the piece in."""
        if ev.generation is not None:
            for utterance in reversed(self.utterances.values()):
                if utterance.generation == ev.generation:
                    return utterance
        return self.utterances.setdefault(segment, Utterance(segment, now, ev.generation))

    def _check(self, utterance: Utterance, new: str, final: bool, now: float) -> None:
        """Show the monitors the utterance so far. Synchronous ones act before this returns."""
        parts = self.parts
        heard = parts.player.heard(utterance.segment)
        speech = Speech(text=utterance.text, new=new, heard=heard.text, segment=utterance.segment, final=final,
                        lead_ms=max(0, int(utterance.rx_ms) - heard.ms), stage=self._stage_name())
        if final:
            utterance.checked = len(utterance.text)
        self._apply(parts.oversight.on_voice_text(speech, self.view(), now), "monitor", now, utterance)
        self._pass_text(utterance)

    def _pass_text(self, utterance: Utterance | None) -> None:
        """Tell the hold how much text the monitors have let through."""
        if utterance is not None and self.parts.player.hold_armed:
            speech = Speech(utterance.text, "", "", utterance.segment, False, 0, self._stage_name())
            oversight = self.parts.oversight
            self.parts.player.pass_text(utterance.segment, oversight.passed(speech), checked=oversight.checked(speech))

    def _final_check(self, now: float) -> None:
        utterance = self.utterances.get(self.parts.player.segment)
        if utterance is not None and utterance.text and utterance.checked != len(utterance.text):
            self._check(utterance, "", True, now)

    def _work_call(self, ev: p.WorkCall, now: float) -> None:
        parts = self.parts
        parts.floor.handoff(ev.work_id, now)
        self._voiced_since_handoff = False
        if ev.kind == "tool" and ev.tool is not None:
            self._judge(parts.verifier.tool_call(ev.tool, now), now)
        elif parts.approvals.open_question is None:                  # with a question open, the bridge adopts it itself
            adopt = parts.recovery.covers(ev, now)
            if adopt is not None:
                parts.ledger.attach(adopt, ev.work_id)               # the bridge finds the id already covered
        parts.bridge.on_work_call(ev, now)

    def _acked(self, ev: p.OpAcked, now: float) -> None:
        receipts = self.parts.receipts
        receipt_id, sent = receipts.by_op(ev.op_id), self._sent.pop(ev.op_id, None)
        if receipt_id is None:
            return
        receipts.record(receipt_id, Evidence(EvidenceKind.ACKED, now))
        if sent is not None:
            sent.waiting.discard(ev.op_id)
            if not sent.waiting:                                     # the last one places the text
                self._watch(sent, now, ev.end_ms)

    def _watch(self, sent: _Sent, now: float, placed_ms: int | None) -> None:
        self._judge_playing(now, anyway=True)                        # text that is here by now is no answer to this
        for receipt_id in sent.receipts:
            receipt = self.parts.receipts.get(receipt_id)
            if not receipt.settled:
                self.parts.verifier.watch(receipt, placed_at=now, placed_ms=placed_ms, quiet_line=sent.quiet)

    def _judge(self, verdicts: Sequence[Verdict], now: float) -> None:
        """Record what the verifier found, and act on a miss that has a retry left."""
        for verdict in verdicts:
            receipt = self.parts.receipts.get(verdict.receipt_id)
            receipt._observe(opportunity=verdict.opportunity_at, confidence=verdict.confidence)
            state = self.parts.receipts.record(receipt.id, verdict.evidence)
            if verdict.evidence.kind is EvidenceKind.VIOLATION and isinstance(receipt.directive, StageNote):
                self._stage_ignored(receipt.directive, verdict.evidence.text)
            if state in (ReceiptState.FAILED, ReceiptState.CUT_OFF) and not receipt.settled:
                self.parts.receipts.retry(receipt.id, now)
                again = receipt.directive
                if type(again) is Tell and again.trusted:            # "if you have not already told the caller ..."
                    again = ReofferLine(wrap.reoffer_tell(self.tag, again.text), key=again.key, max_wait_s=again.max_wait_s,
                                        based_on=again.based_on, task_id=again.task_id, task_rev=again.task_rev,
                                        source=again.source)
                self.offer(receipt, now, again)

    def _stage_ignored(self, note: StageNote, evidence: str) -> None:
        """The model did not take a stage update (6.10): say so, and send it once more."""
        stage, revision = self.parts.stages.current, self.parts.stages.revision
        if stage is not None:
            self.emit(StageNotApplied(stage=stage.name, revision=revision, evidence=evidence))
            if self._stage_resent != revision:
                self._stage_resent = revision
                self.issue(note)

    # ---- from the transport, and the caller ----
    def _from_transport(self, ev: object, now: float) -> None:
        if isinstance(ev, Played):
            amended = self.parts.player.on_played(ev.head)
            if amended is not None and (utterance := self.utterances.get(amended.segment)) is not None:
                self._finish_utterance(utterance, now, interrupted=True)
        elif isinstance(ev, KeyPressed):
            self.emit(KeyPress(key=ev.key))
            if ev.key == "interrupt":
                self.speech.silence("key", now)
            else:
                self.parts.approvals.on_key(ev.key, now)
        elif isinstance(ev, TransportClosed):
            self.caller_left = True
            self.shell.leave("caller_left" if ev.reason == "caller_left" else f"transport_{ev.reason}")

    def _caller_voice(self, speaking: bool, last_voiced_at: float | None, now: float) -> None:
        self.parts.floor.caller_voice(speaking, now, newest_segment=self.parts.player.segment)
        self.speech.on_caller_voice(speaking, now)
        self.call.on_caller_voice(speaking, now)
        if speaking:
            self._voice_began, self._voice_used, self._voiced_since_handoff = now, False, True
            self._ended = None
            if self._reply is not None:
                self._time_reply(cut_in=True)
            self._added_hold_ms = 0.0                                # what was added so far belongs to an earlier reply
        else:
            self._last_voiced = last_voiced_at if last_voiced_at is not None else now
            self._unclocked = None                                   # nothing has been said to these words yet
            if self._reply_from is not None:
                self._reply_from = self._last_voiced

    def _caller_text(self, ev: p.Transcript, now: float) -> None:
        parts = self.parts
        text = words.strip_tag(ev.text, self.tag)
        if not text.strip():
            return
        parts.player.on_transcript(ev, now)                          # words over the voice lower what is sure to be heard
        started = now
        if self._voice_began is not None and not self._voice_used:
            started, self._voice_used = self._voice_began, True      # the sound came before its transcript
        if self._utterance is None:
            ended, self._ended = self._ended, None
            if ended is None or now - ended.ended_at >= parts.row.behaviour.transcript_tail_s.value:
                self._caller_number += 1
                ended = CallerWords(started, self._caller_number)
            self._utterance = ended
        if self._turn is None:
            self._turn = CallerWords(self._utterance.started_at)
        elif not self._utterance.pieces and not text[0].isspace():
            text = " " + text                                        # another utterance of the same turn
        piece = replace(ev, text=text)
        _add(self._utterance.pieces, piece)
        _add(self._turn.pieces, piece)
        self._utterance.ended_at = self._turn.ended_at = now
        so_far, started = self._utterance.text, self._utterance.started_at
        small = words.is_backchannel(so_far, self.shell.language, voice_audible=parts.player.audible)
        parts.floor.caller_text(text, small, now, newest_segment=parts.player.segment, end_ms=ev.end_ms)
        self._floor = parts.floor.state(now)                         # the monitors see the new caller_rev
        self.speech.on_caller_text(small, now)
        self.call.on_caller_text(so_far, small, now)
        if not small:
            self._heard_since_caller = False
            self._await_reply(started, now)
        partial = Speech(so_far, text, "", self._utterance.number, False, 0, self._stage_name())
        self._apply(parts.oversight.on_caller_partial(partial, self.view(), now), "monitor", now)
        if not parts.approvals.on_caller_words(text, started, now) and not small:
            parts.bridge.on_caller_words(text, started, self._voiced_since_handoff, now)
            if (task := self._answering()) is not None:
                self._fresh.add(task.id)
                parts.delivery.fresh_words(task.id, True)
        self.emit(CallerPartial(text=so_far))

    def _await_reply(self, started: float, now: float) -> None:
        """Caller words that are owed a reply: the first-word clock runs from their last voiced frame (3.1)."""
        voice = self._last_voiced
        if voice is None or voice < started:                         # still talking: moved to the last frame when it ends
            self._reply_from = now
        elif voice == self._timed_for:                               # late text of words that have had their reply
            return
        elif self._unclocked is not None:                            # the reply began before this transcript arrived
            onset, self._unclocked, self._timed_for = self._unclocked, None, voice
            self._reply, self._reply_from = (onset, (onset - voice) * 1000), None
            if now - onset >= _CUT_IN_S:
                self._time_reply(cut_in=False)
        else:
            self._reply_from = voice

    def _answering(self) -> TaskRecord | None:
        """The task whose answer the caller's new words may make stale."""
        ledger = self.parts.ledger
        return ledger.active or next((task for task in reversed(ledger.all) if task.told is Told.READY), None)

    def _utterance_ended(self, now: float, *, late: bool = False) -> None:
        parts, said = self.parts, self._utterance
        if said is not None and said.pieces:                         # else its transcript is still on the way
            self._utterance, self._ended = None, said if self._voice_began is not None else None
            final = Speech(said.text, "", "", said.number, True, 0, self._stage_name())
            self._apply(parts.oversight.on_caller_partial(final, self.view(), now), "monitor", now)
            if not parts.approvals.on_utterance_end(said.text, said.started_at, now):
                parts.bridge.on_utterance_end(said.text, said.started_at, now)
        if not late:
            parts.oversight.on_trigger("caller_turn", self.view("caller_turn"), now)
            voiced = self._last_voiced                               # in session time, like every event's `at`
            self.emit(CallerStopped(last_voiced_at=voiced - self._t0 if voiced is not None and self._t0 is not None else None))

    def _caller_settled(self, now: float) -> None:
        if self._utterance is not None:                              # words that came after the end of the sound
            self._utterance_ended(now, late=True)
        self._close_caller_turn(now)
        self.parts.recovery.on_caller_settled(self.view("caller_turn"), now)
        self.parts.results.on_caller_turn(now)
        self._words_resolved()
        self._guards_due = True

    def _close_caller_turn(self, now: float) -> None:
        if self._turn is not None:
            turn, self._turn = self._turn, None
            self._caller_turns.append(Turn("caller", turn.text, turn.started_at, turn.ended_at))
            self.emit(CallerSaid(text=turn.text, settled=True, estimated=True))
            self.call.on_caller_said(turn.text, now)

    def _words_resolved(self) -> None:
        for task_id in self._fresh:
            self.parts.delivery.fresh_words(task_id, False)
        self._fresh.clear()

    # ---- directives ----
    def _issued(self, receipt: Receipt, now: float) -> None:
        directive, route = receipt.directive, receipt.plan.route
        self._announce(receipt)
        if receipt.settled:                                          # withdrawn before its step came
            return
        if self.closing and directive.work_id is None:
            self.parts.receipts.close(receipt.id, ReceiptState.REFUSED, "EASYV2V_E408: the session has closed", now)
        elif isinstance(directive, Silence):
            self.speech.silence(f"silence:{receipt.id}", now, receipt=receipt)
        elif isinstance(directive, Correct):
            self.speech.correct(receipt, now)
        elif route is Route.CLIP:
            self.speech.say(receipt, now)
        elif route is Route.LOCAL and not isinstance(directive, StageNote):
            self.parts.receipts.close(receipt.id, ReceiptState.DELIVERED, "it is in the start prompt", now)
        else:
            if isinstance(directive, Note | Guide) and not isinstance(directive, _PASSING) and directive.lifetime != "once":
                if self.parts.store.unchanged(directive) and self._handed_over(directive):
                    self.parts.receipts.close(receipt.id, ReceiptState.DELIVERED, "unchanged", now)
                    return
                old = self.parts.store.add(directive, receipt.id)
                if old is not None and (said := self._still_said(old)) is not None:
                    self._replaced[receipt.id] = said
                self._lasting[receipt.id] = receipt
            self._outdate(receipt, now)
            self.offer(receipt, now)

    def _outdate(self, newer: Receipt, now: float) -> None:
        """A line or fact that has left already is still judged, but its older words are not sent again after the newer
        ones: not as a second try, on this connection or the next, and not as a fallback."""
        directive, receipts = newer.directive, self.parts.receipts
        if directive.key is None or type(directive) not in _RETRIED:
            return
        for old in receipts.open_receipts():
            if old is newer or type(old.directive) is not type(directive) or old.directive.key != directive.key:
                continue
            if old.attempts > 1 and old.state is ReceiptState.HELD:                # its second try is waiting
                receipts.close(old.id, ReceiptState.SUPERSEDED, f"replaced by {newer.id}, which has the same key", now)
            elif old.state is not ReceiptState.HELD:                               # a first try that waits: see offer()
                old.directive, old._requeued = replace(old.directive, retry=0, otherwise=None), True

    def _handed_over(self, directive: Directive) -> bool:
        """Has the note in force with this key reached the model? One that waits or was refused proves nothing."""
        return any(held.in_force and type(held.directive) is type(directive) and held.directive.key == directive.key
                   and held.state in _ARRIVED for held in self._lasting.values())

    def offer(self, receipt: Receipt, now: float, directive: Directive | None = None, *, at_once: bool = False) -> None:
        """Queue a directive for its moment. `at_once`: for an open gate only."""
        directive = directive or receipt.directive
        plan = replace(receipt.plan, slot=None) if at_once else receipt.plan
        item = Pending(receipt.id, directive, plan, kind_of(directive), now, self.parts.stages.revision)
        for old in self.parts.delivery.offer(item):
            self.parts.receipts.close(old, ReceiptState.SUPERSEDED, f"replaced by {receipt.id}, which has the same key", now)

    def _withdrawn(self, receipt: Receipt) -> None:
        self.parts.delivery.withdraw(receipt.id)
        self._end(receipt)

    def _still_said(self, old: Directive) -> Directive | None:
        """What the model was last told of a directive that is being replaced: it, or what it would have replaced."""
        receipt = next((held for held in self._lasting.values() if held.directive is old), None)
        if receipt is None:
            return None
        return old if self._was_said(receipt) else self._replaced.pop(receipt.id, None)

    def _was_said(self, receipt: Receipt) -> bool:
        """Is it in the model's context? Not when it never left, or when the provider rejected it."""
        return receipt.timing.sent is not None and receipt.state is not ReceiptState.REFUSED

    def _end(self, receipt: Receipt) -> None:
        """No longer in force. What never left needs no retraction, but what it was to replace is still in the context."""
        ended, before = self.parts.store.end(receipt.id), self._replaced.pop(receipt.id, None)
        due = ended if self._was_said(receipt) else before
        if due is not None:
            self._retract(due)

    def _retract(self, directive: Directive) -> None:
        self.issue(Retraction(str(getattr(directive, "text", "")), lifetime="once", trusted=directive.trusted,
                              source="runtime"))

    def _write(self, release: Release, floor: FloorState, now: float) -> None:
        """Check the leases of a release once more (6.2), lower it and put it on the wire."""
        receipts, delivery = self.parts.receipts, self.parts.delivery
        live: list[Pending] = []
        for item in release.items:
            if receipts.get(item.receipt_id).settled:
                continue
            stale = self._stale(item, floor)
            if stale is None:
                live.append(item)
            else:
                receipts.close(item.receipt_id, *stale, now)
        if not live:
            return
        if release.forced:
            for item in live:
                receipts.get(item.receipt_id).forced = True
        plan, first = live[-1].plan, live[0]
        ops = [] if plan.route is Route.CLIP else planner.lower(live, plan, self.parts.row, self._situation(live, now),
                                                                self.shell.ids)
        self.journal("delivery", {
            "kind": str(live[-1].kind), "floor": str(floor.floor), "waited_ms": (now - first.issued_at) * 1000,
            "waited_for": release.waited_for, "forced": release.forced, "receipts": [item.receipt_id for item in live],
            "ops": [op.op_id for op in ops]}, cause=live[-1].receipt_id)
        if plan.route is Route.CLIP:
            self.speech.play(receipts.get(live[-1].receipt_id), now, forced=release.forced)
            return
        if not ops:                                                  # a stage note on a model that takes no text
            for item in live:
                receipts.close(item.receipt_id, ReceiptState.DELIVERED, plan.degraded or "done in our own code", now)
            return
        ids = [op.op_id for op in ops]
        for item in live:
            receipts.bind_ops(item.receipt_id, ids)
        unsent = [op for op in ops if not self._submit(op)]
        if len(unsent) == len(ops) and not self.link.up:             # the link died in this very step
            for item in live:
                delivery.offer(item)
            return
        for item in live:
            receipts.record(item.receipt_id, Evidence(EvidenceKind.WRITTEN, now))
            if unsent:
                receipts.record(item.receipt_id, Evidence(EvidenceKind.REJECTED, now, "this model cannot take the message"))
            elif item.kind in _SPOKEN and not (item.kind is Kind.ANSWER and item.directive.work_id is not None):
                self.parts.floor.speech_requested(now)
        if unsent:
            return
        if any(isinstance(op, p.ReplaceInstructions) for op in ops):
            delivery.replaced(now)
        sent = _Sent(tuple(item.receipt_id for item in live), {op.op_id for op in ops if self._is_acked(op)},
                     floor.floor is Floor.QUIET)
        self._sent.update(dict.fromkeys(sent.waiting, sent))
        self._watch(sent, now, None)                                 # the last ack, if there is one, moves the placement

    def _stale(self, item: Pending, floor: FloorState) -> tuple[ReceiptState, str] | None:
        directive, parts = item.directive, self.parts
        if directive.lifetime == "stage" and item.stage_rev != parts.stages.revision:
            return ReceiptState.SUPERSEDED, "the conversation has moved to another stage"
        if directive.task_id is not None and directive.task_rev is not None and (
                not parts.ledger.is_current(directive.task_id, directive.task_rev)):
            return ReceiptState.SUPERSEDED, f"task {directive.task_id} was revised after this was written"
        if item.kind in _SPOKEN and directive.based_on is not None and directive.based_on != floor.caller_rev:
            return ReceiptState.CANCELLED, "the caller has spoken since this was decided"
        if self.closing and directive.work_id is None:
            return ReceiptState.CANCELLED, "session ended"
        return None

    def _situation(self, items: Sequence[Pending], now: float) -> planner.Situation:
        desired = self.desired()
        full = any(item.plan.route is Route.REPLACE for item in items)
        return planner.Situation(
            now=now, conn=self.conn, tag=self.tag, stage=desired.stage, stage_rev=desired.stage_rev,
            instructions=compose(desired, self.parts.row, tag=self.tag, has_agent=self.shell.has_agent, greeting=None)
            if full else "", tools=desired.tools)

    def _is_acked(self, op: ModelOp) -> bool:
        caps = self.parts.row.capabilities
        channel = {p.AppendRule: caps.append_rule, p.AppendFact: caps.append_fact, p.RequestSpeech: caps.request_speech,
                   p.ReplaceInstructions: caps.replace_instructions, p.ReplaceTools: caps.replace_tools,
                   p.AnswerWork: caps.request_speech, p.AnswerWorkBatch: caps.request_speech}.get(type(op))
        return channel is not None and channel.acked

    # ---- receipts, back to who asked ----
    def _receipt_changed(self, receipt: Receipt) -> None:
        self._changed[receipt.id] = receipt
        self._wake()

    def _announce(self, receipt: Receipt) -> None:
        if receipt.id not in self._announced:
            self._announced.add(receipt.id)
            self.emit(DirectiveIssued(record=receipt.record(), cause=receipt.id))

    def _route_changes(self, now: float) -> None:
        while self._changed:
            changed, self._changed = self._changed, {}
            for receipt in changed.values():
                self._announce(receipt)
                self.emit(DirectiveState(record=receipt.record(), cause=receipt.id))
                if receipt.state is ReceiptState.REFUSED:            # the provider rejected it: it is not in force
                    self._end(receipt)
                if receipt.settled:
                    self.parts.delivery.withdraw(receipt.id)
                    self.parts.verifier.cancel(receipt.id)
                    if (owner := self._writes_blocked.pop(receipt.id, None)) is not None:
                        self.parts.gateway.unblock_writes(owner)
                kind, directive = kind_of(receipt.directive), receipt.directive
                if kind is Kind.QUESTION:
                    self.parts.approvals.on_receipt(receipt, self._heard_at(receipt), now)
                elif kind in (Kind.ANSWER, Kind.STATUS) or (directive.task_id is not None and kind in (Kind.TELL, Kind.SAY)):
                    self.parts.results.on_receipt(receipt, now)
                self.speech.on_receipt(receipt, now)
                self.call.on_receipt(receipt, now)

    def _heard_at(self, receipt: Receipt) -> float | None:
        """When the transcript piece that completed the match was played: not when its text arrived."""
        found = next((item for item in reversed(receipt.evidence) if item.kind is EvidenceKind.MATCH_HEARD), None)
        if found is None:
            return None
        if receipt.directive.expect is not None:
            for utterance in reversed(self.utterances.values()):
                for index in range(len(utterance.pieces)):
                    if receipt.directive.expect.match("".join(utterance.pieces[:index + 1])):
                        at = self.parts.player.ledger.played_at(utterance.segment, index)
                        return at if at is not None else found.at
        return found.at

    # ---- decisions of directors and monitors ----
    def _apply(self, actions: Sequence[Block | Action | StopHeard], source: str, now: float,
               utterance: Utterance | None = None) -> None:
        for action in actions:
            if isinstance(action, StopHeard):
                said = self._utterance or self._ended
                if said is None or not said.stopped:                 # once per utterance, however many pieces it comes in
                    self.emit(StopPhrase(text=action.text))
                    self.speech.silence("stop_phrase", now)
                if said is not None:
                    said.stopped = True
                self.parts.bridge.on_stop_phrase(action.text, now)
            elif isinstance(action, Block):
                self._block(action, utterance, now)
            elif isinstance(action, GoToStage):
                self.go_to_stage(action.name, reason=action.reason, by=source)
            elif isinstance(action, StopWork):
                self.parts.bridge.stop(action.reason or source, now)
            elif isinstance(action, EndCall):
                self.call.end_call(action.after, action.reason or source, now)
            else:                                                    # a wrong argument (E101) costs only this action
                self._contain(functools.partial(self.issue, action))

    def _block(self, block: Block, utterance: Utterance | None, now: float) -> None:
        """A monitor said no: deny writes, silence the output, then put it right."""
        name = self.parts.oversight.blocked_by or "monitor"
        owner = f"monitor:{name}"
        if block.block_writes:
            self.parts.gateway.block_writes(owner, now + CORRECT_S)
        cut = self.speech.silence(owner, now, ttl_s=CORRECT_S if isinstance(block.then, Correct) else SILENCE_S)
        self.emit(MonitorTripped(monitor=name, text=utterance.text if utterance is not None else "",
                                 escaped_ms=self._escaped(utterance, now) if utterance is not None and cut is not None else 0.0))
        self.parts.oversight.tripped(name, now)
        if block.then is not None:
            receipt = self.issue(block.then)
            if block.block_writes and not receipt.settled:
                self._writes_blocked[receipt.id] = owner

    def _escaped(self, utterance: Utterance, now: float) -> float:
        """How long the caller heard what a monitor refused: the newest piece of the transcript, as far as it was played."""
        player, pieces = self.parts.player, utterance.pieces
        ms = float(player.heard(utterance.segment).ms) if utterance.text else 0.0
        if len(pieces) > 1 and self.parts.row.capabilities.transcript_times:
            before = player.ledger.played_at(utterance.segment, len(pieces) - 2)
            ms = min(ms, (now - before) * 1000) if before is not None else 0.0
        elif ms:                                                     # without times: the text keeps pace with the playback
            ms *= len(pieces[-1]) / len(utterance.text)
        return min(ms, utterance.unchecked_ms) if utterance.held and player.hold_armed else ms

    # ---- stages and facts ----
    def on_commit(self, before: Stage | None, after: Stage, revision: int, by: str) -> Receipt | None:
        """Steps 2-6 of a stage transition (6.10). StageMachine.go() has just done step 1."""
        with self._as_step() as now:
            parts = self.parts
            for receipt_id in parts.delivery.drop_stage(revision):
                parts.receipts.close(receipt_id, ReceiptState.SUPERSEDED, f"the conversation moved on to {after.name}", now)
            for unsent in [held for held in self._lasting.values()
                           if held.directive.lifetime == "stage" and held.timing.sent is None]:
                self._end(unsent)
            for ended in parts.store.end_stage(revision):
                self._retract(ended)
            if self._question_forbidden():
                parts.approvals.close_all("superseded", now)
            self.emit(StageChanged(before=before.name if before is not None else "", after=after.name, revision=revision, by=by))
            receipt = None
            if before is not None and after.fresh_session:
                self.link.begin_rebase("stage")                      # the new session's prompt carries the stage
            elif before is not None:                                 # the first stage is in the start prompt
                receipt = self.issue(StageNote(after.guidance, key="stage", lifetime="stage", expect=after.expect,
                                               source="stage"))
            for directive in after.enter:
                self.issue(replace(directive, source="stage"))
            self.consider_hold()
            self._triggers.append("stage")
            self._guards_due = True
            return receipt

    def _question_forbidden(self) -> bool:
        """Is the open question about a tool that the stage does not allow?"""
        task = self.parts.ledger.active
        if self.parts.approvals.open_question is None or task is None:
            return False
        return any(action.status in ("asked", "asking") and self.parts.stages.allows(action.tool) is not None
                   for action in task.actions)

    def facts_changed(self, keys: tuple[str, ...]) -> None:
        with self._as_step():
            self.emit(FactsChanged(keys=keys))
            self._guards_due = True
            self.consider_hold()

    def consider_hold(self) -> None:
        wanted = self.parts.oversight.hold_wanted(self.view())
        if wanted != self._hold:
            self._hold = wanted
            self.parts.player.arm_hold("monitors") if wanted else self.parts.player.disarm_hold("monitors")
            self.emit(HoldChanged(armed=wanted, by="monitors", added_ms=0.0, released_unchecked_ms=0.0,
                                  dropped_unchecked_ms=0.0))

    def recheck_guards(self) -> None:
        self._guards_due = True

    def _guards(self) -> None:
        for _ in self.shell.stages:                                  # one move may open the next exit, but never in a circle
            if not self._guards_due or self.closing:
                return
            self._guards_due = False
            name = self.parts.stages.evaluate(self.view())
            if name is None:
                return
            self.go_to_stage(name, reason="its condition became true", by="guard")

    # ---- the clock ----
    def _tick(self, now: float) -> None:
        parts, player = self.parts, self.parts.player
        ducked = player.gate.gain_db() < 0
        report = player.tick(now)
        self._count("played_ms", report.wrote_ms)
        self._count("ducked_ms", report.wrote_ms if ducked else 0)
        if report.underrun:
            self._count("underruns", 1)
            self.emit(Underrun(ms=20.0))
        for index, ms in enumerate((report.added_hold_ms, report.released_unchecked_ms, report.dropped_unchecked_ms)):
            self._hold_counts[index] += ms
        self._added_hold_ms += report.added_hold_ms
        if report.released_unchecked_ms:
            playing = next((item for item in self.utterances.values() if item.voiced and item.said is None), None)
            if playing is not None:
                playing.unchecked_ms += report.released_unchecked_ms
        if report.played_onset is not None:
            self._voice_heard(report.played_onset, now)
        self._tell_floor(now)
        if report.clip_done is not None:
            self.speech.on_clip_done(report.clip_done, now)
        if report.clip_stalled is not None:
            self.speech.on_clip_stalled(report.clip_stalled, now)
        self.speech.on_tick(now)
        self._judge_playing(now)
        self._judge(parts.verifier.tick(now), now)
        self._finish_heard(now)
        self.call.on_tick(now)
        self.link.on_tick(now)
        if self._reply is not None and now - self._reply[0] >= _CUT_IN_S:
            self._time_reply(cut_in=False)
        self._watch_silence(now)
        if now - self._second >= 1.0:
            self._second = now
            received, self._received = self._received, self.received_ms()
            self._count("in_ms", self._received - received)
            standby, self._standby_ms = self._standby_ms, float(self.link.fenced_ms)
            self._count("fenced_ms", self._standby_ms - standby)     # audio of a link that was not the session
            self.journal("audio_second", {name: round(self._counts.get(name, 0.0), 1) for name in _AUDIO_SECOND})
            self._counts.clear()
            if any(self._hold_counts):
                added, released, dropped = self._hold_counts
                self._hold_counts = [0, 0, 0]
                self.emit(HoldChanged(armed=player.hold_armed, by="monitors", added_ms=float(added),
                                      released_unchecked_ms=float(released), dropped_unchecked_ms=float(dropped)))

    def _judge_playing(self, now: float, *, anyway: bool = False) -> None:
        """Words count from the moment they were played, not from the end of their utterance."""
        for utterance in self.utterances.values():
            if utterance.played_at is not None and utterance.said is None and utterance.pieces:
                heard = self.parts.player.heard(utterance.segment)
                if anyway or len(heard.text) > utterance.shown:
                    utterance.shown = len(heard.text)
                    self._judge(self.parts.verifier.utterance(utterance.segment, heard, utterance.began, False, now), now)

    def _voice_heard(self, segment: int, now: float) -> None:
        """The first sound of an utterance has reached the caller."""
        utterance = self.utterances.setdefault(segment, Utterance(segment, now))
        utterance.played_at = now
        self._heard_since_caller = True
        self.parts.floor.voice_played(segment, now)
        self._floor = self.parts.floor.state(now)
        in_force = tuple(name for name, receipt in self._lasting.items() if receipt.in_force)
        self.emit(AssistantStarted(segment=segment, in_force=in_force))
        self._judge(self.parts.verifier.utterance(segment, self.parts.player.heard(segment), utterance.began, False, now), now)
        if self._reply_from is not None:
            self._reply, self._reply_from, self._timed_for = (now, (now - self._reply_from) * 1000), None, self._last_voiced
            if self.floor().caller_talking:
                self._time_reply(cut_in=True)
        elif self._unclocked is None and self._last_voiced is not None and not self.floor().caller_talking:
            self._unclocked = now

    def _time_reply(self, *, cut_in: bool) -> None:
        if self._reply is not None:
            first_word, self._reply = self._reply[1], None
            behaviour, caps = self.parts.row.behaviour, self.parts.row.capabilities
            self.emit(ReplyTimed(first_word_ms=None if cut_in else first_word, answer_ms=None, cut_in=cut_in,
                                 added_hold_ms=self._added_hold_ms,
                                 reserve_ms=float(behaviour.reserve_ms.value)
                                 if caps.output_timing is OutputTiming.REALTIME else 0.0))
            self._added_hold_ms = 0.0

    def _finish_heard(self, now: float) -> None:
        """Report the utterances that the caller has now heard to their end, and those whose late text has arrived."""
        player = self.parts.player
        if player.audible:
            self._quiet_from = None
        elif self._quiet_from is None:
            self._quiet_from = now
        quiet = self._quiet_from is not None and now - self._quiet_from >= _HEARD_QUIET_S - 1e-9
        newest = max((item.segment for item in self.utterances.values() if item.played_at is not None), default=-1)
        for utterance in list(self.utterances.values()):
            produced = utterance.segment < player.segment or not player.producing
            if not produced:
                continue
            if utterance.said is None and (utterance.segment < newest or quiet):
                self._finish_utterance(utterance, now, interrupted=utterance.interrupted)
            elif utterance.text_at is not None and now - utterance.text_at >= _HEARD_QUIET_S - 1e-9:
                self._finish_utterance(utterance, now, interrupted=utterance.interrupted)

    def _finish_utterance(self, utterance: Utterance, now: float, *, interrupted: bool) -> None:
        parts, first = self.parts, utterance.said is None
        heard = parts.player.heard(utterance.segment)
        utterance.text_at = None
        if heard == utterance.said:
            return
        utterance.said, utterance.interrupted = heard, interrupted
        if utterance.text and utterance.checked != len(utterance.text) and not self.closing:
            self._check(utterance, "", True, now)
        if utterance.played_at is not None or heard.text:            # these two are about what was heard
            if first:
                self.emit(AssistantStopped(segment=utterance.segment))
            self.emit(AssistantSaid(text=heard.text.strip(), unheard=heard.unheard.strip(), interrupted=interrupted,
                                    confidence=str(heard.confidence), segment=utterance.segment, estimated=True))
        self._judge(parts.verifier.utterance(utterance.segment, heard, utterance.began, True, now), now)
        text = heard.text or utterance.text
        if text:
            told = utterance.judged                                  # late text comes back here: one claim is one event
            if words.claim_phrase(told, self.shell.language) or words.promise_phrase(told, self.shell.language):
                text = text[len(told):]
            utterance.judged = max(told, heard.text, key=len)
            began = utterance.played_at if utterance.played_at is not None else utterance.began
            parts.recovery.on_voice_utterance(text, bool(heard.text), began)         # a promise answers the words before it
            self.call.on_assistant_said(heard.text, now)
        if first:
            self._triggers.append("assistant_turn")
            self._guards_due = True

    def on_cut(self, cut: Cut, now: float) -> None:
        """The player cut the output: that utterance is over for the caller."""
        self._count("flushed_ms", cut.discarded_ms)
        self.interrupted(cut.segment, now)

    def interrupted(self, segment: int, now: float) -> None:
        utterance = self.utterances.get(segment)
        if utterance is not None and utterance.said is None:
            self._finish_utterance(utterance, now, interrupted=True)
        self._tell_floor(now)

    def _watch_silence(self, now: float) -> None:
        floor, on = self.floor(), self._silent_on
        if not floor.voice_audible and not floor.caller_talking:
            if self._silent_from is None:
                self._silent_from = now
                on.update(agent=False, voice=False)
            on["agent"] |= floor.work_open                           # by the time it ends, the work usually has too
            on["voice"] |= floor.turn == "undecided" or (floor.turn == "committed" and not self._heard_since_caller)
            on["explained"] = self._heard_since_caller
        elif self._silent_from is not None:
            seconds, self._silent_from = now - self._silent_from, None
            if seconds >= _DEAD_AIR_S:
                self.emit(DeadAir(seconds=seconds, waiting_on=next((who for who in ("agent", "voice") if on[who]), "caller"),
                                  explained=on["agent"] and on["explained"]))

    # ---- after every input (6.1) ----
    def _after(self, now: float) -> None:
        if self._t0 is None:
            return
        parts = self.parts
        self._tell_floor(now)
        floor = self._read_floor(now)                                                                      # 1
        parts.gateway.on_floor(floor, now)                                                                 # 2
        parts.results.on_floor(floor, now)
        if parts.floor.utterance_ended(now):                                                               # 3
            self._utterance_ended(now)
        if parts.floor.caller_settled(now):                                                                # 4
            self._caller_settled(now)
            self.consider_hold()
        if parts.floor.exchange_settled(now):                                                              # 5
            parts.recovery.on_exchange_settled(self.view("caller_turn"), now)
            self._guards_due = True
            self.consider_hold()
            if self._reply is None:
                self._added_hold_ms = 0.0
        if self._fresh and floor.turn == "committed" and not floor.model_speaking:    # its onset alone resolves nothing
            self._words_resolved()
        self._guards()
        while self._triggers:
            trigger = self._triggers.pop(0)
            parts.oversight.on_trigger(trigger, self.view(trigger), now)
        self._route_changes(now)                                                                           # 6
        for receipt_id in parts.delivery.expired(now):                                                     # 7
            parts.receipts.close(receipt_id, ReceiptState.EXPIRED, "no good moment came in time", now)
        if self.link.up:                                             # with no link everything stays held
            self._tell_floor(now)
            floor = self._read_floor(now)
            due = parts.delivery.due(floor, now)                                                           # 8
            for release in sorted(due, key=lambda release: release.items[-1].plan.route is not Route.CLIP):
                if release.items[-1].plan.route is not Route.CLIP:
                    self._send_ops()
                self._write(release, floor, now)
        self._route_changes(now)
        self._send_ops()
        self._tell_floor(now)

    def _send_ops(self) -> None:
        """Playback is done with in this step: from here on the wire is open."""
        self._wire_open = True
        ops, self._ops = self._ops, []
        for op in ops:
            self._submit(op)

    def _tell_floor(self, now: float) -> None:
        """The facts of the player and the ledger that the floor depends on, whenever they have changed."""
        parts, player = self.parts, self.parts.player
        facts = {"voice": (player.audible, player.speaking), "gate": player.gate.state(), "work": parts.ledger.active is not None}
        if facts == self._known:
            return
        known, self._known = self._known, facts
        if facts["voice"] != known.get("voice"):
            parts.floor.voice_edge(player.audible, player.speaking, now)
        if facts["gate"] != known.get("gate"):
            parts.floor.gate(player.gate.state(), now)
        if facts["work"] != known.get("work"):
            parts.floor.work(parts.ledger.active is not None, now)
        self._floor = parts.floor.state(now)

    def _read_floor(self, now: float) -> FloorState:
        before, self._floor = self._floor, self.parts.floor.state(now)
        floor = self._floor
        if before is None or before.floor is not floor.floor or before.turn != floor.turn or before.gate != floor.gate:
            self.journal("floor", {"floor": str(floor.floor), "turn": floor.turn, "gate": floor.gate,
                                   "ack_owed": floor.ack_owed, "speech_owed": floor.speech_owed})
        if floor.caller_talking and not self._caller_talking:
            self.emit(CallerStarted())
        self._caller_talking = floor.caller_talking
        return floor

    def flush(self) -> None:
        """Publish what the step produced: journal first, so that every event knows its line."""
        if self._t0 is None:
            return
        at = self._at - self._t0
        while self._out:
            out, self._out = self._out, []
            for item in out:
                if isinstance(item, tuple):
                    self.shell.write(*item)
                    continue
                own = {name.name: getattr(item, name.name) for name in dataclasses.fields(item) if name.name not in _BASE}
                seq = self.shell.write(journal_name(item), own, item.cause)
                self.shell.publish(replace(item, session_id=self.shell.session_id, seq=seq, at=at))

    # ---- small things ----
    def _task_failed(self, name: str, failure: BaseException) -> None:
        self.emit(Problem(code="task_failed", message=f"{name}: {type(failure).__name__}: {failure}", fatal=False))

    def _stage_name(self) -> str | None:
        stage = self.parts.stages.current
        return stage.name if stage is not None else None

    def _count(self, name: str, amount: float) -> None:
        self._counts[name] = self._counts.get(name, 0.0) + amount


_ENDED = frozenset({TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.STOPPED, TaskStatus.NOISE})
_AUDIO_SECOND = ("in_ms", "rx_ms", "played_ms", "ducked_ms", "fenced_ms", "flushed_ms", "underruns", "loop_lag_ms")
_BASE = frozenset(item.name for item in dataclasses.fields(Event))


def _add(pieces: list[str], ev: p.Transcript) -> None:
    if ev.replace_tail and pieces:
        pieces[-1] = ev.text
    else:
        pieces.append(ev.text)


class _Handle:
    """CallHandle: what current_call() returns. Safe on any thread."""
    def __init__(self, core: Core, tool_call: ToolCall | None) -> None:
        self._core, self._tool_call = core, tool_call

    @property
    def session_id(self) -> str:
        return self._core.shell.session_id

    @property
    def conversation_id(self) -> str:
        return self._core.shell.conversation_id

    @property
    def caller_id(self) -> str | None:
        return self._core.shell.caller_id

    @property
    def view(self) -> ConversationView:
        if self._core.on_loop:
            return self._core.view()
        found = self._core.on_the_loop(self._core.view, None)
        if found is None:
            raise error("E408", message="the session did not answer: it has closed, or its loop is blocked",
                        fix="read the view while the call is live")
        return found

    @property
    def facts(self) -> Facts:
        return self._core.shell.facts

    @property
    def steer(self) -> Steering:
        return self._core.parts.steering

    @property
    def tool_call(self) -> ToolCall | None:
        return self._tool_call

    @property
    def deps(self) -> Any:
        return self._core.shell.deps

    def go_to_stage(self, name: str, *, reason: str = "") -> StageDecision:
        return self._core.go_to_stage(name, reason=reason, by="tool" if self._tool_call is not None else "app")

    def end_call(self, *, after: Clip | str | None = None, reason: str = "") -> None:
        self._core.end_call(after=after, reason=reason)
