"""The contract between the synchronous core and the components."""

from __future__ import annotations

from collections.abc import Coroutine, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.brains.protocol import BrainEvent
    from easyv2v.bridge.approvals import Approvals
    from easyv2v.bridge.bridge import Bridge
    from easyv2v.bridge.gateway import Gateway
    from easyv2v.bridge.ledger import TaskLedger
    from easyv2v.bridge.recovery import Recovery
    from easyv2v.bridge.results import Results
    from easyv2v.events import Event
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import ModelEvent, ModelOp
    from easyv2v.oversight import Oversight
    from easyv2v.playback.player import Player
    from easyv2v.profiles import Profile
    from easyv2v.steering.api import Steering
    from easyv2v.steering.delivery import Delivery
    from easyv2v.steering.directives import Directive
    from easyv2v.steering.floor import FloorTracker
    from easyv2v.steering.receipts import Receipt, ReceiptBook
    from easyv2v.steering.stages import StageMachine
    from easyv2v.steering.store import DirectiveStore
    from easyv2v.steering.verify import Verifier
    from easyv2v.tools import ToolCall
    from easyv2v.transports.protocol import TransportEvent
    from easyv2v.types import FloorState
    from easyv2v.view import CallHandle, ConversationView


@dataclass(frozen=True, slots=True, kw_only=True)
class Input:
    """Anything that can change session state. The poster stamps `at`; components never read a clock."""
    at: float


@dataclass(frozen=True, slots=True, kw_only=True)
class FromModel(Input):
    event: ModelEvent; conn: int


@dataclass(frozen=True, slots=True, kw_only=True)
class FromTransport(Input):
    event: TransportEvent


@dataclass(frozen=True, slots=True, kw_only=True)
class Tick(Input):
    """Every 20 ms from the pump task."""


@dataclass(frozen=True, slots=True, kw_only=True)
class CallerVoice(Input):
    speaking: bool                                  # local VAD edge
    last_voiced_at: float | None = None             # for the first-word clock


@dataclass(frozen=True, slots=True, kw_only=True)
class Issued(Input):
    receipt_id: str                                 # the directive is on the receipt


@dataclass(frozen=True, slots=True, kw_only=True)
class BrainUpdate(Input):
    task_id: str; revision: int
    update: BrainEvent | BaseException | None       # None: the run has ended after a cancel


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolDone(Input):
    task_id: str; call_id: str; ok: bool            # a shielded write ended (5.7)


@dataclass(frozen=True, slots=True, kw_only=True)
class ReviewDone(Input):
    director: str; based_on: int; stage_rev: int; result: object


@dataclass(frozen=True, slots=True, kw_only=True)
class MonitorVerdict(Input):
    monitor: str; segment: int; result: object


@dataclass(frozen=True, slots=True, kw_only=True)
class TimerFired(Input):
    name: str; token: int                           # a re-armed timer has a new token; old ones are ignored


@dataclass(frozen=True, slots=True, kw_only=True)
class LinkChanged(Input):
    conn: int; up: bool; reason: str = ""; resumed: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class AppCommand(Input):
    """A request from app code. `go_to_stage`, `facts_changed` and `adopt_receipt` exist only for calls made off the
    loop's thread (5.5); on the loop the same things are plain synchronous calls."""
    name: Literal["start_task", "stop_task", "end_call", "resume_gate", "go_to_stage", "facts_changed",
                  "adopt_receipt", "mute"]
    args: Mapping[str, Any] = field(default_factory=dict)


class Runtime(Protocol):
    """What components may ask of the session shell. Every method is synchronous."""
    @property
    def now(self) -> float: ...                     # the `at` of the input being handled
    @property
    def conn(self) -> int: ...
    @property
    def tag(self) -> str: ...
    def new_id(self, prefix: str) -> str: ...       # deterministic counters: "r7", "t3", "op_31"
    def submit(self, op: ModelOp) -> bool: ...      # to the current link; False (and journaled) when no link is up.
                                                    # True means accepted: inside a step it is written when the step's
                                                    # playback effects are done
    def emit(self, event: Event) -> None: ...       # buffered; published after the current step
    def journal(self, name: str, data: Mapping[str, Any], *, cause: str | None = None) -> None: ...
    def arm(self, name: str, delay_s: float) -> None: ...      # (re)arm a named timer -> TimerFired
    def disarm(self, name: str) -> None: ...
    def spawn(self, name: str, coro: Coroutine[Any, Any, object]) -> None: ...   # owned task; its failure is contained
    def cancel(self, name: str) -> None: ...
    def post(self, item: Input) -> None: ...        # enqueue another input (handled after the current one); thread-safe
    def view(self, trigger: str = "manual") -> ConversationView: ...
    def floor(self) -> FloorState: ...              # the floor as of the input being handled
    def call_handle(self, tool_call: ToolCall | None = None) -> CallHandle: ...   # what bind_call() is given (5.6)
    def issue(self, directive: Directive) -> Receipt: ...      # the same path as session.steer.issue
    def play_clip(self, clip: Clip, owner: str) -> Receipt: ...     # issues Say(clip) for a component (the waiting clip)
    @property
    def has_speaker(self) -> bool: ...
    async def speak(self, text: str) -> Clip: ...   # the configured speaker=; raises EASYV2V_E404 without one
    @property
    def on_loop(self) -> bool: ...                  # is the caller on the session loop's thread?


@dataclass(slots=True)
class Parts:
    """The components of one session, built by session/session.py in the order given in 5.9."""
    row: ModelRow
    profile: Profile
    player: Player
    floor: FloorTracker
    delivery: Delivery
    receipts: ReceiptBook
    verifier: Verifier
    store: DirectiveStore
    steering: Steering
    stages: StageMachine
    ledger: TaskLedger
    gateway: Gateway
    bridge: Bridge
    results: Results
    recovery: Recovery
    approvals: Approvals
    oversight: Oversight
