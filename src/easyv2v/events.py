"""Public events. The journal name of an event is its class name in snake_case."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from easyv2v.brains.protocol import BrainInfo
    from easyv2v.steering.receipts import ReceiptRecord
    from easyv2v.tools import ToolCall
    from easyv2v.types import TaskRecord


@dataclass(frozen=True, slots=True, kw_only=True)
class Event:
    """Base of every public event. Subclasses are frozen dataclasses whose fields are listed in the table below."""
    session_id: str = ""
    seq: int = 0                       # equals the journal line number
    at: float = 0.0                    # seconds since session start, loop clock
    cause: str | None = None           # a receipt, task or tool id
    estimated: bool = False            # True on anything inferred; turn events always

# ---- Session -------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class SessionStarted(Event):
    model: str; transport: str; profile: str; patience: str; conversation_id: str; row_digest: str
    agent: BrainInfo | None; notes: tuple[str, ...]
@dataclass(frozen=True, slots=True, kw_only=True)
class SessionEnded(Event):
    reason: str; duration_s: float
@dataclass(frozen=True, slots=True, kw_only=True)
class LinkLost(Event):
    reason: str; attempt: int
@dataclass(frozen=True, slots=True, kw_only=True)
class LinkRestored(Event):
    how: Literal["resume", "reseed", "rollover", "rebase"]; gap_ms: float
@dataclass(frozen=True, slots=True, kw_only=True)
class ContextReasserted(Event):
    reason: str

# ---- Caller --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class CallerStarted(Event):
    pass
@dataclass(frozen=True, slots=True, kw_only=True)
class CallerStopped(Event):
    last_voiced_at: float | None = None         # None: no local VAD on this transport
@dataclass(frozen=True, slots=True, kw_only=True)
class CallerPartial(Event):
    text: str
@dataclass(frozen=True, slots=True, kw_only=True)
class CallerSaid(Event):
    text: str; settled: bool
@dataclass(frozen=True, slots=True, kw_only=True)
class KeyPress(Event):
    key: str
@dataclass(frozen=True, slots=True, kw_only=True)
class StopPhrase(Event):
    text: str

# ---- Assistant -----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class AssistantStarted(Event):
    segment: int; in_force: tuple[str, ...]
@dataclass(frozen=True, slots=True, kw_only=True)
class AssistantText(Event):
    delta: str; segment: int
@dataclass(frozen=True, slots=True, kw_only=True)
class AssistantStopped(Event):
    segment: int
@dataclass(frozen=True, slots=True, kw_only=True)
class AssistantSaid(Event):
    text: str; unheard: str; interrupted: bool; confidence: str; segment: int
@dataclass(frozen=True, slots=True, kw_only=True)
class ClipPlayed(Event):
    clip_id: str; fraction: float; confirmed: bool
@dataclass(frozen=True, slots=True, kw_only=True)
class ClipReplayed(Event):
    clip_id: str; attempt: int
@dataclass(frozen=True, slots=True, kw_only=True)
class GreetingMissed(Event):
    attempts: int

# ---- Playback ------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class BargeIn(Event):
    phase: Literal["ducked", "committed", "dismissed"]; heard: str
@dataclass(frozen=True, slots=True, kw_only=True)
class OutputClosed(Event):
    owner: str; heard: str
@dataclass(frozen=True, slots=True, kw_only=True)
class OutputReopened(Event):
    owner: str
@dataclass(frozen=True, slots=True, kw_only=True)
class SpeechResumed(Event):
    lost_text: str
@dataclass(frozen=True, slots=True, kw_only=True)
class HoldChanged(Event):
    armed: bool; by: str; added_ms: float; released_unchecked_ms: float; dropped_unchecked_ms: float
@dataclass(frozen=True, slots=True, kw_only=True)
class Underrun(Event):
    ms: float

# ---- Steering ------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class DirectiveIssued(Event):
    record: ReceiptRecord
@dataclass(frozen=True, slots=True, kw_only=True)
class DirectiveState(Event):
    record: ReceiptRecord
@dataclass(frozen=True, slots=True, kw_only=True)
class SteerDropped(Event):
    verb: str; reason: str
@dataclass(frozen=True, slots=True, kw_only=True)
class NoteSpoken(Event):
    receipt_id: str

# ---- Stages --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class StageChanged(Event):
    before: str                                 # "" on the first entry
    after: str; revision: int; by: str
@dataclass(frozen=True, slots=True, kw_only=True)
class StageRefused(Event):
    stage: str; to: str; reason: str
@dataclass(frozen=True, slots=True, kw_only=True)
class StageNotApplied(Event):
    stage: str; revision: int; evidence: str
@dataclass(frozen=True, slots=True, kw_only=True)
class FactsChanged(Event):
    keys: tuple[str, ...]

# ---- Tasks ---------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class TaskChanged(Event):
    task: TaskRecord; why: str
@dataclass(frozen=True, slots=True, kw_only=True)
class TaskProgress(Event):
    task_id: str; text: str
@dataclass(frozen=True, slots=True, kw_only=True)
class AnswerTold(Event):
    task_id: str
    told: str                                   # Told value
    offers: int
    answer_ms: float | None = None              # None: not heard
@dataclass(frozen=True, slots=True, kw_only=True)
class HandoffRecovered(Event):
    task_id: str; rule: str
@dataclass(frozen=True, slots=True, kw_only=True)
class HandoffAdopted(Event):
    task_id: str; provider_id: str
@dataclass(frozen=True, slots=True, kw_only=True)
class HandoffIgnored(Event):
    provider_id: str; why: str
@dataclass(frozen=True, slots=True, kw_only=True)
class StaleResultDropped(Event):
    task_id: str; revision: int
@dataclass(frozen=True, slots=True, kw_only=True)
class StatusAsked(Event):
    task_id: str

# ---- Tools ---------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class ToolRequested(Event):
    call: ToolCall
@dataclass(frozen=True, slots=True, kw_only=True)
class ToolDenied(Event):
    call_id: str; name: str; reason: str
    rule: Literal["closing", "stale", "model", "stage", "arguments", "gate", "confirm", "timeout"]
@dataclass(frozen=True, slots=True, kw_only=True)
class ToolWaiting(Event):
    call_id: str; name: str; for_: str
@dataclass(frozen=True, slots=True, kw_only=True)
class ToolFinished(Event):
    call_id: str; name: str; ok: bool; ms: float; replayed: bool
@dataclass(frozen=True, slots=True, kw_only=True)
class QuestionAsked(Event):
    task_id: str; text: str
@dataclass(frozen=True, slots=True, kw_only=True)
class QuestionAnswered(Event):
    task_id: str; kind: str; words: str

# ---- Oversight -----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class DirectorActed(Event):
    director: str; actions: tuple[str, ...]
@dataclass(frozen=True, slots=True, kw_only=True)
class MonitorTripped(Event):
    monitor: str; text: str; escaped_ms: float
@dataclass(frozen=True, slots=True, kw_only=True)
class SpeechUntranscribed(Event):
    ms: float; action: str
@dataclass(frozen=True, slots=True, kw_only=True)
class ClaimUnbacked(Event):
    text: str
@dataclass(frozen=True, slots=True, kw_only=True)
class PromiseUnbacked(Event):
    text: str

# ---- Metrics and health --------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class ReplyTimed(Event):
    first_word_ms: float | None = None          # None: excluded (a cut-in) or no reply was heard
    answer_ms: float | None = None              # None: no task answered in this turn
    added_hold_ms: float; reserve_ms: float; cut_in: bool
@dataclass(frozen=True, slots=True, kw_only=True)
class DeadAir(Event):
    seconds: float; waiting_on: str; explained: bool
@dataclass(frozen=True, slots=True, kw_only=True)
class ModelStuck(Event):
    reason: str
@dataclass(frozen=True, slots=True, kw_only=True)
class ProviderNotice(Event):
    code: str | None                            # None: the provider sent none
    message: str
@dataclass(frozen=True, slots=True, kw_only=True)
class AudioGap(Event):
    ms: float
@dataclass(frozen=True, slots=True, kw_only=True)
class ConsumerLagged(Event):
    dropped: int
@dataclass(frozen=True, slots=True, kw_only=True)
class Problem(Event):
    code: str; message: str; fatal: bool


def journal_name(event: type[Event] | Event) -> str:
    """The journal name of an event: its class name in snake_case."""
    cls = event if isinstance(event, type) else type(event)
    return re.sub(r"(?<!^)(?=[A-Z])", "_", cls.__name__).lower()

EVENTS: Mapping[str, type[Event]] = {journal_name(cls): cls for cls in (
    SessionStarted, SessionEnded, LinkLost, LinkRestored, ContextReasserted, CallerStarted, CallerStopped,
    CallerPartial, CallerSaid, KeyPress, StopPhrase, AssistantStarted, AssistantText, AssistantStopped,
    AssistantSaid, ClipPlayed, ClipReplayed, GreetingMissed, BargeIn, OutputClosed, OutputReopened, SpeechResumed,
    HoldChanged, Underrun, DirectiveIssued, DirectiveState, SteerDropped, NoteSpoken, StageChanged, StageRefused,
    StageNotApplied, FactsChanged, TaskChanged, TaskProgress, AnswerTold, HandoffRecovered, HandoffAdopted,
    HandoffIgnored, StaleResultDropped, StatusAsked, ToolRequested, ToolDenied, ToolWaiting, ToolFinished,
    QuestionAsked, QuestionAnswered, DirectorActed, MonitorTripped, SpeechUntranscribed, ClaimUnbacked,
    PromiseUnbacked, ReplyTimed, DeadAir, ModelStuck, ProviderNotice, AudioGap, ConsumerLagged, Problem,
)}
