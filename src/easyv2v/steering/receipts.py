"""Receipts: what is known about each directive, and the evidence for it."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from easyv2v.types import Confidence

if TYPE_CHECKING:
    from easyv2v.models.capabilities import Slot
    from easyv2v.session.ports import Runtime
    from easyv2v.steering.directives import Directive, Kind
    from easyv2v.transports.protocol import Precision
    from easyv2v.types import Grade, LatencyCost, Strength


class ReceiptState(StrEnum):
    # in progress
    HELD = "held"                  # waiting here for a moment; nothing written
    SENT = "sent"                  # written to the socket; the provider has not confirmed it
    ACKED = "acked"                # the provider placed it on the model's timeline. NOT applied, NOT spoken
    PLAYING = "playing"            # a clip is being played
    # terminal: proven
    ENFORCED = "enforced"          # our code or our player did it, and our ledger shows it
    OBSERVED = "observed"          # the check matched words the caller heard. For tell and say: "spoken and heard"
    # terminal: not proven
    DELIVERED = "delivered"        # handed over; compliance neither claimed nor known
    FAILED = "failed"              # the check missed or was violated, on a healthy evidence channel
    CUT_OFF = "cut_off"            # the model said it, but the audio was cut before the caller heard it
    INCONCLUSIVE = "inconclusive"  # the evidence channel was impaired, so we cannot say
    LOST = "lost"                  # the connection died and we cannot tell whether it was received
    # terminal: never took effect
    SUPERSEDED = "superseded"      # replaced by a newer directive with its key, or by a newer task revision
    EXPIRED = "expired"            # no moment came in time, or its lifetime ended first
    CANCELLED = "cancelled"        # withdrawn, stale, the session ended, or the caller interrupted a clip
    REFUSED = "refused"            # unsupported here, too weak for min_strength, invalid, or rejected by the provider


class EvidenceKind(StrEnum):
    WRITTEN = "written"                  # bytes left our process
    ACKED = "acked"                      # provider ack
    REJECTED = "rejected"                # provider error tied to this op
    MATCH_HEARD = "match_heard"          # transcript match on words our ledger marks as played
    MATCH_UNHEARD = "match_unheard"      # transcript match, but that audio was fenced or flushed
    VIOLATION = "violation"              # a must_not matched words the caller heard
    WINDOW_CLOSED = "window_closed"      # the window ended with no match
    CHANNEL_GAP = "channel_gap"          # audio without transcript, missing frames, or a reconnect in the window
    PLAYED = "played"                    # a clip played to its end
    SILENCED = "silenced"                # the player confirmed the cut at a sample position
    LINK_LOST = "link_lost"              # the connection closed with this op unsettled
    SPOKE = "spoke"                      # the assistant started talking within 3 s of a note on a quiet line


@dataclass(frozen=True, slots=True)
class Evidence:
    kind: EvidenceKind
    at: float
    text: str = ""                                  # the words that matched or violated
    precision: Precision | Literal["n/a"] = "n/a"
    confidence: Confidence = Confidence.HIGH
    already_true: bool = False


@dataclass(frozen=True, slots=True)
class SteerTiming:
    issued: float
    sent: float | None = None
    acked: float | None = None
    opportunity: float | None = None   # first PLAYED audio of the first utterance that began after placement
    effect: float | None = None        # first PLAYED audio carrying the matched words, or the moment of enforcement
    confidence: Confidence = Confidence.HIGH   # LOW: `effect` was interpolated (no transcript times on this row)
    @property
    def held_ms(self) -> float | None:
        # sent - issued: what the delivery engine cost
        raise NotImplementedError("WP2")

    @property
    def steer_latency_ms(self) -> float | None:
        # effect - issued; None unless OBSERVED or ENFORCED
        raise NotImplementedError("WP2")

    @property
    def opportunity_ms(self) -> float | None:
        # opportunity - issued; NOT compliance
        raise NotImplementedError("WP2")


class Route(StrEnum):
    FACT = "fact"                        # AppendFact
    RULE = "rule"                        # AppendRule
    SPEECH = "speech"                    # RequestSpeech
    FACT_THEN_RULE = "fact_then_rule"    # untrusted speech where unprompted speech needs the rule channel (a table value)
    WORK_ANSWER = "work_answer"          # AnswerWork on an open provider id
    REPLACE = "replace"                  # ReplaceInstructions, plus a one-line note
    OPEN_CALL = "open_call"              # rides on the next AnswerWork (duplex)
    CLIP = "clip"                        # local audio through the EXCLUSIVE gate
    LOCAL = "local"                      # our player or our code only
    REFUSED = "refused"


@dataclass(frozen=True, slots=True)
class Plan:
    """How a directive will be carried out here and now. Pure function of (directive, row, profile, context)."""
    route: Route
    strength: Strength
    latency: LatencyCost
    slot: Slot | None = None            # None = leaves at once
    pre_silence: bool = False           # run the silence sequence first
    basis: Grade | Literal["conflicting", "inferred"] = "code"   # the weakest grade among everything the plan read
    probe: str | None = None            # the live probe that would settle a provisional basis
    degraded: str | None = None         # one sentence; None = exactly what was asked
    refusal: str | None = None          # EASYV2V_Exxx when route is REFUSED


class Receipt:
    """Returned immediately by every steering verb. Awaiting it waits for the terminal state and returns self."""
    id: str
    directive: Directive
    plan: Plan
    forced: bool                         # left at its cap instead of at its moment
    attempts: int
    @property
    def state(self) -> ReceiptState:
        raise NotImplementedError("WP2")

    @property
    def proven(self) -> bool:
        # ENFORCED | OBSERVED. The only success-shaped property; there is no `ok`
        raise NotImplementedError("WP2")

    @property
    def unknown(self) -> bool:
        # DELIVERED | INCONCLUSIVE | LOST: handed over, effect not known
        raise NotImplementedError("WP2")

    @property
    def settled(self) -> bool:
        # any terminal state
        raise NotImplementedError("WP2")

    @property
    def why(self) -> str:
        # one human sentence, always filled in once terminal
        raise NotImplementedError("WP2")

    @property
    def waiting_for(self) -> str | None:
        # while HELD: "caller talking", "turn undecided", ...
        raise NotImplementedError("WP2")

    @property
    def evidence(self) -> tuple[Evidence, ...]:
        raise NotImplementedError("WP2")

    @property
    def timing(self) -> SteerTiming:
        raise NotImplementedError("WP2")

    @property
    def in_force(self) -> bool:
        # lifetime, separate from delivery
        raise NotImplementedError("WP2")

    def withdraw(self, reason: str = "app") -> bool:
        # HELD: CANCELLED. Already sent: ends the lifetime (retraction)
        raise NotImplementedError("WP2")

    def on_settled(self, fn: Callable[[Receipt], object]) -> None:
        raise NotImplementedError("WP2")

    def __await__(self) -> Generator[Any, None, Receipt]:
        raise NotImplementedError("WP2")

    async def reached(self, state: ReceiptState, *, timeout_s: float | None = None) -> bool:
        raise NotImplementedError("WP2")

    def raise_if_failed(self) -> None:
        # EASYV2V_E409 unless proven
        raise NotImplementedError("WP2")

    def record(self) -> ReceiptRecord:
        # the plain-data form: what the journal and reports hold
        raise NotImplementedError("WP2")


@dataclass(frozen=True, slots=True)
class ReceiptRecord:
    """A receipt as data. `DirectiveIssued` and `DirectiveState` events carry exactly these fields, so a report can be
    rebuilt from a journal without any live object."""
    id: str
    verb: str                            # Kind value
    text: str
    state: ReceiptState
    why: str = ""
    forced: bool = False
    attempts: int = 1
    route: str = ""
    strength: str = ""
    latency_class: str = ""
    basis: str = ""
    held_ms: float | None = None
    steer_latency_ms: float | None = None
    opportunity_ms: float | None = None
    confidence: str = "high"
    task_id: str | None = None


def derive(kind: Kind, *, exact: bool, has_check: bool, polarity: str, evidence: Sequence[Evidence],
           closed_as: ReceiptState | None) -> ReceiptState:
    # pure; the table below.
    # exact = a guaranteed SAY, or a CORRECT that carries a clip
    raise NotImplementedError("WP2")


class ReceiptBook:
    """Creates receipts, records evidence, derives states, resolves awaiters. The only writer of receipt state."""
    def __init__(self, runtime: Runtime) -> None:
        raise NotImplementedError("WP2")

    def open(self, directive: Directive, plan: Plan, now: float) -> Receipt:
        raise NotImplementedError("WP2")

    def adopt(self, receipt: Receipt, now: float) -> None:
        # register a receipt that another thread created (see below)
        raise NotImplementedError("WP2")

    def get(self, receipt_id: str) -> Receipt:
        raise NotImplementedError("WP2")

    def bind_ops(self, receipt_id: str, op_ids: Sequence[str]) -> None:
        raise NotImplementedError("WP2")

    def by_op(self, op_id: str) -> str | None:
        raise NotImplementedError("WP2")

    def record(self, receipt_id: str, evidence: Evidence) -> ReceiptState:
        raise NotImplementedError("WP2")

    def close(self, receipt_id: str, state: ReceiptState, why: str, now: float) -> None:
        # SUPERSEDED, EXPIRED, CANCELLED, REFUSED
        raise NotImplementedError("WP2")

    def retry(self, receipt_id: str, now: float) -> None:
        # attempts + 1, back to HELD; evidence kept
        raise NotImplementedError("WP2")

    def open_receipts(self) -> tuple[Receipt, ...]:
        raise NotImplementedError("WP2")

    def on_link_lost(self, now: float) -> None:
        # 6.9
        raise NotImplementedError("WP2")

    def settle_all(self, now: float) -> None:
        # teardown: nothing may hang
        raise NotImplementedError("WP2")
