"""Receipts: what is known about each directive, and the evidence for it."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from easyv2v.errors import error
from easyv2v.events import NoteSpoken, Problem
from easyv2v.steering.directives import Correct, Kind, Say, Silence, StageNote, Tell, kind_of
from easyv2v.types import Confidence

if TYPE_CHECKING:
    from easyv2v.models.capabilities import Slot
    from easyv2v.session.ports import Runtime
    from easyv2v.steering.directives import Directive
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


_PROVEN = frozenset({ReceiptState.ENFORCED, ReceiptState.OBSERVED})
_UNKNOWN = frozenset({ReceiptState.DELIVERED, ReceiptState.INCONCLUSIVE, ReceiptState.LOST})
_IN_PROGRESS = frozenset({ReceiptState.HELD, ReceiptState.SENT, ReceiptState.ACKED, ReceiptState.PLAYING})
_MISSED = frozenset({ReceiptState.FAILED, ReceiptState.CUT_OFF})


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
        return _ms(self.issued, self.sent)

    @property
    def steer_latency_ms(self) -> float | None:
        # effect - issued; None unless OBSERVED or ENFORCED
        return _ms(self.issued, self.effect)

    @property
    def opportunity_ms(self) -> float | None:
        # opportunity - issued; NOT compliance
        return _ms(self.issued, self.opportunity)


def _ms(start: float, end: float | None) -> float | None:
    return None if end is None else (end - start) * 1000.0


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

    def __init__(self, id: str, directive: Directive, plan: Plan, *, issued: float = 0.0) -> None:
        """Safe on any thread. ReceiptBook.open() makes and registers one; ReceiptBook.adopt() registers one made here."""
        self.id = id
        self.directive = directive
        self.plan = plan
        self.forced = False
        self.attempts = 1
        self._state = ReceiptState.HELD
        self._why = ""
        self._evidence: tuple[Evidence, ...] = ()
        self._attempt_from = 0                             # evidence before this index belongs to earlier attempts
        self._ops: tuple[str, ...] = ()                    # the wire operations of this attempt
        self._batch: tuple[Receipt, ...] = ()              # other receipts that left in the same operations
        self._timing = SteerTiming(issued)
        self._written_at = issued                          # of this attempt; timing.sent is the first one
        self._spoken_to_at: float | None = None            # when the newest utterance after a placement began
        self._lives = False
        self._requeued = False                             # used its one requeue after a lost connection
        self._withdrawn: str | None = None                 # withdrawn before it was registered
        self._book: ReceiptBook | None = None
        self._callbacks: list[Callable[[Receipt], object]] = []
        self._waiters: list[asyncio.Future[None]] = []
        if plan.route is Route.REFUSED:
            self._state = ReceiptState.REFUSED
            refused = error(plan.refusal or "E403")
            self._why = f"{refused.code}: {plan.degraded or refused.message}"

    @property
    def state(self) -> ReceiptState:
        return self._state

    @property
    def proven(self) -> bool:
        # ENFORCED | OBSERVED. The only success-shaped property; there is no `ok`
        return self.state in _PROVEN

    @property
    def unknown(self) -> bool:
        # DELIVERED | INCONCLUSIVE | LOST: handed over, effect not known
        return self.state in _UNKNOWN

    @property
    def settled(self) -> bool:
        # any terminal state
        return self.state not in _IN_PROGRESS

    @property
    def why(self) -> str:
        # one human sentence, always filled in once terminal
        return self._why

    @property
    def waiting_for(self) -> str | None:
        # while HELD: "caller talking", "turn undecided", ...
        if self.state is not ReceiptState.HELD:
            return None
        ask = self._book.waiting_for if self._book is not None else None
        return (ask(self.id) if ask is not None else None) or "a safe moment"

    @property
    def evidence(self) -> tuple[Evidence, ...]:
        return self._evidence

    @property
    def timing(self) -> SteerTiming:
        return self._timing

    @property
    def in_force(self) -> bool:
        # lifetime, separate from delivery
        ask = self._book.in_force if self._book is not None else None
        return self._lives if ask is None else ask(self.id)

    def withdraw(self, reason: str = "app") -> bool:
        # HELD: CANCELLED. Already sent: ends the lifetime (retraction)
        if self._book is None and not self.settled:
            self._withdrawn = reason                       # made on another thread; adopt() completes it
            if self._book is None:
                return True
        return self._book is not None and self._book._withdraw(self, reason)

    def on_settled(self, fn: Callable[[Receipt], object]) -> None:
        if self.settled:
            self._call(fn)
        else:
            self._callbacks.append(fn)

    def __await__(self) -> Generator[Any, None, Receipt]:
        while not self.settled:
            yield from self._next_change().__await__()
        return self

    async def reached(self, state: ReceiptState, *, timeout_s: float | None = None) -> bool:
        try:
            async with asyncio.timeout(timeout_s):
                while self.state is not state and not self.settled:
                    await self._next_change()
        except TimeoutError:
            pass
        return self.state is state

    def raise_if_failed(self) -> None:
        # EASYV2V_E409 unless proven
        if not self.proven:
            raise error("E409", receipt=self.id, state=str(self.state),
                        message=f"{kind_of(self.directive)} {self.id} is {self.state}: {self.why or 'not finished yet'}")

    def record(self) -> ReceiptRecord:
        # the plain-data form: what the journal and reports hold
        timing, plan = self.timing, self.plan
        return ReceiptRecord(
            id=self.id, verb=str(kind_of(self.directive)), text=_words(self.directive), state=self.state, why=self.why,
            forced=self.forced, attempts=self.attempts, route=str(plan.route), strength=plan.strength.name.lower(),
            latency_class=str(plan.latency.cls), basis=str(plan.basis), held_ms=timing.held_ms,
            steer_latency_ms=timing.steer_latency_ms, opportunity_ms=timing.opportunity_ms,
            confidence=str(timing.confidence), task_id=self.directive.task_id)

    def _observe(self, *, opportunity: float | None = None, confidence: Confidence | None = None) -> None:
        """What the verifier measured. It changes the timing only, never the state."""
        timing = self._timing
        if opportunity is not None:
            self._spoken_to_at = opportunity
        if opportunity is not None and timing.opportunity is None:
            timing = replace(timing, opportunity=opportunity)
        if confidence is not None:
            timing = replace(timing, confidence=_lower(timing.confidence, confidence))
        self._timing = timing

    def _move(self, state: ReceiptState, why: str) -> None:
        self._state, self._why = state, why
        waiters, self._waiters = self._waiters, []
        for waiter in waiters:
            _wake(waiter)
        if self.settled:
            callbacks, self._callbacks = self._callbacks, []
            for fn in callbacks:
                self._call(fn)

    def _call(self, fn: Callable[[Receipt], object]) -> None:
        try:
            fn(self)
        except Exception as failure:                       # the app's code: it must not break the step that settled us
            if self._book is None:
                raise
            self._book._problem(self, failure)

    def _next_change(self) -> asyncio.Future[None]:
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        if self.settled:                                   # it settled on the loop's thread in between
            _finish(waiter)
        return waiter


def _finish(waiter: asyncio.Future[None]) -> None:
    if not waiter.done():
        waiter.set_result(None)


def _wake(waiter: asyncio.Future[None]) -> None:
    """Finish a waiter; one that waits on another loop is finished on that loop."""
    loop = waiter.get_loop()
    try:
        here = asyncio.get_running_loop() is loop
    except RuntimeError:
        here = False
    if here:
        _finish(waiter)
    elif not loop.is_closed():
        loop.call_soon_threadsafe(_finish, waiter)


def _words(directive: Directive) -> str:
    if isinstance(directive, Say):
        return directive.line if isinstance(directive.line, str) else directive.line.text
    if isinstance(directive, Correct):
        return directive.text or (directive.clip.text if directive.clip is not None else "")
    return directive.reason if isinstance(directive, Silence) else str(getattr(directive, "text", ""))


_CONFIDENCE = (Confidence.LOW, Confidence.MEDIUM, Confidence.HIGH)


def _lower(one: Confidence, other: Confidence) -> Confidence:
    return min(one, other, key=_CONFIDENCE.index)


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
    # pure; the table of 5.5, first match wins.
    # exact = a guaranteed SAY, or a CORRECT that carries a clip
    seen = {item.kind for item in evidence}
    window_closed = EvidenceKind.WINDOW_CLOSED in seen
    if EvidenceKind.REJECTED in seen:
        return ReceiptState.REFUSED
    if EvidenceKind.VIOLATION in seen:
        return ReceiptState.FAILED
    if kind is Kind.SILENCE and EvidenceKind.SILENCED in seen:
        return ReceiptState.ENFORCED
    if exact and EvidenceKind.PLAYED in seen:
        return ReceiptState.ENFORCED
    if exact and EvidenceKind.CHANNEL_GAP in seen:
        return ReceiptState.INCONCLUSIVE
    if has_check and polarity == "must" and EvidenceKind.MATCH_HEARD in seen:
        return ReceiptState.OBSERVED
    if closed_as is not None and closed_as not in _PROVEN | _IN_PROGRESS and not window_closed:
        return closed_as
    if EvidenceKind.WRITTEN in seen and EvidenceKind.ACKED not in seen and EvidenceKind.LINK_LOST in seen:
        return ReceiptState.LOST
    if window_closed:
        if not has_check:
            return ReceiptState.DELIVERED
        if EvidenceKind.CHANNEL_GAP in seen:
            return ReceiptState.INCONCLUSIVE
        if polarity == "must_not":
            return ReceiptState.DELIVERED
        return ReceiptState.CUT_OFF if EvidenceKind.MATCH_UNHEARD in seen else ReceiptState.FAILED
    if EvidenceKind.ACKED in seen:
        return ReceiptState.ACKED
    if EvidenceKind.WRITTEN in seen:
        return ReceiptState.PLAYING if exact else ReceiptState.SENT      # "written" for a clip: it began to play
    return ReceiptState.HELD


_ASSERTED = frozenset({Kind.NOTE, Kind.GUIDE, Kind.STAGE})                       # kinds whose lifetime outlives delivery
_REQUEUED = frozenset({Kind.TELL, Kind.SAY, Kind.ANSWER, Kind.QUESTION})         # spoken lines worth one more try


class ReceiptBook:
    """Creates receipts, records evidence, derives states, resolves awaiters. The only writer of receipt state.

    The session may connect it to its other parts by setting four attributes:
    `waiting_for` = Delivery.waiting_for, `in_force` = DirectiveStore.holds, `on_withdraw` = what to do when somebody
    withdraws a receipt (drop the held item, end the lifetime, queue a retraction), and `on_change` = called after every
    change of state."""
    def __init__(self, runtime: Runtime) -> None:
        self.waiting_for: Callable[[str], str | None] | None = None
        self.in_force: Callable[[str], bool] | None = None
        self.on_withdraw: Callable[[Receipt], object] | None = None
        self.on_change: Callable[[Receipt], object] | None = None
        self._runtime = runtime
        self._receipts: dict[str, Receipt] = {}
        self._open: dict[str, Receipt] = {}
        self._by_op: dict[str, str] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def open(self, directive: Directive, plan: Plan, now: float) -> Receipt:
        receipt = Receipt(self._runtime.new_id("r"), directive, plan, issued=now)
        self.adopt(receipt, now)
        return receipt

    def adopt(self, receipt: Receipt, now: float) -> None:
        # register a receipt that another thread created (see below)
        if receipt.id in self._receipts:
            return
        try:
            self._loop = self._loop or asyncio.get_running_loop()
        except RuntimeError:
            pass
        self._receipts[receipt.id] = receipt
        receipt._book = self
        if receipt.settled:                                # refused by its plan
            self._changed(receipt)
            return
        self._open[receipt.id] = receipt
        if receipt._withdrawn is not None:
            self._withdraw(receipt, receipt._withdrawn)

    def get(self, receipt_id: str) -> Receipt:
        return self._receipts[receipt_id]

    def bind_ops(self, receipt_id: str, op_ids: Sequence[str]) -> None:
        """Receipts bound to the same operations share their acknowledgements and rejections."""
        receipt = self._receipts[receipt_id]
        receipt._ops = tuple(op_ids)
        first = next((self._by_op[op_id] for op_id in op_ids if op_id in self._by_op), None)
        if first is None:
            self._by_op.update(dict.fromkeys(op_ids, receipt_id))
        elif first != receipt_id:
            leader = self._receipts[first]
            if receipt not in leader._batch:
                leader._batch += (receipt,)

    def by_op(self, op_id: str) -> str | None:
        return self._by_op.get(op_id)

    def record(self, receipt_id: str, evidence: Evidence) -> ReceiptState:
        """Add evidence and return the state it leads to.

        ACKED is reached when every operation of the receipt is acknowledged. When FAILED or CUT_OFF is returned and
        the directive has retries left, the receipt has not ended yet: the caller goes on with retry(), or ends it
        with close()."""
        receipt = self._receipts[receipt_id]
        if evidence.kind in (EvidenceKind.ACKED, EvidenceKind.REJECTED):
            for other in receipt._batch:
                self._record(other, evidence)
        return self._record(receipt, evidence)

    def close(self, receipt_id: str, state: ReceiptState, why: str, now: float) -> None:
        # SUPERSEDED, EXPIRED, CANCELLED, REFUSED
        """End a receipt for a reason other than evidence. On a settled one it only ends the lifetime."""
        if state in _PROVEN | _IN_PROGRESS:
            raise ValueError(f"a receipt cannot be closed as {state}: that needs evidence")
        receipt = self._receipts[receipt_id]
        receipt._lives = False
        if not receipt.settled:
            self._move(receipt, self._derive(receipt, state), why)

    def retry(self, receipt_id: str, now: float) -> None:
        # attempts + 1, back to HELD; evidence kept
        receipt = self._receipts[receipt_id]
        if receipt.settled:
            return
        receipt.attempts += 1
        receipt._attempt_from = len(receipt._evidence)
        self._unbind(receipt)
        self._move(receipt, ReceiptState.HELD, "")

    def _unbind(self, receipt: Receipt) -> None:
        """The operations of the attempt that ended are no longer this receipt's: a late acknowledgement or rejection
        of one must not count for the next attempt. Receipts that shared them still get theirs."""
        heir = receipt._batch[0] if receipt._batch else None
        for op_id in receipt._ops:
            leader = self._receipts.get(self._by_op.get(op_id, ""))
            if leader is None:
                continue
            if leader is not receipt:
                leader._batch = tuple(other for other in leader._batch if other is not receipt)
            elif heir is None:
                del self._by_op[op_id]
            else:
                self._by_op[op_id] = heir.id
        if heir is not None:
            heir._batch += tuple(other for other in receipt._batch[1:] if other not in heir._batch)
        receipt._ops, receipt._batch = (), ()

    def open_receipts(self) -> tuple[Receipt, ...]:
        return tuple(self._open.values())

    def on_link_lost(self, now: float) -> None:
        # 6.9
        """Settle what the dead connection leaves undecided. A spoken line that nobody has begun to say goes back to HELD:
        the caller offers every HELD receipt that is not in the delivery queue again, without its provider id."""
        for receipt in self.open_receipts():
            if receipt.state in (ReceiptState.HELD, ReceiptState.PLAYING) or receipt.plan.route in (Route.CLIP, Route.LOCAL):
                continue
            kind, directive = kind_of(receipt.directive), receipt.directive
            if kind in _ASSERTED and directive.lifetime != "once" and receipt.in_force:
                self._move(receipt, ReceiptState.DELIVERED, "reseeded: the prompt of the new connection carries it")
                continue
            self._add(receipt, Evidence(EvidenceKind.LINK_LOST, now))
            if receipt.state is ReceiptState.ACKED and kind in _ASSERTED and not _is_checked(directive):
                self._move(receipt, ReceiptState.DELIVERED, "accepted before the connection was lost")
                continue
            if kind in _REQUEUED and not receipt._requeued and self._nothing_said_since(receipt, now):
                receipt._requeued = True
                self.retry(receipt.id, now)
            else:
                self._move(receipt, self._derive(receipt, ReceiptState.LOST),
                           "the connection was lost, and it is not known whether this arrived")

    def settle_all(self, now: float) -> None:
        # teardown: nothing may hang
        for receipt in self.open_receipts():
            self.close(receipt.id, ReceiptState.CANCELLED, "session ended", now)

    # ---- inside ----
    def _record(self, receipt: Receipt, evidence: Evidence) -> ReceiptState:
        if evidence.kind in (EvidenceKind.ACKED, EvidenceKind.REJECTED) and receipt._attempt_from and not any(
                item.kind is EvidenceKind.WRITTEN for item in receipt._evidence[receipt._attempt_from:]):
            return receipt.state                           # about an earlier attempt: this one has written nothing yet
        self._add(receipt, evidence)
        if evidence.kind is EvidenceKind.SPOKE:
            receipt._observe(confidence=Confidence.LOW)
            self._runtime.emit(NoteSpoken(receipt_id=receipt.id))
        if receipt.settled:
            return receipt.state                           # terminal is final; the evidence is kept
        state = self._derive(receipt, None)
        if evidence.kind is EvidenceKind.WRITTEN:
            receipt._written_at = evidence.at
            if receipt._timing.sent is None:
                receipt._timing = replace(receipt._timing, sent=evidence.at)
            directive = receipt.directive
            receipt._lives = receipt._lives or (kind_of(directive) in _ASSERTED and directive.lifetime != "once")
        if state is ReceiptState.ACKED and receipt.state is not state:
            receipt._timing = replace(receipt._timing, acked=evidence.at)
        if state in _PROVEN:
            receipt._timing = replace(receipt._timing, effect=evidence.at)
            receipt._observe(confidence=evidence.confidence)
        if state in _MISSED and receipt.attempts <= receipt.directive.retry:
            return state                                   # not the end: a retry is left
        if state is not receipt.state:
            self._move(receipt, state, "" if state in _IN_PROGRESS else _because(receipt, state))
            if state in _MISSED and receipt.directive.otherwise is not None:
                self._runtime.issue(receipt.directive.otherwise)
        return state

    @staticmethod
    def _add(receipt: Receipt, evidence: Evidence) -> None:
        receipt._evidence += (evidence,)

    @staticmethod
    def _derive(receipt: Receipt, closed_as: ReceiptState | None) -> ReceiptState:
        directive = receipt.directive
        seen = receipt._evidence[receipt._attempt_from:]
        if sum(item.kind is EvidenceKind.ACKED for item in seen) < len(receipt._ops):
            seen = tuple(item for item in seen if item.kind is not EvidenceKind.ACKED)       # the last one is still out
        exact = (receipt.plan.route is Route.CLIP or (isinstance(directive, Correct) and directive.clip is not None)
                 or (isinstance(directive, Say) and directive.exact == "guaranteed"))
        return derive(kind_of(directive), exact=exact, has_check=_is_checked(directive),
                      polarity=directive.expect.polarity if directive.expect else "must", evidence=seen, closed_as=closed_as)

    def _move(self, receipt: Receipt, state: ReceiptState, why: str) -> None:
        if state not in _IN_PROGRESS:
            self._open.pop(receipt.id, None)
        receipt._move(state, why)
        self._changed(receipt)

    def _changed(self, receipt: Receipt) -> None:
        if self.on_change is not None:
            self.on_change(receipt)

    def _withdraw(self, receipt: Receipt, reason: str) -> bool:
        if not self._runtime.on_loop and self._loop is not None:
            may = receipt.state is ReceiptState.HELD or receipt.in_force
            if may:
                self._loop.call_soon_threadsafe(self._withdraw, receipt, reason)
            return may
        if receipt.state is ReceiptState.HELD:
            self.close(receipt.id, ReceiptState.CANCELLED, f"withdrawn: {reason}", self._runtime.now)
        elif receipt.in_force:
            receipt._lives = False
        else:
            return False
        if self.on_withdraw is not None:
            self.on_withdraw(receipt)
        return True

    def _nothing_said_since(self, receipt: Receipt, now: float) -> bool:
        """Is it certain that no speech began after this was written?"""
        floor = self._runtime.floor()
        silent = not floor.voice_audible and now - floor.voice_quiet_s <= receipt._written_at
        begun = receipt._spoken_to_at is not None and receipt._spoken_to_at >= receipt._written_at
        return not begun and (floor.speech_owed or silent)

    def _problem(self, receipt: Receipt, failure: Exception) -> None:
        self._runtime.emit(Problem(code="on_settled", message=f"{type(failure).__name__}: {failure}", fatal=False,
                                   cause=receipt.id))


def _is_checked(directive: Directive) -> bool:
    """Has it a check of its own, or one that the verifier supplies by default?"""
    return (directive.expect is not None or isinstance(directive, Tell)
            or (isinstance(directive, Say) and directive.exact == "checked")
            or (isinstance(directive, Correct) and directive.clip is None))


def _because(receipt: Receipt, state: ReceiptState) -> str:
    """The sentence for a state that evidence led to."""
    last = receipt._evidence[-1]
    if state is ReceiptState.ENFORCED:
        return ("the player confirmed the cut" if kind_of(receipt.directive) is Kind.SILENCE
                else "the recording was played to its end")
    if state is ReceiptState.OBSERVED:
        return f'the caller heard "{last.text}"' + (", but similar words had been said before" if last.already_true else "")
    if state is ReceiptState.DELIVERED:
        if isinstance(receipt.directive, StageNote) and receipt.plan.route is Route.REPLACE:
            return "unchecked"
        return ("nothing that must not be said was heard" if receipt.directive.expect
                else "handed over; whether the model follows it is not known")
    if state is ReceiptState.FAILED:
        violation = next((item for item in receipt._evidence if item.kind is EvidenceKind.VIOLATION), None)
        if violation is not None:
            return f"this must not happen, and it did: {violation.text}"
        times = f"handed over {receipt.attempts} times" if receipt.attempts > 1 else "handed over"
        return f"{times}, but nothing like it was heard"
    if state is ReceiptState.REFUSED:
        return f"the provider rejected it: {last.text or 'no reason given'}"
    return {
        ReceiptState.CUT_OFF: "the voice said it, but was cut off before the caller heard it",
        ReceiptState.INCONCLUSIVE: "cannot tell: " + next(
            (item.text for item in reversed(receipt._evidence) if item.kind is EvidenceKind.CHANNEL_GAP and item.text),
            "part of the speech has no transcript or no confirmation"),
        ReceiptState.LOST: "the connection was lost, and it is not known whether this arrived",
    }.get(state, str(state))
