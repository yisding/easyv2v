"""What the voice is told about work."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from easyv2v.events import AnswerTold, Problem, StaleResultDropped, StatusAsked, TaskProgress
from easyv2v.models.protocol import AnswerWork, AnswerWorkBatch
from easyv2v.prompts import text as wrap
from easyv2v.steering.directives import (
    AnswerLine,
    Directive,
    Expect,
    ProgressNote,
    ReofferLine,
    Say,
    StatusLine,
    any_speech,
    conveys,
)
from easyv2v.steering.receipts import Receipt, ReceiptState, Route
from easyv2v.types import Strength, TaskStatus, Told

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.brains.protocol import Answer
    from easyv2v.bridge.ledger import TaskLedger
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import ModelOp
    from easyv2v.profiles import BridgePolicy, Profile
    from easyv2v.session.ports import Runtime
    from easyv2v.types import FloorState, TaskRecord

Why = Literal["failed", "stopped", "deadline"]

_LEFT = frozenset({ReceiptState.SENT, ReceiptState.ACKED, ReceiptState.OBSERVED, ReceiptState.DELIVERED, ReceiptState.FAILED,
                   ReceiptState.CUT_OFF, ReceiptState.INCONCLUSIVE, ReceiptState.LOST, ReceiptState.ENFORCED})
_UNHEARD = frozenset({ReceiptState.FAILED, ReceiptState.CUT_OFF, ReceiptState.LOST})
_OPEN = frozenset({TaskStatus.SETTLING, TaskStatus.RUNNING, TaskStatus.ASKING})
_MAX_OFFERS = 2                                            # I9: the answer and one re-offer, a link-loss requeue included


@dataclass(slots=True, eq=False)
class _Offer:
    """One thing the caller has to hear: an answer, a truth-table line or a tool result."""
    task_id: str
    revision: int
    text: str                                              # final text for the model
    plain: str                                             # the same for a speaker=, without the envelope
    expect: Expect
    receipt: Receipt | None = None
    offers: int = 0
    counted: int = 0                                       # attempts of `receipt` that were counted as offers
    rerouted: bool = False                                 # a rejected bound answer was reissued unbound
    turns: int = 0                                         # caller turns since the answer was ready
    conn: int = 0                                          # the link the model last got this text on
    by_ear: float | None = None                            # sent in a batch, which has no receipt: wait for speech
    quiet_at: float | None = None                          # ... that was played after this, when the voice was last not audible


@dataclass(slots=True, eq=False)
class _Status:
    task_id: str
    revision: int
    text: str
    trusted: bool
    receipt: Receipt | None = None
    closes: str | None = None                              # the hand-off id this line is the only answer to
    again: bool = False


@dataclass(slots=True, eq=False)
class _Quiet:
    """The waiting policy of the open task."""
    since: float                                           # when the caller began to wait
    updates: int = 0
    updated_at: float = 0.0
    clips: int = 0
    clip_at: float = 0.0
    said: str = ""                                         # progress: the last text sent, and one that waits its turn
    said_at: float | None = None
    waiting: str = ""
    label: str = ""                                        # the tool that was running when we last looked


class Results:
    """What the voice is told about work: silent progress, the spoken update, the answer, the re-offers, the waiting clip."""
    def __init__(self, ledger: TaskLedger, row: ModelRow, profile: Profile, policy: BridgePolicy,
                 runtime: Runtime) -> None:
        self._ledger = ledger
        self._row = row
        self._policy = policy
        self._runtime = runtime
        self.language = "en"                               # set by the session after construction
        behaviour, wire = row.behaviour, row.capabilities
        self._reoffer = profile.reoffer_unheard and behaviour.reoffer_unheard.value
        self._delegation = wire.work == "delegation"
        self._unprompted = behaviour.unprompted_via.value != "none"
        self._untrusted = behaviour.untrusted_unprompted_via.value != "none"
        self._facts = wire.append_fact.strength is not Strength.UNSUPPORTED
        self._names: dict[str, str | None] = {}            # provider id -> function name, where the bridge knows one
        self._offers: list[_Offer] = []
        self._status: list[_Status] = []
        self._quiet: dict[str, _Quiet] = {}
        self._asked: dict[str, float] = {}                 # when the caller's words for the task ended (3.1)
        self._own_moves: set[str] = set()                  # tasks whose own agent changed the stage
        self._clip: Clip | None = policy.waiting_clip
        self._synthesis: Literal["no", "running", "failed"] = "no"

    # ---- while the work runs ----
    def progress(self, task: TaskRecord, text: str, now: float) -> None:
        """A silent note, coalesced: the latest text, when it changed, at most one per progress_every_s."""
        self._runtime.emit(TaskProgress(task_id=task.id, text=text, cause=task.id))
        self._waiting(task.id, now).waiting = text
        self._send_progress(task, now)

    def status(self, task: TaskRecord, now: float) -> None:
        """The caller asked how it is going. The newest open id was attached for that question; this line closes it."""
        self._runtime.emit(StatusAsked(task_id=task.id, cause=task.id))
        text, trusted = self._status_text(task)
        open_id = self._open_id(task.id)
        if open_id is not None and not self._delegation:
            self._submit([AnswerWork(self._runtime.new_id("op_"), open_id, text, name=self._names.get(open_id))], "status")
        else:
            self._say_status(task, text, trusted, closes=open_id)

    def on_floor(self, floor: FloorState, now: float) -> None:
        """Called after every input: the spoken update rule, the waiting clip, and progress that waited its turn."""
        self._listen(floor, now)
        task = self._ledger.active
        if task is None or task.status not in _OPEN:
            return
        quiet = self._waiting(task.id, now)
        label = _label(task)
        if label != quiet.label:
            quiet.label = label
            if label:
                self.progress(task, label, now)
        self._send_progress(task, now)
        silence = 0.0 if floor.voice_audible or floor.caller_talking else min(
            floor.caller_quiet_s, floor.voice_quiet_s, now - quiet.since)
        self._update(task, quiet, floor, silence, now)
        self._play_waiting_clip(task, quiet, floor, silence, now)

    # ---- the outcome ----
    def answer(self, task: TaskRecord, answer: Answer, now: float) -> None:
        """Envelope, AnswerLine, delivery: the table of 6.6 step 9."""
        self._over(task.id)
        if answer.status == "nothing_to_do" or answer.silent:
            self._close_quietly(task, answer, Told.SILENT if answer.silent else Told.NOTHING)
        elif self._stage_moved(task):
            self._close_quietly(task, answer, Told.SILENT)
        elif answer.exact is not None:
            offer = self._new_offer(task, self._envelope(task, answer), answer.exact.text, self._check(answer))
            offer.receipt = self._issue(offer, Say(answer.exact, task_id=task.id, task_rev=task.revision, source="agent"))
            self._close_ids(task, offer.text)
        else:
            self._offer(self._answer_offer(task, answer), bound=True)

    def failure(self, task: TaskRecord, why: Literal["failed", "stopped", "deadline"], now: float) -> None:
        """The truth table of 3.6. The words depend on what the gateway recorded, not on what the agent said."""
        self._over(task.id)
        self._offer(self._truth_offer(task, why), bound=True)

    def receipt(self, provider_ids: Sequence[str], status: Literal["working", "needs_confirmation"], now: float,
                *, question: str = "") -> None:
        """Close open calls with "still working" or "ask this first". One message, however many calls."""
        self._submit([self._receipt_work(id, status, question) for id in provider_ids if self._is_open(id)], "receipt")

    def close_silently(self, provider_id: str, text: str, now: float) -> None:
        """The one answer of an id that has nothing to say: revised, joined, nothing was asked."""
        if self._is_open(provider_id):
            self._submit([self._silent_work(provider_id, text)], "silent", how="joined" if text == wrap.REVISED else "answered")

    # ---- was it heard? ----
    def on_receipt(self, receipt: Receipt, now: float) -> None:
        """The table of 6.6 step 10. May be called more than once for one state."""
        for status in [item for item in self._status if item.receipt is receipt]:
            self._status_moved(status, receipt)
        offer = next((item for item in self._offers if item.receipt is receipt), None)
        if offer is None:
            return
        state = receipt.state
        if state in _LEFT:
            if receipt.directive.work_id is not None:
                self._ledger.mark_answered(receipt.directive.work_id)
            if not receipt.settled:
                self._set_told(offer, Told.SENT)
        while state is not ReceiptState.SENT and state in _LEFT and offer.counted < receipt.attempts:
            offer.counted += 1                             # not while it is only SENT: a rejected id reached nobody
            offer.offers += 1
            self._ledger.set_told(offer.task_id, self._ledger.get(offer.task_id).told, offered=True)
        if receipt.settled:
            self._settled(offer, receipt)

    def on_caller_turn(self, now: float) -> None:
        """An answer that stays unheard for expire_after_turns caller turns is given up."""
        for offer in list(self._offers):
            offer.turns += 1
            if offer.turns >= self._policy.expire_after_turns:
                self._give_up(offer)

    def _settled(self, offer: _Offer, receipt: Receipt) -> None:
        state = receipt.state
        if not self._ledger.is_current(offer.task_id, offer.revision):
            self._offers.remove(offer)
            self._ledger.set_told(offer.task_id, Told.NOTHING)
            self._runtime.emit(StaleResultDropped(task_id=offer.task_id, revision=offer.revision, cause=offer.task_id))
        elif receipt.proven:
            self._heard(offer, self._line_began(receipt))
        elif state is ReceiptState.REFUSED and not offer.rerouted and (
                receipt.directive.work_id is not None or isinstance(receipt.directive, Say)):
            if receipt.directive.work_id is not None:
                self._close_refused(receipt.directive.work_id, receipt)
            offer.rerouted = True                          # nothing reached the model: not an offer
            self._offer(offer, bound=False)
        elif state in _UNHEARD or (state is ReceiptState.CANCELLED and isinstance(receipt.directive, Say)):
            self._unheard(offer, lost=state is ReceiptState.LOST)
        elif state in (ReceiptState.INCONCLUSIVE, ReceiptState.DELIVERED) and offer.offers < _MAX_OFFERS:
            offer.receipt = None                           # no blind repeat; expire_after_turns ends it
            self._set_told(offer, Told.SENT)
            self._report(offer, Told.SENT, None)
        else:
            self._give_up(offer)

    def _close_refused(self, work_id: str, receipt: Receipt) -> None:
        """The provider refused the id: it is gone there. Our own planner refused the line: the id is still owed its close."""
        if receipt.plan.route is Route.REFUSED:
            self.close_silently(work_id, wrap.REVISED, self._runtime.now)
        else:
            self._ledger.mark_answered(work_id)

    def _unheard(self, offer: _Offer, *, lost: bool = False) -> None:
        """The single re-offer. It names the answer the model already has, unless this link never had it (it was lost, or
        the link was replaced) or the model takes the fenced answer again (function-call models)."""
        self._set_told(offer, Told.CUT_OFF)
        if not self._reoffer or offer.offers >= _MAX_OFFERS:
            self._give_up(offer)
        elif lost or not self._delegation or offer.conn != self._runtime.conn:
            self._offer(offer, bound=False)
        else:
            text = wrap.reoffer_answer(self._runtime.tag, offer.task_id)
            offer.receipt = self._issue(offer, ReofferLine(text, expect=offer.expect, retry=0, source="runtime",
                                                           task_id=offer.task_id, task_rev=offer.revision))

    def _heard(self, offer: _Offer, at: float | None) -> None:
        self._offers.remove(offer)
        self._ledger.set_told(offer.task_id, Told.HEARD)
        self._report(offer, Told.HEARD, at)

    def _give_up(self, offer: _Offer) -> None:
        self._offers.remove(offer)                         # first: withdrawing calls back into on_receipt()
        receipt = offer.receipt
        if receipt is not None and receipt.state is ReceiptState.HELD:
            receipt.withdraw("given up")
        if receipt is not None and receipt.directive.work_id is not None:
            # A bound line that never left has not closed its id: the id still gets its one close, as context (I9)
            self.close_silently(receipt.directive.work_id, offer.text, self._runtime.now)
        self._ledger.set_told(offer.task_id, Told.GAVE_UP)
        self._report(offer, Told.GAVE_UP, None)

    def _report(self, offer: _Offer, told: Told, at: float | None) -> None:
        since = self._asked.get(offer.task_id, self._runtime.now)
        self._runtime.emit(AnswerTold(task_id=offer.task_id, told=str(told), offers=offer.offers, cause=offer.task_id,
                                      answer_ms=None if at is None else (at - since) * 1000))

    def _line_began(self, receipt: Receipt) -> float | None:
        """The first played sound of the line in which the check matched. In a line that was under way when the answer was
        sent ("Let me check. ..."), the first words after that."""
        timing = receipt.timing
        if timing.effect is None:
            return None
        since = timing.issued if timing.sent is None else timing.sent
        return max((turn.started_at for turn in self._runtime.view().turns
                    if turn.who != "caller" and since <= turn.started_at <= timing.effect), default=timing.opportunity or timing.effect)

    def _set_told(self, offer: _Offer, told: Told) -> None:
        if self._ledger.get(offer.task_id).told is not told:
            self._ledger.set_told(offer.task_id, told)

    # ---- offering ----
    def _offer(self, offer: _Offer, *, bound: bool) -> None:
        """Bound to the newest open id, else unbound, else through speaker=, else given up."""
        if offer not in self._offers:
            self._offers.append(offer)
        task = self._ledger.get(offer.task_id)
        self._set_told(offer, Told.READY)
        open_id = self._open_id(task.id) if bound else None
        if open_id is not None or self._untrusted:
            for older in self._open_ids(task.id)[:-1]:
                self.close_silently(older, wrap.REVISED, self._runtime.now)
            offer.receipt = self._issue(offer, AnswerLine(
                offer.text, expect=offer.expect, trusted=False, retry=0, source="runtime", task_id=task.id,
                task_rev=offer.revision, work_id=open_id, work_name=self._names.get(open_id) if open_id else None))
        elif self._runtime.has_speaker:
            offer.receipt = self._issue(offer, Say(offer.plain, trusted=False, source="runtime", task_id=task.id,
                                                   task_rev=offer.revision))
        else:
            self._give_up(offer)

    def _issue(self, offer: _Offer, line: Directive) -> Receipt:
        offer.counted, offer.conn = 0, self._runtime.conn
        receipt = self._runtime.issue(line)
        offer.receipt = receipt
        # The Core routes the receipts of answers and status lines here. A re-offer, a clip and a refusal at issue it
        # does not; a second report of the same end finds no offer and does nothing.
        receipt.on_settled(lambda ended: self.on_receipt(ended, self._runtime.now))
        return offer.receipt                               # a refusal may already have replaced it

    def _new_offer(self, task: TaskRecord, text: str, plain: str, expect: Expect) -> _Offer:
        offer = _Offer(task.id, task.revision, text, plain, expect)
        self._offers.append(offer)
        self._set_told(offer, Told.READY)
        return offer

    def _answer_offer(self, task: TaskRecord, answer: Answer) -> _Offer:
        return self._new_offer(task, self._envelope(task, answer), " ".join(filter(None, (answer.text, answer.next))),
                               self._check(answer))

    def _truth(self, task: TaskRecord, why: Why) -> str:
        """The row of the truth table (3.6) that the records of the gateway select."""
        record, label = _evidence(task)
        return wrap.truth(task.id, why, record, label)

    def _truth_offer(self, task: TaskRecord, why: Why) -> _Offer:
        text = self._truth(task, why)
        return self._new_offer(task, text, text.partition("] ")[2] or text, any_speech())      # always paraphrased

    def _tool_offer(self, task: TaskRecord, text: str) -> _Offer:
        """The bare result of a tool the voice called itself: it asked, and it finds its own words."""
        return self._new_offer(task, text, text, any_speech())

    def _envelope(self, task: TaskRecord, answer: Answer) -> str:
        return wrap.answer_envelope(task.id, answer, max_tokens=self._policy.max_answer_tokens)

    def _check(self, answer: Answer) -> Expect:
        return conveys(answer.text or answer.next, language=self.language)

    def _stage_moved(self, task: TaskRecord) -> bool:
        """Did something other than this task change the stage? A tool of this task that finished may have caused it."""
        if self._runtime.view().stage_revision == task.stage_rev or task.id in self._own_moves:
            return False
        return not any(action.status == "ok" for action in task.actions)

    def _close_quietly(self, task: TaskRecord, answer: Answer, told: Told) -> None:
        self._ledger.set_told(task.id, told)
        text = self._envelope(task, answer) if told is Told.SILENT and (answer.text or answer.next) else ""
        if not self._close_ids(task, text or wrap.NOTHING_ASKED) and text and self._facts:
            self._runtime.issue(ProgressNote(text, trusted=False, lifetime="once", source="runtime", task_id=task.id,
                                             task_rev=task.revision))
        if told is Told.SILENT:
            self._runtime.emit(AnswerTold(task_id=task.id, told=str(told), offers=0, cause=task.id))

    def _close_ids(self, task: TaskRecord, text: str) -> bool:
        """Close every open id of the task without speech: the newest with `text`. Was there one?"""
        ids = self._open_ids(task.id)
        for id in ids:
            self.close_silently(id, text if id == ids[-1] else wrap.REVISED, self._runtime.now)
        return bool(ids)

    # ---- calls that share one message (composed by the bridge) ----
    def _answer_work(self, task: TaskRecord, answer: Answer | Why, work_id: str) -> AnswerWork:
        """The answer of one call as part of a batch. A batch has no receipt, so speech after it decides `told`."""
        self._over(task.id)
        if isinstance(answer, str):
            return self._by_ear(self._truth_offer(task, answer), work_id, is_error=True)
        if answer.status == "nothing_to_do" or answer.silent or answer.exact is not None or self._stage_moved(task):
            told = Told.NOTHING if answer.status == "nothing_to_do" else Told.SILENT
            if answer.exact is not None and not answer.silent:
                offer = self._new_offer(task, self._envelope(task, answer), answer.exact.text, self._check(answer))
                self._issue(offer, Say(answer.exact, task_id=task.id, task_rev=task.revision, source="agent"))
            else:
                self._ledger.set_told(task.id, told)
            return self._silent_work(work_id, self._envelope(task, answer))
        return self._by_ear(self._answer_offer(task, answer), work_id)

    def _answer_unbound(self, task: TaskRecord, answer: Answer) -> None:
        """The result of a call that is already closed. Other calls of the same task may be open: they get their own."""
        self._offer(self._answer_offer(task, answer), bound=False)

    def _tool_work(self, task: TaskRecord, text: str, work_id: str, ok: bool) -> AnswerWork:
        return self._by_ear(self._tool_offer(task, text), work_id, is_error=not ok)

    def _by_ear(self, offer: _Offer, work_id: str, *, is_error: bool = False) -> AnswerWork:
        offer.by_ear, offer.conn = self._runtime.now, self._runtime.conn
        offer.quiet_at = None if self._runtime.floor().voice_audible else offer.by_ear
        offer.offers += 1
        self._ledger.set_told(offer.task_id, Told.SENT, offered=True)
        return AnswerWork(self._runtime.new_id("op_"), work_id, offer.text, is_error=is_error, name=self._names.get(work_id))

    def _listen(self, floor: FloorState, now: float) -> None:
        for offer in [item for item in self._offers if item.by_ear is not None]:
            assert offer.by_ear is not None
            if not floor.voice_audible:
                offer.quiet_at = now
                if now - offer.by_ear >= self._row.behaviour.spoken_window_s.value:
                    offer.by_ear = None
                    self._unheard(offer)
            elif (floor.gate == "open" and offer.quiet_at is not None and floor.voice_heard_at is not None
                  and floor.voice_heard_at >= offer.quiet_at):       # audible alone may mean "about to be played"
                self._heard(offer, floor.voice_heard_at)

    def _receipt_work(self, work_id: str, status: Literal["working", "needs_confirmation"], question: str = "") -> AnswerWork:
        text = json.dumps(dict(wrap.receipt_object(status, question)), ensure_ascii=False)
        return AnswerWork(self._runtime.new_id("op_"), work_id, text, "receipt", name=self._names.get(work_id))

    def _silent_work(self, work_id: str, text: str) -> AnswerWork:
        return AnswerWork(self._runtime.new_id("op_"), work_id, text, "silent", name=self._names.get(work_id))

    def _submit(self, answers: Sequence[AnswerWork], what: str,
                how: Literal["answered", "joined"] = "answered") -> None:
        """Send answers that are not directives, in one message, and close their ids."""
        if not answers:
            return
        op: ModelOp = answers[0] if len(answers) == 1 else AnswerWorkBatch(self._runtime.new_id("op_"), tuple(answers))
        for item in answers:
            self._ledger.mark_answered(item.work_id, how)
        self._ids_gone([item.work_id for item in answers])         # a line held for one of them goes out unbound
        sent = self._runtime.submit(op)
        self._runtime.journal("delivery", {"kind": what, "ops": [op.op_id], "work_ids": [item.work_id for item in answers],
                                           "forms": [item.form for item in answers], "forced": False, "sent": sent})

    # ---- called by the bridge ----
    def _begin(self, task_id: str, now: float) -> None:
        """The caller has been waiting since they stopped talking, if that was just now. Called again for a revision."""
        floor = self._runtime.floor()
        just = 0.0 if floor.caller_talking or floor.caller_quiet_s > 10 else floor.caller_quiet_s
        self._quiet.setdefault(task_id, _Quiet(now - just))
        self._asked[task_id] = now - just

    def _forget(self, task_id: str) -> None:
        """The task was revised: nothing of the old revision may be said."""
        self._over(task_id)
        for offer in [item for item in self._offers if item.task_id == task_id]:
            self._offers.remove(offer)
            if offer.receipt is not None and offer.receipt.state is ReceiptState.HELD:
                offer.receipt.withdraw("the request was revised")
            self._ledger.set_told(task_id, Told.NOTHING)
            self._runtime.emit(StaleResultDropped(task_id=task_id, revision=offer.revision, cause=task_id))

    def _answers(self, provider_id: str) -> bool:
        """Is an answer on its way that will close this id?"""
        return any(offer.receipt is not None and offer.receipt.directive.work_id == provider_id for offer in self._offers)

    def _ids_gone(self, ids: Sequence[str]) -> None:
        """Provider ids died. An answer still held for one of them goes out unbound."""
        for offer in list(self._offers):
            receipt = offer.receipt
            if receipt is not None and receipt.state is ReceiptState.HELD and receipt.directive.work_id in ids:
                offer.receipt = None
                receipt.withdraw("the provider id is gone")
                self._offer(offer, bound=False)
        for status in list(self._status):
            if status.receipt is not None and status.receipt.directive.work_id in ids:
                status.closes = None
                if status.receipt.state is ReceiptState.HELD:
                    self._drop_status(status)

    def _say_status(self, task: TaskRecord, text: str, trusted: bool, *, closes: str | None = None) -> None:
        """A spoken status line: bound to the open hand-off where the wire allows it (GPT-Live), else unprompted."""
        for old in [item for item in self._status if item.task_id == task.id and item.closes is None]:
            self._drop_status(old)
        status = _Status(task.id, task.revision, text, trusted, closes=closes)
        self._status.append(status)
        self._issue_status(status, self._open_id(task.id) if self._delegation else None)

    # ---- the waiting policy ----
    def _update(self, task: TaskRecord, quiet: _Quiet, floor: FloorState, silence: float, now: float) -> None:
        """One truthful spoken update after update_after_s of silence, then after 20 s, 40 s, 80 s more."""
        limit = self._policy.max_updates
        if not self._unprompted or floor.speech_owed or floor.gate != "open" or (limit is not None and quiet.updates >= limit):
            return
        wait: float = self._row.behaviour.update_after_s.value
        if quiet.updates:
            wait = self._policy.repeat_update_s * 2 ** (quiet.updates - 1)
            silence = min(silence, now - quiet.updated_at)
        if silence >= wait and not any(item.task_id == task.id for item in self._status):
            quiet.updates, quiet.updated_at = quiet.updates + 1, now
            text, trusted = self._status_text(task)
            self._say_status(task, text, trusted)

    def _play_waiting_clip(self, task: TaskRecord, quiet: _Quiet, floor: FloorState, silence: float, now: float) -> None:
        """Our own audio: the only certain bound on silence. Not while a question is open, when it would be untrue."""
        if task.status is TaskStatus.ASKING or (self._clip is None and not self._runtime.has_speaker):
            return
        wait = self._policy.silence_cap_s
        if self._clip is None:                             # made ahead, so that the synthesis is not part of the silence
            if self._synthesis == "no" and silence >= min(wait / 2, self._row.behaviour.update_after_s.value):
                self._synthesis = "running"
                self._runtime.spawn("results:waiting_clip", self._synthesise())
            return
        if quiet.clips:
            wait = max(wait, self._policy.repeat_update_s * 2 ** (quiet.clips - 1))
            silence = min(silence, now - quiet.clip_at)
        if silence >= wait and floor.gate == "open":
            quiet.clips, quiet.clip_at = quiet.clips + 1, now
            self._runtime.play_clip(self._clip, "waiting")

    async def _synthesise(self) -> None:
        try:
            self._clip = await self._runtime.speak(self._policy.waiting_text)
        except Exception as failure:
            self._synthesis = "failed"
            self._runtime.emit(Problem(code="speaker_failed", message=f"speaker= could not make the waiting clip: {failure!r}",
                                       fatal=False))

    def _send_progress(self, task: TaskRecord, now: float) -> None:
        quiet = self._waiting(task.id, now)
        if not quiet.waiting or not self._facts or quiet.waiting == quiet.said:
            quiet.waiting = ""
            return
        if quiet.said_at is not None and now - quiet.said_at < self._policy.progress_every_s:
            return
        text, quiet.said, quiet.said_at, quiet.waiting = quiet.waiting, quiet.waiting, now, ""
        self._runtime.issue(ProgressNote(
            wrap.progress(task.id, text), key=f"progress:{task.id}", trusted=False, lifetime="once", source="runtime",
            task_id=task.id, task_rev=task.revision, work_id=self._open_id(task.id) if self._delegation else None))

    # ---- status lines ----
    def _status_text(self, task: TaskRecord) -> tuple[str, bool]:
        """From the ledger alone. A line that quotes a question is untrusted."""
        if task.status is TaskStatus.ASKING and task.asking:
            return wrap.status_asking(task.id, task.asking), False
        return wrap.status(task.id, _label(task)), True

    def _issue_status(self, status: _Status, work_id: str | None) -> None:
        receipt = self._runtime.issue(StatusLine(
            status.text, expect=any_speech(), trusted=status.trusted, retry=0, source="runtime", task_id=status.task_id,
            task_rev=status.revision, work_id=work_id))
        status.receipt = receipt
        receipt.on_settled(lambda ended: self.on_receipt(ended, self._runtime.now))

    def _status_moved(self, status: _Status, receipt: Receipt) -> None:
        """One more offer on the unprompted channel when an update was not heard: accepted is not spoken."""
        bound_refused = receipt.state is ReceiptState.REFUSED and receipt.directive.work_id is not None
        if status.closes is not None and (receipt.state in _LEFT or bound_refused):
            closes, status.closes = status.closes, None
            if bound_refused:
                self._close_refused(closes, receipt)
            else:
                self._ledger.mark_answered(closes)
        if not receipt.settled:
            return
        record = self._ledger.get(status.task_id)
        if ((receipt.state in _UNHEARD or bound_refused) and not status.again and self._unprompted
                and record.revision == status.revision and record.status in _OPEN | {TaskStatus.STOPPING}):
            status.again = True
            self._runtime.journal("status_reoffered", {"task_id": status.task_id}, cause=status.task_id)
            self._issue_status(status, None)
        elif status in self._status:
            self._drop_status(status)

    def _drop_status(self, status: _Status) -> None:
        self._status.remove(status)
        if status.closes is not None:                      # it never left, and its id is still owed its one close
            self.close_silently(status.closes, wrap.REVISED, self._runtime.now)
        if status.receipt is not None and status.receipt.state is ReceiptState.HELD:
            status.receipt.withdraw("the task has moved on")

    def _over(self, task_id: str) -> None:
        """An outcome or a revision replaces every status line that has not left."""
        for status in [item for item in self._status if item.task_id == task_id]:
            if status.receipt is None or status.receipt.state is ReceiptState.HELD:
                status.closes = None                       # the outcome itself will close the id
                self._drop_status(status)

    # ---- helpers ----
    def _waiting(self, task_id: str, now: float) -> _Quiet:
        return self._quiet.setdefault(task_id, _Quiet(now))

    def _is_open(self, provider_id: str) -> bool:
        return provider_id in self._ledger.unanswered()

    def _open_ids(self, task_id: str) -> list[str]:
        owed = self._ledger.unanswered()
        return [id for id in self._ledger.get(task_id).provider_ids if id in owed]

    def _open_id(self, task_id: str) -> str | None:
        """The newest one."""
        return next(reversed(self._open_ids(task_id)), None)


def _label(task: TaskRecord) -> str:
    """The status label of the tool that is running now; "" when none is."""
    return next((action.label or action.tool for action in reversed(task.actions) if action.status == "running"), "")


def _evidence(task: TaskRecord) -> tuple[Literal["none", "done", "unknown"], str]:
    """What the records say about writes, the least certain one first."""
    writes = [action for action in task.actions if action.effect != "read"]
    for record, states in (("unknown", ("running", "unknown")), ("done", ("ok",))):
        labels = [action.label or action.tool for action in writes if action.status in states]
        if labels:
            return ("unknown" if record == "unknown" else "done"), ", ".join(dict.fromkeys(labels))
    return "none", ""
