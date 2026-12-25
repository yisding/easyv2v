"""The delivery timing engine: what may leave now. Pure."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from easyv2v.steering.directives import Kind, ProgressNote, StageNote, StateCard
from easyv2v.steering.receipts import Route
from easyv2v.types import Floor

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow, Slot
    from easyv2v.steering.directives import Directive
    from easyv2v.steering.receipts import Plan
    from easyv2v.types import FloorState


@dataclass(frozen=True, slots=True)
class Pending:
    receipt_id: str
    directive: Directive
    plan: Plan
    kind: Kind
    issued_at: float
    stage_rev: int


@dataclass(frozen=True, slots=True)
class Release:
    """One batch that becomes one group of wire messages: coalesced notes, merged rules, or one speech item."""
    items: tuple[Pending, ...]
    forced: bool
    waited_for: str                     # journaled: "caller talking", "turn undecided", "voice speaking", "gate closed", ...


_RULES = frozenset({Kind.GUIDE, Kind.STAGE})
_SPOKEN = frozenset({Kind.TELL, Kind.QUESTION, Kind.ANSWER, Kind.STATUS, Kind.GREETING, Kind.SAY})
_PRIORITY = {Kind.QUESTION: 0, Kind.ANSWER: 1, Kind.SAY: 2, Kind.TELL: 2, Kind.GREETING: 3, Kind.STATUS: 4}
_FIRST = frozenset({Kind.STOP, Kind.SILENCE})
_STEPS = _FIRST | {Kind.CORRECT}                                                 # of the silence and correct sequences
_ANSWER_CAP_S = 5.0                                 # rule 8 also has a limit where the slot of the row has none
_WAITS = {Floor.CALLER: "caller talking", Floor.UNDECIDED: "turn undecided", Floor.VOICE: "voice speaking",
          Floor.WORKING: "work running", Floor.QUIET: "quiet line"}


@dataclass(slots=True)
class _Held:
    item: Pending
    since: float                                    # when the cap clock started
    waits_for: str = ""
    riding: bool = False                            # waits without limit, for something else to leave
    forced: bool = False

    @property
    def slot(self) -> Slot | None:
        return self.item.plan.slot

    @property
    def cap_s(self) -> float | None:
        wanted = self.item.directive.max_wait_s
        if wanted is not None or self.slot is None:
            return wanted
        return _ANSWER_CAP_S if self.slot.cap_s is None and self.item.kind is Kind.ANSWER else self.slot.cap_s

    def capped(self, now: float) -> bool:
        return self.cap_s is not None and now - self.since >= self.cap_s - 1e-9


class Delivery:
    """Pure. Asked after every input and every tick: what may leave now?"""
    def __init__(self, row: ModelRow) -> None:
        self._unordered = row.capabilities.text_order == "unordered"
        self._reply_grace_s: float = row.behaviour.reply_grace_s.value
        self._after_replace_s: float = row.behaviour.speech_after_replace_s.value
        self._held: list[_Held] = []
        self._fresh: set[str] = set()                      # tasks with caller words that nothing has resolved yet
        self._replaced_at: float | None = None
        self._busy_since_replace = False

    def offer(self, item: Pending) -> tuple[str, ...]:
        # returns receipt ids superseded by key
        """Queue an item. A newer key takes the place of the older one; a receipt offered again replaces itself."""
        held, key = _Held(item, item.issued_at), _key(item.directive)
        same = [old for old in self._held if old.item.receipt_id == item.receipt_id
                or (key is not None and _key(old.item.directive) == key)]
        if not same:
            self._held.append(held)
            return ()
        self._held[self._held.index(same[0])] = held
        self._held = [old for old in self._held if not any(old is gone for gone in same)]
        return tuple(old.item.receipt_id for old in same if old.item.receipt_id != item.receipt_id)

    def withdraw(self, receipt_id: str) -> bool:
        return bool(self._drop(held for held in self._held if held.item.receipt_id == receipt_id))

    def drop_stage(self, below_rev: int) -> tuple[str, ...]:
        # held stage-lifetime items of older stages
        return self._drop(held for held in self._held
                          if held.item.directive.lifetime == "stage" and held.item.stage_rev < below_rev)

    def drop_task(self, task_id: str, below_rev: int) -> tuple[str, ...]:
        return self._drop(held for held in self._held if held.item.directive.task_id == task_id
                          and (held.item.directive.task_rev or 0) < below_rev)

    def fresh_words(self, task_id: str, on: bool) -> None:
        # the caller said something new for this task: hold its answer
        """It ends by itself when the turn commits or the caller has settled, and the voice is not speaking."""
        (self._fresh.add if on else self._fresh.discard)(task_id)

    def replaced(self, now: float) -> None:
        # a ReplaceInstructions just left: start speech_after_replace_s
        self._replaced_at, self._busy_since_replace = now, False

    def due(self, floor: FloorState, now: float) -> tuple[Release, ...]:
        self._settle_waits(floor, now)
        ready = [held for held in self._held if self._ready(held, floor, now)]
        out = [[held] for held in ready if held.item.kind in _FIRST]
        correct = [[held] for held in ready if held.item.kind is Kind.CORRECT]   # asks to speak: after the notes (rule 4)
        notes = [held for held in ready if held.item.kind is Kind.NOTE]
        rules = [held for held in ready if held.item.kind in _RULES]
        stage = [held for held in rules if held.item.plan.route in (Route.REPLACE, Route.LOCAL)]
        merged = [held for held in rules if held.item.plan.route is Route.RULE]
        facts = [held for held in rules if held.item.plan.route is Route.FACT]
        merged.sort(key=lambda held: held.item.kind is not Kind.STAGE)           # stable: the stage note leads
        # the text a replacement brings must not be overtaken by a request to speak (rule 9)
        spoken = [] if any(held.item.plan.route is Route.REPLACE for held in stage) and self._after_replace_s else (
            self._one_line(ready))
        leaving = [*_flat(out), *_flat(correct), *notes, *rules, *spoken]
        if (any(held.item.plan.route not in (Route.CLIP, Route.LOCAL) for held in leaving)
                and floor.floor not in (Floor.CALLER, Floor.UNDECIDED) and not floor.ack_owed):
            riding = [held for held in self._held if held.riding]
            notes += [held for held in riding if held.item.kind is Kind.NOTE]
            facts += [held for held in riding if held.item.kind in _RULES and not floor.speech_owed]
        notes, facts = self._in_order(notes), self._in_order(facts)
        if spoken and spoken[0].item.plan.route is Route.WORK_ANSWER:
            work_id = spoken[0].item.directive.work_id
            spoken = [*(held for held in self._held if held.item.plan.route is Route.OPEN_CALL
                        and held.item.directive.work_id == work_id), *spoken]
        elif self._unordered and (line := correct[0] if correct else spoken) and line[0].item.plan.route is Route.SPEECH:
            line[:0], notes, facts = [*notes, *facts], [], []                    # one message, or they could be reordered
        for group in (notes, stage, merged, facts):
            out += [part for part in ([held for held in group if not held.forced], [held for held in group if held.forced])
                    if part]
        out += [group for group in (*correct, spoken) if group]
        released = _flat(out)
        self._held = [held for held in self._held if not any(held is gone for gone in released)]
        for held in self._held:
            if any(held is one for one in ready):
                held.waits_for = "another line first" if spoken else "instructions just replaced"
        return tuple(Release(tuple(held.item for held in group), any(held.forced for held in group),
                             next((held.waits_for for held in group if held.waits_for), "")) for group in out)

    def expired(self, now: float) -> tuple[str, ...]:
        # items whose slot says at_cap="expire"
        return self._drop(held for held in self._held
                          if held.slot is not None and held.slot.at_cap == "expire" and held.capped(now))

    def waiting_for(self, receipt_id: str) -> str | None:
        return next((held.waits_for or None for held in self._held if held.item.receipt_id == receipt_id), None)

    @property
    def pending(self) -> tuple[Pending, ...]:
        return tuple(held.item for held in self._held)

    # ---- one item ----
    def _ready(self, held: _Held, floor: FloorState, now: float) -> bool:
        """May it leave now, by its slot and by the rules across kinds? Notes what it waits for."""
        item, slot = held.item, held.slot
        held.forced = held.riding = False
        if slot is not None and item.plan.route is Route.FACT:                   # rule of the write gate: every caller word
            held.since = max(held.since, now - floor.since_caller_text_s)        # restarts the clock of a fact
        where, waits, at_cap = _floor_of(item, floor), "", False
        if item.plan.route is Route.OPEN_CALL:
            held.waits_for = "the answer to the open call"
            return False
        if slot is not None and where not in slot.send_in:
            waits = _WAITS[where]
            if where in slot.hold_in:
                held.since, held.riding = now, True
            else:
                at_cap = slot.at_cap == "send" and held.capped(now)
            if not at_cap:
                held.waits_for = waits
                return False
        blocked = self._blocked(held, floor, capped=False)
        if blocked and not (slot is not None and held.capped(now) and not self._blocked(held, floor, capped=True)):
            held.waits_for = blocked
            return False
        held.waits_for = waits or blocked or held.waits_for
        held.forced = at_cap or bool(blocked)
        return True

    def _blocked(self, held: _Held, floor: FloorState, *, capped: bool) -> str:
        """The rules across kinds (6.4). Returns what the item has to wait for, or an empty string. `capped`: its cap has
        passed, which some of the rules respect."""
        item, kind = held.item, held.item.kind
        d, route = item.directive, item.plan.route
        if kind in _STEPS:
            return ""                                      # a step of the sequence that owns the claim
        clip = route is Route.CLIP
        # 7: nothing is asked to speak into a closed gate, and two recordings never overlap
        if kind in _SPOKEN and (floor.gate == "exclusive" if clip else floor.gate != "open"):
            if not clip or item.plan.slot is not None:
                return "gate closed"
        if item.plan.slot is None:
            return ""                                      # when="now"
        bound = route is Route.WORK_ANSWER
        # 1: protect the voice's own acknowledgement
        if floor.ack_owed and not (bound and d.work_id == floor.ack_owed_for) and not (
                capped and (kind in _RULES or clip)):
            return "acknowledgement owed"
        # 2: one prompt to speak at a time. The waiting clip bounds the silence, so it does not wait for speech
        waiting_clip = clip and d.source == "runtime" and d.key == "waiting"
        if floor.speech_owed and (kind in _SPOKEN or kind in _RULES) and not bound and not (clip and capped or waiting_clip):
            return "speech owed"
        # 8: an answer that the caller's newest words may have made stale; while the caller talks they may still be unknown
        if kind is Kind.ANSWER and not capped:
            if d.task_id in self._fresh:
                return "new caller words"
            if floor.floor is Floor.CALLER:
                return _WAITS[Floor.CALLER]
        # 9: a request must not be answered under the old instructions
        if kind in _SPOKEN and not clip and self._replaced_at is not None:
            return "instructions just replaced"
        return ""

    def _settle_waits(self, floor: FloorState, now: float) -> None:
        """End the two waits that end by themselves: fresh caller words, and a replacement that is still on its way."""
        quiet = min(floor.caller_quiet_s, floor.since_caller_text_s)
        if not floor.model_speaking and (                  # "let me check that" may still end in a hand-off for the words
                floor.turn in ("committed", "settled") or (not floor.caller_talking and quiet >= self._reply_grace_s)):
            self._fresh.clear()
        if self._replaced_at is not None:
            self._busy_since_replace |= floor.model_idle is False
            if (self._busy_since_replace and floor.model_idle) or now - self._replaced_at >= self._after_replace_s:
                self._replaced_at = None

    # ---- several items ----
    def _one_line(self, ready: list[_Held]) -> list[_Held]:
        """At most one line to be spoken in one step: by priority, then first in first out."""
        lines = [held for held in ready if held.item.kind in _SPOKEN]
        return [min(lines, key=_rank)] if lines else []

    def _in_order(self, group: list[_Held]) -> list[_Held]:
        return [held for held in self._held if any(held is one for one in group)]

    def _drop(self, gone: Iterable[_Held]) -> tuple[str, ...]:
        dropped = list(gone)
        self._held = [held for held in self._held if not any(held is one for one in dropped)]
        return tuple(held.item.receipt_id for held in dropped)


def _flat(groups: list[list[_Held]]) -> list[_Held]:
    return [held for group in groups for held in group]


def _rank(held: _Held) -> tuple[bool, bool, int]:
    """A recording that takes the floor at its cap, then what was asked for "now", then the priority of the kind."""
    takes_floor = held.forced and held.item.plan.route is Route.CLIP
    return not takes_floor, held.slot is not None, _PRIORITY[held.item.kind]


def _floor_of(item: Pending, floor: FloorState) -> Floor:
    """For a fact, VOICE means that the model is speaking: while only a recording plays, the line is quiet for it."""
    if (item.plan.route is not Route.FACT or floor.floor is not Floor.VOICE or floor.model_speaking
            or floor.model_idle is False):
        return floor.floor
    return Floor.WORKING if floor.work_open else Floor.QUIET


def _key(directive: Directive) -> tuple[object, ...] | None:
    """What a newer directive must match to take the place of a held one: the class and the key. Progress is one line per
    task, and there is one state card and one stage note."""
    if isinstance(directive, StateCard | StageNote):
        return (type(directive),)
    if directive.key is not None:
        return type(directive), directive.key
    return (ProgressNote, None, directive.task_id) if isinstance(directive, ProgressNote) else None
