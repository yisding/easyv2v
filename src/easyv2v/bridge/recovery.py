"""Hand-offs that never came."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from easyv2v import text as words
from easyv2v.events import ClaimUnbacked, HandoffRecovered, Problem, PromiseUnbacked
from easyv2v.steering.directives import Correct, conveys
from easyv2v.types import TaskStatus, Told

if TYPE_CHECKING:
    from easyv2v.bridge.bridge import Bridge
    from easyv2v.bridge.ledger import TaskLedger
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import WorkCall
    from easyv2v.profiles import Profile
    from easyv2v.session.ports import Runtime
    from easyv2v.types import Turn
    from easyv2v.view import ConversationView

_OFTEN = 5                                                 # a warning when more than one caller turn in five is recovered
_OFFERED = frozenset({Told.SENT, Told.HEARD, Told.CUT_OFF})
# Only a greeting or thanks. Other languages: is_backchannel() alone decides rule 1.
_SMALL_TALK = {"en": frozenset({"hello", "hi", "hey", "hi there", "hello there", "good morning", "good afternoon",
                                "good evening", "thanks", "thank you", "thank you very much", "thanks a lot", "many thanks",
                                "okay thanks", "ok thanks", "okay thank you", "great thanks", "great thank you"})}
_NOT_DONE = "That has not been done so far. Say so, and say that you will tell them when it is confirmed."


class Recovery:
    """The missed hand-off sweep. The ONLY owner of promise and claim decisions and of their events."""
    def __init__(self, ledger: TaskLedger, bridge: Bridge, row: ModelRow, profile: Profile, language: str,
                 triage: Callable[[ConversationView], bool | Awaitable[bool]] | None, runtime: Runtime) -> None:
        self._ledger = ledger
        self._bridge = bridge
        self._language = language
        self._triage = triage
        self._runtime = runtime
        self._on = profile.recover_handoffs and row.behaviour.recover_handoffs.value
        self._every_turn = row.behaviour.work_from_transcript.value
        self._correct = profile.on_false_claim == "correct"
        self._phrases: list[tuple[float, str]] = []        # promises and claims since the last exchange: when, what
        self._turns = 0
        self._recovered: list[tuple[str, int]] = []        # task, and how many hand-offs it had when a rule fired
        self._warned = False

    def on_caller_settled(self, view: ConversationView, now: float) -> None:
        """Rules 1, 2 and 4 (6.7). On duplex: every caller turn that is not a backchannel is a task."""
        self._warn_if_often()
        self._turns += 1
        turn = _newest_caller_turn(view)
        if not self._on or turn is None or not self._uncovered(turn):
            return
        open_id, asking = self._open_task(), self._asking()
        if self._every_turn and not asking:
            if words.is_backchannel(turn.text, self._language):
                return
            if open_id is None:
                self._bridge.start(turn.text, origin="transcript", optional=True, now=now)
            else:
                self._bridge.revise(open_id, now)
        elif open_id is None and not asking and not self._was_a_reply(turn) and self._answers_the_agent(view, turn):
            self._start("reply", turn, now)
        elif open_id is not None and words.correction_marker(turn.text, self._language):
            before = self._ledger.get(open_id).revision, len(self._ledger.all)
            self._bridge.revise(open_id, now)
            if (self._ledger.get(open_id).revision, len(self._ledger.all)) != before:
                self._fired(open_id, "correction")

    def on_exchange_settled(self, view: ConversationView, now: float) -> None:
        """Rules 3, 5 and 6."""
        turn = _newest_caller_turn(view)
        said = [phrase for at, phrase in self._phrases if turn is None or at >= turn.started_at]
        self._phrases.clear()
        if (turn is None or self._every_turn or self._asking() or not self._uncovered(turn) or self._small_talk(turn.text)
                or self._was_a_reply(turn)):
            return
        if self._open_task() is not None and words.status_question(turn.text, self._language):
            return
        if said:
            self._runtime.emit(PromiseUnbacked(text=said[0]))
            if self._on:
                self._start("promise", turn, now)
        elif self._on and self._triage is not None and self._open_task() is None:
            self._ask_triage(view, turn, now)
        else:
            self._runtime.journal("answered_by_voice", {"text": turn.text})

    def on_voice_utterance(self, text: str, heard: bool, now: float) -> None:
        """Remembers promise and claim phrases. A claim the caller heard, with no completed write behind it, is reported."""
        claim = words.claim_phrase(text, self._language)
        phrase = claim or words.promise_phrase(text, self._language)
        if phrase is not None:
            self._phrases.append((self._began(text, now), phrase))
        if claim is None or not heard or self._backed():
            return
        self._runtime.emit(ClaimUnbacked(text=text.strip()))
        if self._correct:
            self._runtime.issue(Correct(_NOT_DONE, source="runtime"))

    def covers(self, ev: WorkCall, now: float) -> str | None:
        """The recovered task a late hand-off belongs to: still open, and no new caller words since. `offset_ms` is a hint
        whose meaning is unverified, so it decides nothing. The bridge adopts by the same rule."""
        active = self._ledger.active
        if ev.kind != "handoff" or active is None or active.origin not in ("recovered", "transcript"):
            return None
        return None if self._bridge._words > self._bridge._built else active.id

    # ---- the rules ----
    def _began(self, text: str, now: float) -> float:
        """When the voice said this. A sentence the caller cut is reported after they began to speak, but it is no promise
        about their new words."""
        return next((turn.started_at for turn in reversed(self._runtime.view().turns)
                     if turn.who == "assistant" and turn.interrupted and text.strip() in f"{turn.text} {turn.unheard}"), now)

    def _asking(self) -> bool:
        """With a question open the caller's words are a reply to it. Only a correction in them (rule 4) is news."""
        return self._bridge._approvals.open_question is not None

    def _uncovered(self, turn: Turn) -> bool:
        """Has nothing taken these words over? Not a hand-off, not a start, not a revision."""
        bridge = self._bridge
        return bridge._brain is not None and (bridge._words > bridge._claimed or bridge._claimed_at < turn.started_at)

    def _was_a_reply(self, turn: Turn) -> bool:
        """Did these words answer a question of an approval? Then only a correction in them (rule 4) is news."""
        return self._bridge._words <= self._bridge._claimed and turn.started_at <= self._bridge._asked_until

    def _open_task(self) -> str | None:
        """The task a correction would change. It may be done, with its answer still held."""
        job = self._bridge._current()
        return None if job is None else job.id

    def _answers_the_agent(self, view: ConversationView, turn: Turn) -> bool:
        """Rule 2. Needs no word list: the last answer asked for something, or the voice ended its answer in a question."""
        last = next((task for task in reversed(self._ledger.all) if task.status not in (TaskStatus.NOISE, TaskStatus.STOPPED)),
                    None)
        if last is None or last.told not in _OFFERED:
            return False
        asked = self._bridge._question_at
        if asked is not None and asked[0] == last.id and asked[1] < turn.started_at:
            return True
        before = [item for item in view.turns if item.who == "assistant" and item.started_at < turn.started_at]
        if not before or not last.answer or words.trailing_question(before[-1].text, self._language) is None:
            return False
        return conveys(last.answer, language=self._language).match(before[-1].text)

    def _small_talk(self, text: str) -> bool:
        return (words.is_backchannel(text, self._language) or words.farewell(text, self._language)
                or words.normalise(text).replace(",", "") in _SMALL_TALK.get(self._language.split("-")[0], ()))

    def _backed(self) -> bool:
        """A completed write of the newest request stands behind the claim. With no request open or missed, any write of this
        call does: the voice may be repeating itself."""
        newest = next((task for task in reversed(self._ledger.all) if task.status is not TaskStatus.NOISE), None)
        waiting = self._ledger.active is not None or self._bridge._words > self._bridge._claimed
        behind = {newest.id, newest.parent} if waiting and newest is not None else {task.id for task in self._ledger.all}
        if waiting and self._ledger.active is None:
            return False                                   # the caller asked for something nobody took over
        return any(action.effect != "read" and action.status == "ok"
                   for task in self._ledger.all if task.id in behind for action in task.actions)

    def _start(self, rule: str, turn: Turn, now: float, *, optional: bool = False) -> None:
        open_id = self._open_task()
        if open_id is None:
            open_id = self._bridge.start(turn.text, origin="recovered", optional=optional, now=now)
        else:                                              # new speech for the open task
            self._bridge.revise(open_id, now)
        self._fired(open_id, rule)

    def _ask_triage(self, view: ConversationView, turn: Turn, now: float) -> None:
        assert self._triage is not None
        try:
            verdict = self._triage(view)
        except Exception as failure:
            self._triage_failed(failure)
            return
        if isinstance(verdict, Awaitable):
            self._runtime.spawn("recovery:triage", self._await_triage(verdict, turn))
        elif verdict:
            self._start("triage", turn, now, optional=True)

    async def _await_triage(self, verdict: Awaitable[bool], turn: Turn) -> None:
        try:
            wanted = await verdict
        except Exception as failure:
            self._triage_failed(failure)
            return
        if wanted and self._uncovered(turn) and self._open_task() is None:       # a hand-off may have come meanwhile
            self._start("triage", turn, self._runtime.now, optional=True)

    def _triage_failed(self, failure: Exception) -> None:
        self._runtime.emit(Problem(code="triage_failed", message=f"triage= raised {failure!r}", fatal=False))

    def _fired(self, task_id: str, rule: str) -> None:
        self._runtime.emit(HandoffRecovered(task_id=task_id, rule=rule, cause=task_id))
        self._recovered.append((task_id, len(self._ledger.get(task_id).provider_ids)))

    def _warn_if_often(self) -> None:
        """Looks at the turns before this one: until the caller speaks again, a late hand-off is still adopted."""
        never = sum(len(self._ledger.get(id).provider_ids) <= had for id, had in self._recovered)
        if self._warned or self._turns < _OFTEN or never * _OFTEN <= self._turns:
            return
        self._warned = True
        late = len(self._recovered) - never
        self._runtime.emit(Problem(
            code="recovery_often", fatal=False,
            message=f"{never} of {self._turns} caller turns were never handed over by the voice model"
                    f"{f' ({late} more were handed over late)' if late else ''}. The delegation wording is the usual cause: "
                    "run `easyv2v explain never-handed-over`"))


def _newest_caller_turn(view: ConversationView) -> Turn | None:
    return next((turn for turn in reversed(view.turns) if turn.who == "caller" and turn.text.strip()), None)
