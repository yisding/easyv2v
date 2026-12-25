"""From a hand-off by the voice to a run of the agent, and back."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

from easyv2v import text as words
from easyv2v.brains.protocol import Answer, Progress
from easyv2v.events import HandoffAdopted, HandoffIgnored, Problem, StaleResultDropped, TaskChanged
from easyv2v.models.protocol import AnswerWork
from easyv2v.prompts import text as wrap
from easyv2v.session.ports import BrainUpdate
from easyv2v.tools import ToolRefused
from easyv2v.types import TaskStatus, Told
from easyv2v.view import bind_call, unbind_call

if TYPE_CHECKING:
    from easyv2v.brains.protocol import (
        Brain,
        BrainEvent,
        BrainTask,
        BrainThread,
        Question,
        Reply,
        ToolGateway,
    )
    from easyv2v.bridge.approvals import Approvals
    from easyv2v.bridge.gateway import Gateway
    from easyv2v.bridge.ledger import TaskLedger
    from easyv2v.bridge.request import RequestBuilder
    from easyv2v.bridge.results import Results, Why
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import WorkCall, WorkWithdrawn
    from easyv2v.profiles import BridgePolicy, Patience
    from easyv2v.session.ports import Runtime
    from easyv2v.steering.stages import StageDecision
    from easyv2v.types import ActionRecord, TaskRecord
    from easyv2v.view import CallHandle

_ENDED = frozenset({TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.STOPPED, TaskStatus.NOISE})
_HAPPENED = frozenset({"ok", "unknown", "running"})        # a write that is, or may be, true in the world
_TRAILING_S = 0.5                                          # caller audio may outlast the transcript of a reply by this
_ENDING_S = 10.0                                           # how long the caller waits for a run or a write that should end
_FILLERS = frozenset({"no", "please", "ok", "okay"})       # "no, stop please" is only a stop phrase


@dataclass(slots=True, eq=False)
class _Job:
    """What the bridge knows about a task beside its record."""
    id: str
    kind: Literal["agent", "tool"]
    arrived: float                                         # when the newest hand-off or revision came in
    phase: Literal["settling", "ready", "running", "over"] = "settling"
    optional: bool = False
    provider_request: str | None = None
    replaces: str | None = None
    steer: bool = False                                    # give the revision to the run in progress
    turns: int = 0                                         # length of the transcript its newest request was built from
    left: float = 0.0                                      # of the deadline
    counting: float | None = None                          # since when the deadline runs; None: paused
    calls: dict[str, bool] = field(default_factory=dict)   # voice-called tools that have not ended: has it begun?
    late: list[tuple[str, bool]] = field(default_factory=list)     # their results that came after the receipt


@dataclass(slots=True, eq=False)
class _Run:
    """One run of the agent. `revision` is its lease: it moves when the agent accepts a steer."""
    task_id: str
    revision: int
    tools: ToolGateway
    name: str
    begun: bool = False                                    # a task cancelled before its first step runs nothing at all
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    awaited: bool = False                                  # the next request waits for its end
    abandoned: bool = False                                # it did not end; nothing it says counts any more


@dataclass(slots=True, eq=False)
class _Replied:
    """The last caller words were the reply to a question of this task."""
    task_id: str
    kind: str                                              # "yes", "no" or "text"
    words: int                                             # Bridge._words at that time
    until: float                                           # when the last piece of the reply came


@dataclass(slots=True, eq=False)
class _Second:
    """A hand-off that arrived during a task, waiting for the words it may be about."""
    call: WorkCall
    arrived: float


@dataclass(frozen=True, slots=True, eq=False)
class _Ready:
    """The answer of one call of a group, before we know how it leaves."""
    alone: Callable[[], object]                            # by itself, with a receipt
    work: Callable[[], AnswerWork]                         # as part of a batch
    without: Callable[[], object] = lambda: None           # the call is gone or belongs to another task: tell it anyway
    ahead: Callable[[Sequence[str]], Sequence[AnswerWork]] = lambda batch: ()      # closes that go first in the batch


@dataclass(slots=True, eq=False)
class _Group:
    """Provider calls whose answers share one wire message."""
    name: str                                              # its timers are named after the first call
    ids: list[str]
    join_until: float
    ready: dict[str, _Ready] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _ToolEnd:
    """Travels in Answer.data: which voice-called tool ended."""
    work_id: str
    ok: bool = False
    cancelled: bool = False


class Bridge:
    """Hand-off intake, settling, adoption, revision, run supervision, stop, deadline. Exactly one close per provider id."""
    def __init__(self, ledger: TaskLedger, gateway: Gateway, results: Results, approvals: Approvals,
                 requests: RequestBuilder, brain: Brain | None, row: ModelRow, policy: BridgePolicy,
                 runtime: Runtime) -> None:
        self._ledger = ledger
        self._gateway = gateway
        self._results = results
        self._approvals = approvals
        self._requests = requests
        self._brain = brain
        self._behaviour = row.behaviour
        self._policy = policy
        self._runtime = runtime
        # Set by the session after construction, where they differ from these.
        self.patience: Patience = "normal"
        self.language = "en"
        self._function_calls = row.capabilities.work == "function_call"
        # A receipt closes a call, so it needs another way to deliver the answer later. Duplex has none.
        inline = row.behaviour.inline_answer_s.value
        self._inline = inline if self._function_calls and row.behaviour.untrusted_unprompted_via.value != "none" else None
        self._thread: BrainThread | None = None
        self._memory: dict[str, Any] = {}
        self._run: _Run | None = None
        self._jobs: dict[str, _Job] = {}
        self._last: _Job | None = None                     # the job that ended last
        self._closing = False
        self._seen: set[str] = set()                       # every provider id that ever arrived
        self._groups: dict[str, _Group] = {}               # provider id -> its open group
        self._second: _Second | None = None
        # caller words
        self._words = 0                                    # fragments that say something new
        self._built = 0                                    # ... of these the newest request was built from
        self._claimed = 0                                  # ... of these a hand-off, a start or a revision took over
        self._claimed_at = float("-inf")
        self._new_text = ""                                # the fragments since the newest request
        self._words_at = float("-inf")                     # when the newest fragment came
        self._utterance, self._utterance_from = "", float("-inf")
        self._stopping = False                             # a partial began with a stop phrase
        self._asked_until = float("-inf")                  # when the last question to the caller was closed
        self._replied: _Replied | None = None              # the task whose question took the last caller words
        self._taken_over: tuple[str, float] | None = None  # the task that recovery gave the last caller words to, and when
        self._question_at: tuple[str, float] | None = None         # the agent's last answer asked something: task, time
        approvals.on_asking = self._on_asking

    async def warm(self, conversation_id: str) -> None:
        """Opens the BrainThread while the call connects."""
        if self._brain is not None and self._thread is None:
            self._thread = await self._brain.open(conversation_id)

    # ---- hand-offs (6.6 steps 1 to 4) ----
    def on_work_call(self, ev: WorkCall, now: float) -> None:
        if ev.work_id in self._seen:                       # one record per provider id, however often it repeats
            return
        self._seen.add(ev.work_id)
        self._results._names[ev.work_id] = ev.tool
        if self._closing:
            self._answer_now(ev.work_id, wrap.NOTHING_ASKED, "silent")
            return
        self._join_group(ev, now)
        if ev.kind == "tool":
            if not self._repeats_the_asked(ev, now):
                self._start_tool(ev, now)
            return
        if self._brain is None:
            self._no_agent(ev)
            return
        self._decide_second(now)                           # the one before it waits no longer
        job, asking = self._current(), self._approvals.open_question is not None
        if not (asking and words.correction_marker(self._runtime.view().last_caller, self.language)):
            self._claim(now)                               # else recovery revises the task when the caller has settled
        if asking and job is not None:
            self._adopt(job, ev)
        elif job is None:
            if not self._repeats_the_last(ev, now):
                self._open(ev, now)
        elif job.phase in ("settling", "ready"):           # not running yet: the later hand-off knows more
            self._adopt(job, ev)
            job.phase = "settling"
            job.arrived = now
            self._results._begin(job.id, now)
            job.provider_request = ev.request or job.provider_request
            self._settle(job, now)
        elif self._words > self._built:
            self._new_speech(job, ev, now)
        else:                                              # its words may still be on their way
            self._ledger.attach(job.id, ev.work_id)
            self._second = _Second(ev, now)
            self._settle_second(now)

    def on_work_withdrawn(self, ev: WorkWithdrawn, now: float) -> None:
        """The provider id dies, nothing is ever sent for it, and the task goes on."""
        self._seen.update(ev.work_ids)
        self._ids_gone(ev.work_ids, now)

    def _open(self, ev: WorkCall, now: float) -> None:
        record = self._take_id(ev.work_id, lambda: self._ledger.open(
            "", origin="handoff", provider_id=ev.work_id, stage_rev=self._runtime.view().stage_revision,
            parent=self._unheard_request(ev)))
        job = self._jobs[record.id] = _Job(record.id, "agent", now, provider_request=ev.request)
        self._results._begin(record.id, now)
        self._changed(record, "the voice handed over")
        self._settle(job, now)

    def _take_id(self, id: str, move: Callable[[], TaskRecord]) -> TaskRecord:
        """Give an id to another task. An answer of the task before it, held for this id, leaves in another way."""
        self._results._ids_gone([id])
        group = self._groups.get(id)
        ready = group.ready.pop(id, None) if group is not None else None
        record = move()
        if ready is not None:
            ready.without()
        return record

    def _no_agent(self, ev: WorkCall) -> None:
        record = self._ledger.open(ev.request or "", origin="handoff", provider_id=ev.work_id,
                                   stage_rev=self._runtime.view().stage_revision)
        self._changed(self._ledger.set_status(record.id, TaskStatus.FAILED, answer=wrap.NO_BACKEND), "there is no agent")
        self._leave_group(ev.work_id)
        self._answer_now(ev.work_id, wrap.NO_BACKEND, "spoken")

    def _adopt(self, job: _Job, ev: WorkCall) -> None:
        self._ledger.attach(job.id, ev.work_id)
        self._runtime.emit(HandoffAdopted(task_id=job.id, provider_id=ev.work_id, cause=job.id))

    def _repeats_the_last(self, ev: WorkCall, now: float) -> bool:
        """The same function call again, the reply to a question, or words that recovery already gave to a task, handed over
        after the task has ended and with no new caller words: nothing runs twice."""
        last = self._reply_task(now) or self._same_request(ev) or self._recovered_task(now)
        if last is None or self._has_words():
            return False
        self._adopt(self._jobs[last], ev)
        self._leave_group(ev.work_id)
        self._results.close_silently(ev.work_id, wrap.REVISED, now)
        return True

    def _repeats_the_asked(self, ev: WorkCall, now: float) -> bool:
        """The voice calls the tool again that the caller has just said yes or no to. In the task that runs it the gateway
        replays it; anywhere else it would be a new call with a new question."""
        last, active = self._reply_task(now), self._ledger.active
        if last is None or (active is not None and active.id == last and self._jobs[last].kind == "tool"):
            return False
        key = self._gateway._entry(last, 0, "voice", ev.tool or "", ev.arguments, "").call.idempotency_key
        if all(action.key != key for action in self._ledger.get(last).actions):
            return False                                   # another tool, or other arguments: the next step, not a repeat
        self._adopt(self._jobs[last], ev)
        self._results.close_silently(ev.work_id, wrap.REVISED, now)
        group = self._groups.get(ev.work_id)
        if group is not None:
            self._try_group(group, now)
        return True

    def _reply_task(self, now: float) -> str | None:
        """The task whose question took the newest caller words, while the caller has said nothing since."""
        replied = self._replied
        if replied is None or not self._still_the_reply(replied):
            return None
        return replied.task_id if self._quiet_since(replied.until, now) else None

    def _recovered_task(self, now: float) -> str | None:
        return self._taken_over[0] if self._taken_over is not None and self._quiet_since(self._taken_over[1], now) else None

    def _quiet_since(self, at: float, now: float) -> bool:
        """No caller audio since: there may be words in it that we never get."""
        return now - self._runtime.floor().caller_quiet_s <= at + _TRAILING_S

    def _still_the_reply(self, replied: _Replied) -> bool:
        newest = max((turn.started_at for turn in self._runtime.view().turns if turn.who == "caller"), default=float("inf"))
        return self._words <= replied.words and newest <= replied.until

    def _ends_the_reply(self, replied: _Replied, text: str, now: float) -> bool:
        """Transcripts lag: the question may close on "yes" before " please" or " go ahead" of the same turn has arrived.
        Words that say something else are new."""
        if not self._still_the_reply(replied) or words.correction_marker(text, self.language):
            return False
        verdict = words.yes_no(text, self.language)
        if verdict != replied.kind and (verdict == "no" or words.has_content_word(text, self.language)):
            return False
        replied.until = now
        return True

    def _same_request(self, ev: WorkCall) -> str | None:
        last = self._last
        if last is None or not ev.request or last.provider_request is None or last.kind != "agent":
            return None
        return last.id if words.normalise(ev.request) == words.normalise(last.provider_request) else None

    def _unheard_request(self, ev: WorkCall) -> str | None:
        """The caller asks again for what they were not told yet: its writes are replayed. After an answer that was heard the
        same words are a new order."""
        last = self._same_request(ev)
        return last if last is not None and self._ledger.get(last).told is not Told.HEARD else None

    # ---- settling (6.6 step 2) ----
    def _settle(self, job: _Job, now: float) -> None:
        """Ready when the transcript has gone quiet or settle_ms has passed. With no words at all by then: the provider's own
        text, else wait for some until empty_handoff_s, else it was noise."""
        due = self._settle_due(job.arrived)
        has_words = self._has_words() or self._ledger.get(job.id).origin == "follow_up"        # opened with its words
        if not has_words:
            longest = job.arrived + self._settle_s
            due = longest if job.provider_request else max(longest, job.arrived + self._behaviour.empty_handoff_s.value)
        if _reached(due, now):
            if has_words or job.provider_request:
                self._ready(job, now)
            else:
                self._noise(job, now)
        else:
            self._runtime.arm(f"bridge:settle:{job.id}", due - now)

    def _settle_due(self, arrived: float) -> float:
        quiet = max(self._words_at, arrived) + self._behaviour.settle_quiet_ms.value / 1000
        return min(arrived + self._settle_s, quiet)

    @property
    def _settle_s(self) -> float:
        by_patience = self._behaviour.settle_ms.value
        return float(by_patience.get(self.patience, by_patience["normal"])) / 1000

    def _has_words(self) -> bool:
        """Caller words no run was given. Words that answered a question are in the transcript but were never forwarded."""
        return self._words > self._built and self._requests.newer_than_last_run(self._runtime.view())

    def _noise(self, job: _Job, now: float) -> None:
        record = self._ledger.set_status(job.id, TaskStatus.NOISE)
        self._changed(record, "a hand-off with no words")
        self._finish(job)
        for id in self._results._open_ids(job.id):
            self._leave_group(id)
            self._results.close_silently(id, wrap.NOTHING_ASKED, now)
            self._runtime.emit(HandoffIgnored(provider_id=id, why="no caller words came with it", cause=job.id))
        self._pump(now)

    def _settle_second(self, now: float) -> None:
        """Wait for the words of a hand-off that arrived during a task. None: it is the same request again."""
        second = self._second
        if second is None:
            return
        due = self._settle_due(second.arrived) if self._words > self._built \
            else second.arrived + self._settle_s
        if _reached(due, now):
            self._decide_second(now)
        else:
            self._runtime.arm("bridge:second", due - now)

    def _decide_second(self, now: float) -> None:
        second, self._second = self._second, None
        self._runtime.disarm("bridge:second")
        if second is None:
            return
        job, id = self._current(), second.call.work_id
        if self._words > self._built:
            if job is None:                                # its task has ended, and it was for something new
                self._open(second.call, now)
            else:
                self._new_speech(job, second.call, now)
            return
        owner = next((task for task in self._ledger.all if id in task.provider_ids), None)
        if owner is not None:
            self._runtime.emit(HandoffAdopted(task_id=owner.id, provider_id=id, cause=owner.id))
        if owner is None or owner.id not in self._jobs or self._jobs[owner.id].phase == "over":
            self._spare(id, now)

    def _spare(self, id: str, now: float) -> None:
        """A hand-off for a task that has ended. Its outcome may leave through this id; if not, close it."""
        group = self._groups.get(id)
        if not self._results._answers(id) and not (group is not None and id in group.ready):
            self._leave_group(id)
            self._results.close_silently(id, wrap.REVISED, now)

    # ---- what the caller says (6.6 steps 4 and 6) ----
    def on_caller_words(self, text: str, started_at: float, voiced: bool, now: float) -> None:
        if started_at != self._utterance_from:
            self._utterance, self._utterance_from = "", started_at
        self._utterance += text
        if self._stopping and not self._only_a_stop(self._utterance):
            self._stopping = False                         # "stop by the shop on Friday"
            self._gateway.unblock_writes("stop_phrase")
        self._words_at = now
        if self._replied is not None and self._ends_the_reply(self._replied, text, now):
            self._runtime.journal("late_words", {"task_id": self._replied.task_id, "text": text}, cause=self._replied.task_id)
            return
        job = self._current()
        waiting = job is None or job.phase == "settling" or self._second is not None
        if job is not None and not waiting and not voiced:         # no caller audio since the hand-off
            follow_up = self._follow_up_in_line()          # the newest words that were handed over are its words
            owner = job.id if follow_up is None else follow_up.id
            self._runtime.journal("late_words", {"task_id": owner, "text": text}, cause=owner)
            if follow_up is not None:
                self._ledger.set_request(owner, self._ledger.get(owner).request + text)
                if follow_up.phase == "settling":
                    self._settle(follow_up, now)
            elif self._words <= self._built:
                self._requests._late(self._runtime.view())
            return                                         # they belong to the words the hand-off was for
        self._words += 1
        self._new_text += text
        if job is not None and job.phase == "settling":
            self._claim(now)
            self._settle(job, now)
        elif self._second is not None:
            self._claim(now)
            self._settle_second(now)

    def on_utterance_end(self, text: str, started_at: float, now: float) -> None:
        if self._stopping:
            if self._only_a_stop(text):
                self._arm_stop()
                return
            self._stopping = False
            self._gateway.unblock_writes("stop_phrase")
        job = self._current()
        newest = self._follow_up_in_line() or job
        if newest is not None and started_at <= newest.arrived:
            self._results._begin(newest.id, now)           # it was handed over before the caller had finished
        if (job is not None and job.phase in ("ready", "running") and self._second is None and self._words > self._built
                and started_at <= job.arrived):
            self._new_speech(job, None, now)               # the hand-off came before the caller had finished

    def _arm_stop(self) -> None:
        """Counted from the end of the caller's sound; the transcript may come later."""
        quiet = self._runtime.floor().caller_quiet_s
        self._runtime.arm("bridge:stop_settle", max(0.0, self._policy.stop_settle_ms / 1000 - quiet))

    def on_stop_phrase(self, text: str, now: float) -> None:
        """No NEW write from this instant. The Core has already stopped the sound and emits StopPhrase."""
        self._gateway.block_writes("stop_phrase", now + self._policy.write_settle_s)
        self._stopping = self._approvals.open_question is None     # with a question open it is an answer: no
        if not self._stopping or self._runtime.floor().caller_talking:
            self._runtime.disarm("bridge:stop_settle")
        else:
            self._arm_stop()                               # the sound had ended before its transcript came

    def _only_a_stop(self, text: str) -> bool:
        core = " ".join(word for word in words.normalise(text).split() if word not in _FILLERS)
        phrases = self._policy.stop_phrases
        return "only" in (words.stop_phrase(text, self.language, phrases),
                          words.stop_phrase(core, self.language, phrases) if core else "none")

    def _new_speech(self, job: _Job, ev: WorkCall | None, now: float) -> None:
        """The table of 6.6 step 4."""
        if self._brain is None:
            return
        said, view = self._new_text, self._runtime.view()
        if ev is not None and ev.work_id not in self._ledger.get(job.id).provider_ids:
            self._take_id(ev.work_id, partial(self._ledger.attach, job.id, ev.work_id))
        if words.status_question(said, self.language) or (said.strip() and not words.has_content_word(said, self.language)):
            self._built, self._new_text = self._words, ""
            if ev is not None and job.phase == "over":     # the answer itself is on its way
                self._spare(ev.work_id, now)
            elif ev is not None:
                self._leave_group(ev.work_id)
                self._results.status(self._ledger.get(job.id), now)
            return
        if job.kind == "tool" or self._policy.new_speech == "queue" or self._ledger.write_admitted(job.id):
            self._follow_up(job, ev, said, now)
            return
        old = self._ledger.get(job.id)
        if old.status is TaskStatus.ASKING:
            self._approvals.close_all("superseded", now)
        self._results._forget(job.id)
        running = self._run is not None and self._run.task_id == job.id and job.phase == "running"
        job.steer = running and self._brain is not None and self._brain.info.steer
        request = self._requests._text(old, view) if old.origin != "app" else f"{old.request} ... {said.strip()}"
        self._ledger.revise(job.id, request or f"{old.request} ... {said.strip()}", provider_id=ev.work_id if ev else None)
        job.replaces = old.request or job.replaces
        job.provider_request = (ev.request if ev else None) or job.provider_request
        job.phase, job.arrived = "settling", now
        self._results._begin(job.id, now)
        self._pause(job)
        self._claim(now)
        if not job.steer:
            self._changed(self._ledger.set_status(job.id, TaskStatus.SETTLING), "the caller changed the request")
            self._cancel_run()
        else:
            self._changed(self._ledger.get(job.id), "the caller changed the request")
        self._settle(job, now)

    def _follow_up(self, job: _Job, ev: WorkCall | None, said: str, now: float) -> None:
        """A write may already be true in the world: the first request ends as it is, and the new words come next."""
        waiting = self._follow_up_in_line()
        if waiting is None:
            self._requests._taken = self._requests._seen   # the words of the first request stay with it
            record = self._ledger.open(said.strip(), origin="follow_up", provider_id=None, parent=job.id,
                                       stage_rev=self._runtime.view().stage_revision)
            waiting = self._jobs[record.id] = _Job(record.id, "agent", now, provider_request=ev.request if ev else None)
            self._results._begin(record.id, now)
            self._changed(record, f"next in line after {job.id}")
        if ev is not None:
            self._take_id(ev.work_id, partial(self._ledger.attach, waiting.id, ev.work_id))
        self._built, self._new_text = self._words, ""
        self._claim(now)
        self._results.progress(self._ledger.get(waiting.id), "next in line, after the request before it", now)
        waiting.phase, waiting.arrived = "settling", now
        self._settle(waiting, now)

    def _follow_up_in_line(self) -> _Job | None:
        return next((self._jobs[record.id] for record in self._ledger.queued if record.origin == "follow_up"), None)

    # ---- running the agent (6.6 step 3) ----
    def start(self, request: str, *, origin: str, optional: bool, now: float) -> str:
        """A task without a hand-off: recovery, app code, or a caller turn on duplex."""
        self._decide_second(now)
        record = self._ledger.open(request, origin=origin, provider_id=None, stage_rev=self._runtime.view().stage_revision)
        self._claim(now)
        self._results._begin(record.id, now)
        self._changed(record, f"started: {origin}")
        if self._brain is None or self._closing:
            self._changed(self._ledger.set_status(record.id, TaskStatus.FAILED, answer=wrap.NO_BACKEND), "there is no agent")
            return record.id
        job = self._jobs[record.id] = _Job(record.id, "agent", now, optional=optional)
        if origin in ("recovered", "transcript"):
            self._taken_over = record.id, now
        self._ready(job, now)
        return record.id

    def revise(self, task_id: str, now: float) -> None:
        """Recovery found that the caller corrected an open task. Nothing happens when a hand-off already took the words."""
        job = self._jobs.get(task_id)
        if job is None or job is not self._current() or job.phase == "settling":
            return
        view = self._runtime.view()
        if self._words <= self._built:                     # words that were read as the reply to a question
            if not self._requests.newer_than_last_run(view):
                return
            self._words, self._new_text = self._words + 1, view.last_caller
        self._new_speech(job, None, now)
        self._taken_over = (self._follow_up_in_line() or job).id, now

    def _ready(self, job: _Job, now: float) -> None:
        self._runtime.disarm(f"bridge:settle:{job.id}")
        job.phase = "ready"
        self._pump(now)

    def _pump(self, now: float) -> None:
        """Start the oldest open task if it is ready. One run at a time: a thread's memory is not safe for two writers."""
        head = self._ledger.active
        job = self._jobs.get(head.id) if head is not None else None
        if head is None or job is None or job.phase != "ready" or self._closing:
            return
        if self._run is not None:
            if not job.steer:                              # the old run is still ending
                if not self._run.awaited:
                    self._run.awaited = True
                    self._runtime.arm(f"bridge:ending:{self._run.name}", _ENDING_S)
                return
            job.phase, run = "running", self._run
            task = self._build(job)
            self._count(job, now)
            self._runtime.spawn(f"steer:{job.id}.{task.revision}", self._steer(run, job, task))
            return
        job.phase, job.steer = "running", False
        task = self._build(job)
        self._count(job, now)
        self._changed(self._ledger.set_status(job.id, TaskStatus.RUNNING), "the agent is working")
        run = _Run(job.id, task.revision, self._gateway.for_task(job.id, task.revision), f"task:{job.id}.{task.revision}")
        self._run = run
        self._runtime.spawn(run.name, self._drive(run, task))

    def _build(self, job: _Job) -> BrainTask:
        view = replace(self._runtime.view(), facts=self._runtime.call_handle().facts)      # these know which are shared
        record = self._ledger._at_stage(job.id, view.stage_revision)       # what the agent is told now
        earlier = self._ledger.get(record.parent).actions if record.parent else ()
        done = (*self._forgotten(record), *(action for action in (*earlier, *record.actions) if action.status in _HAPPENED))
        task = self._requests.build(record, view, provider_request=job.provider_request, optional=job.optional,
                                    replaces=job.replaces, already_done=done)
        job.turns = len(view.turns)
        self._built, self._new_text = self._words, ""
        self._ledger.set_request(job.id, task.request)     # the words may have grown since the task was opened
        return task

    def _forgotten(self, record: TaskRecord) -> list[ActionRecord]:
        """Writes of runs that were stopped or failed since the last one that the agent's thread remembers."""
        writes: list[ActionRecord] = []
        for task in self._ledger.all:
            job = self._jobs.get(task.id)
            if job is None or job.kind != "agent" or task.id in (record.id, record.parent):
                continue
            if task.status is TaskStatus.DONE:
                writes.clear()
            elif task.status in (TaskStatus.STOPPED, TaskStatus.FAILED):
                writes += [action for action in task.actions if action.effect != "read" and action.status in _HAPPENED]
        return writes

    async def _steer(self, run: _Run, job: _Job, task: BrainTask) -> None:
        try:
            taken = self._thread is not None and await self._thread.steer(task)
        except Exception as failure:
            self._problem("steer_failed", job.id, failure)
            taken = False
        if self._run is not run or job.phase != "running" or not self._ledger.is_current(job.id, task.revision):
            return                                         # it ended, or newer words came; both restart by themselves
        if taken:
            run.revision = task.revision
            cast("Any", run.tools).revision = task.revision        # now it may write again
        else:
            job.phase, job.steer = "ready", False
            self._cancel_run()
            if self._run is None:                          # it had not begun, so no end of it will start the next one
                self._pump(self._runtime.now)

    async def _drive(self, run: _Run, task: BrainTask) -> None:
        """One run. Posts what the agent yields under the lease of that moment, and always a last None."""
        run.begun = True
        context = _Context(self, run)
        token = bind_call(context.call)
        stream: AsyncIterator[BrainEvent] | None = None
        answered = False
        try:
            if self._thread is None:
                await self.warm(task.conversation_id)
            assert self._thread is not None
            stream = self._thread.run(task, context)
            async for update in stream:                    # to its natural end: an adapter commits its memory there
                if not answered:
                    self._post(run, update)
                answered = answered or isinstance(update, Answer)
            if not answered:
                self._post(run, RuntimeError("the agent ended without an answer"))
        except Exception as failure:
            if answered:
                self._problem("agent_failed", run.task_id, failure)
            else:
                self._post(run, failure)
        finally:
            unbind_call(token)
            close = getattr(stream, "aclose", None)
            try:
                if close is not None:
                    await close()                          # memory is rolled back once this returns
            finally:
                run.ended.set()
                self._post(run, None)

    def _post(self, run: _Run, update: BrainEvent | BaseException | None) -> None:
        if run.abandoned:
            return
        self._runtime.post(BrainUpdate(at=self._runtime.now, task_id=run.task_id, revision=run.revision, update=update))

    def _cancel_run(self) -> None:
        run = self._run
        if run is None:
            return
        self._runtime.cancel(run.name)
        if not run.begun:
            self._run = None
            run.ended.set()

    def _abandon(self, run: _Run) -> None:
        """A run that does not end must not block the call. The next one gets a new thread, because the memory of a thread
        is not safe for two writers, and is given the whole transcript."""
        run.abandoned, self._run = True, None
        self._runtime.cancel(run.name)
        self._runtime.emit(Problem(code="agent_slow_to_stop", fatal=False, cause=run.task_id,
                                   message=f"a run of the agent did not end within {_ENDING_S:g} s and was left behind"))
        thread, self._thread = self._thread, None
        self._requests._start_over()
        if thread is not None:
            self._runtime.spawn(f"bridge:close:{run.name}", self._close_behind(run, thread))

    async def _close_behind(self, run: _Run, thread: BrainThread) -> None:
        await run.ended.wait()
        try:
            await thread.aclose()
        except Exception as failure:
            self._problem("agent_failed", run.task_id, failure)

    def on_brain_update(self, task_id: str, revision: int, update: BrainEvent | BaseException | None, now: float) -> None:
        job = self._jobs.get(task_id)
        if job is None:
            return
        if isinstance(update, Answer) and isinstance(update.data, _ToolEnd):
            self._tool_ended(job, update.text, update.data, now)
        elif update is None:
            self._run_ended(job, revision, now)
        elif job.phase == "over" or not self._ledger.is_current(task_id, revision):
            if isinstance(update, Answer):
                self._runtime.emit(StaleResultDropped(task_id=task_id, revision=revision, cause=task_id))
        elif isinstance(update, Progress):
            self._results.progress(self._ledger.get(task_id), update.text, now)
        elif isinstance(update, Answer):
            self._answered(job, update, now)
        else:
            self._failed(job, update, now)

    def _run_ended(self, job: _Job, revision: int, now: float) -> None:
        run = self._run
        if run is not None and run.task_id == job.id:
            if not run.ended.is_set():
                return                                     # this is about the run before it, which was left behind
            self._runtime.disarm(f"bridge:ending:{run.name}")
            self._run = None
        if job.phase == "running" and self._ledger.get(job.id).status is not TaskStatus.STOPPING:
            if self._ledger.is_current(job.id, revision):
                self._failed(job, RuntimeError("the run was cancelled from outside"), now)
                return
            job.phase, job.steer = "ready", False          # it ended before it could take the newer revision
        self._try_stopped(job, now)
        self._pump(now)

    def _answered(self, job: _Job, answer: Answer, now: float) -> None:
        text = answer.text or (answer.exact.text if answer.exact else answer.next)
        status = TaskStatus.FAILED if answer.status == "failed" else TaskStatus.DONE
        record = self._ledger.set_status(job.id, status, answer=text)
        asked = answer.status == "needs_input" or answer.next or answer.missing
        self._question_at = (job.id, now) if asked else None
        self._changed(record, "the agent answered")
        self._finish(job)
        self._tell(job, answer, now)
        self._pump(now)

    def _failed(self, job: _Job, failure: BaseException, now: float) -> None:
        self._problem("agent_failed", job.id, failure)
        record = self._ledger.set_status(job.id, TaskStatus.FAILED)
        self._changed(record, f"the agent failed: {type(failure).__name__}")
        self._finish(job)
        if job.optional and not self._ledger.write_admitted(job.id):
            self._tell(job, Answer("", status="nothing_to_do"), now)       # nobody may have asked for anything
        else:
            self._tell(job, "failed", now)
        self._pump(now)

    def _finish(self, job: _Job) -> None:
        """The task has ended: the next request starts after its words."""
        job.phase = "over"
        self._last = job
        self._pause(job)
        self._runtime.disarm(f"bridge:settle:{job.id}")
        self._runtime.disarm(f"bridge:stopping:{job.id}")
        if job.kind == "agent" and self._ledger.get(job.id).status is TaskStatus.DONE:
            self._requests.mark_ran(job.turns)

    # ---- stop and deadline (6.6 step 6) ----
    def stop(self, reason: str, now: float) -> bool:
        """STOPPING now, STOPPED when the run and every admitted write have ended, or have had their time. Follow-ups are
        dropped."""
        record = self._ledger.active
        if record is None:
            return False
        for waiting in self._ledger.queued:
            beside = self._jobs.get(waiting.id)
            if beside is not None and beside.kind == "tool" and self._ledger.write_admitted(waiting.id):
                if waiting.status is not TaskStatus.STOPPING:      # its write goes on, and the caller hears what became of it
                    self._halt(beside, TaskStatus.STOPPING, reason, now)
                    self._try_stopped(beside, now)
                continue
            self._changed(self._ledger.set_status(waiting.id, TaskStatus.STOPPED), reason)
            for id in self._results._open_ids(waiting.id):
                self._leave_group(id)
                self._results.close_silently(id, wrap.REVISED, now)
            if beside is not None:
                for id in beside.calls:                    # a tool the voice called beside the agent stops with it
                    self._runtime.cancel(f"tool:{id}")
                self._finish(beside)
        job = self._jobs.get(record.id)
        if job is None or record.status is TaskStatus.STOPPING:
            return True
        self._halt(job, TaskStatus.STOPPING, reason, now)
        self._requests._take(self._runtime.view())
        self._built, self._new_text = self._words, ""
        self._claim(now)
        if not self._try_stopped(job, now) and self._ledger.get(job.id).status is TaskStatus.STOPPING:
            self._results._say_status(self._ledger.get(job.id), wrap.stopping(job.id), True)
        self._pump(now)
        return True

    def _halt(self, job: _Job, status: TaskStatus, why: str, now: float) -> TaskRecord:
        """End the lease, then the run. An admitted write is shielded and goes on."""
        self._results._forget(job.id)
        if self._ledger.get(job.id).status is TaskStatus.ASKING:
            self._approvals.close_all("closed" if self._closing else "superseded", now)
        self._ledger.revise(job.id, self._ledger.get(job.id).request)
        record = self._ledger.set_status(job.id, status)
        job.phase = "running"                              # nothing is left to settle or to start
        self._pause(job)
        self._runtime.disarm(f"bridge:settle:{job.id}")
        if self._run is not None and self._run.task_id == job.id:
            self._cancel_run()
        if status is TaskStatus.STOPPING and not self._closing:
            self._runtime.arm(f"bridge:stopping:{job.id}", _ENDING_S)
        for id, begun in list(job.calls.items()):
            self._runtime.cancel(f"tool:{id}")
            if not begun:
                del job.calls[id]
        self._changed(record, why)
        return record

    def _try_stopped(self, job: _Job, now: float) -> bool:
        if self._ledger.get(job.id).status is not TaskStatus.STOPPING:
            return False
        running = self._run is not None and self._run.task_id == job.id
        if running or job.calls or self._ledger.write_in_flight(job.id):
            return False
        self._stopped(job, "the run has ended", now)
        return True

    def _stopped(self, job: _Job, why: str, now: float) -> None:
        self._changed(self._ledger.set_status(job.id, TaskStatus.STOPPED), why)
        self._finish(job)
        if not self._closing:                              # at teardown nobody is told any more
            self._tell(job, "stopped", now)

    def _stop_waiting(self, job: _Job, now: float) -> None:
        """A run or a write that hangs is not waited for: the caller is told what is known, and can ask for something else."""
        if self._closing or self._ledger.get(job.id).status is not TaskStatus.STOPPING:
            return
        if self._run is not None and self._run.task_id == job.id:
            self._abandon(self._run)
        job.calls.clear()
        self._stopped(job, "it did not end in time", now)
        self._pump(now)

    def on_tool_done(self, task_id: str, call_id: str, now: float) -> None:
        """A shielded write ended; that may complete a stop."""
        job = self._jobs.get(task_id)
        if job is not None and self._try_stopped(job, now):
            self._pump(now)

    def _deadline(self, job: _Job, now: float) -> None:
        if job.phase == "over":
            return
        self._halt(job, TaskStatus.FAILED, "the deadline passed", now)
        self._finish(job)
        self._requests._take(self._runtime.view())
        self._tell(job, "deadline", now)
        self._pump(now)

    def _count(self, job: _Job, now: float) -> None:
        job.left, job.counting = self._policy.deadline_s, now
        self._runtime.arm(f"bridge:deadline:{job.id}", job.left)

    def _pause(self, job: _Job) -> None:
        if job.counting is not None:
            job.left, job.counting = max(0.0, job.left - (self._runtime.now - job.counting)), None
            self._runtime.disarm(f"bridge:deadline:{job.id}")

    def _on_asking(self, record: TaskRecord, now: float) -> None:
        """A question opened or closed. Open: the deadline is paused, and a provider call gets a receipt so that the voice
        can speak at all."""
        if record.status is not TaskStatus.ASKING:
            self._asked_until = now
            kind = self._approvals._replied
            self._replied = _Replied(record.id, kind, self._words, now) if kind else None
        job = self._jobs.get(record.id)
        if job is None or job.phase != "running":
            return
        if record.status is TaskStatus.ASKING:
            self._pause(job)
            if self._inline is not None:
                asking = {action.tool for action in record.actions if action.status == "asking"}
                ids = self._results._open_ids(job.id)
                questions = {id: record.asking or "" for id in ids if job.kind == "tool" and self._results._names.get(id) in asking}
                for id in ids:
                    self._receipts(id, questions, now)
        elif job.counting is None and record.status is TaskStatus.RUNNING:
            job.counting = now
            self._runtime.arm(f"bridge:deadline:{job.id}", job.left)

    # ---- telling (6.6 step 9), and calls that share one message ----
    def _tell(self, job: _Job, outcome: Answer | Why, now: float) -> None:
        record = self._ledger.get(job.id)

        def alone() -> None:
            if isinstance(outcome, str):
                self._results.failure(self._ledger.get(job.id), outcome, self._runtime.now)
            else:
                self._results.answer(self._ledger.get(job.id), outcome, self._runtime.now)

        ids = self._results._open_ids(record.id)
        group = self._groups.get(ids[-1]) if ids else None
        if group is None:
            alone()
            return
        newest = ids[-1]

        def ahead(batch: Sequence[str]) -> list[AnswerWork]:
            """Older ids that no group holds. alone() closes them itself; a batch takes them along (I9)."""
            return [self._results._silent_work(older, wrap.REVISED) for older in self._results._open_ids(job.id)
                    if older != newest and older not in batch and older not in self._groups]

        for older in ids[:-1]:
            other = self._groups.get(older)
            if other is not None:
                other.ready[older] = _Ready(partial(self._results.close_silently, older, wrap.REVISED, now),
                                            partial(self._results._silent_work, older, wrap.REVISED))
                if other is not group:
                    self._try_group(other, now)
        group.ready[newest] = _Ready(
            alone, lambda: self._results._answer_work(self._ledger.get(job.id), outcome, newest),
            lambda: self._tell(job, outcome, self._runtime.now), ahead)        # on the next older id, or unbound
        self._try_group(group, now)

    def _join_group(self, ev: WorkCall, now: float) -> None:
        """Calls of one provider frame belong together. A call that arrives alone waits briefly for one in another frame."""
        if not self._function_calls or ev.work_id in self._groups:
            return
        window = self._behaviour.join_results_ms.value / 1000
        group = next((item for item in self._groups.values() if now < item.join_until), None) if window else None
        if group is None:
            if not ev.siblings and not window and self._inline is None:
                return
            group = _Group(ev.work_id, [], now)
            if self._inline is not None:
                self._runtime.arm(f"bridge:inline:{ev.work_id}", self._inline)
        for id in (ev.work_id, *ev.siblings):
            if id not in group.ids and (id == ev.work_id or id not in self._seen):
                group.ids.append(id)
                self._groups[id] = group
        if not ev.siblings:
            group.join_until = now + window

    def _try_group(self, group: _Group, now: float, *, due: bool = False, questions: Mapping[str, str] | None = None) -> None:
        """Answer the calls when every one is ready, or at the end of the inline window with receipts for the rest."""
        for id in [id for id in group.ids if id in self._seen and id not in self._ledger.unanswered()]:
            self._leave_group(id)                          # closed in another way
        ready = all(id in group.ready for id in group.ids)
        if not group.ids or not (ready or due):
            return
        if not due and not _reached(group.join_until, now):
            self._runtime.arm(f"bridge:join:{group.name}", group.join_until - now)
            return
        ids = list(group.ids)
        for id in ids:
            self._leave_group(id)
        if len(ids) == 1 and ready:
            group.ready[ids[0]].alone()
            return
        questions = questions or {}
        works = [group.ready[id].work() if id in group.ready else
                 self._results._receipt_work(id, "needs_confirmation" if questions.get(id) else "working", questions.get(id, ""))
                 for id in ids]
        first = [work for id in ids if id in group.ready for work in group.ready[id].ahead(ids)]
        self._results._submit([*first, *works], "answers" if group.ready else "receipt")

    def _receipts(self, id: str, questions: Mapping[str, str], now: float) -> None:
        group, question = self._groups.get(id), questions.get(id, "")
        if group is not None:
            self._try_group(group, now, due=True, questions=questions)
        else:
            self._results.receipt([id], "needs_confirmation" if question else "working", now, question=question)

    def _leave_group(self, id: str) -> None:
        group = self._groups.pop(id, None)
        if group is not None:
            group.ids.remove(id)
            if not group.ids:
                self._runtime.disarm(f"bridge:inline:{group.name}")
                self._runtime.disarm(f"bridge:join:{group.name}")

    def _answer_now(self, id: str, text: str, form: Literal["spoken", "silent"]) -> None:
        work = AnswerWork(self._runtime.new_id("op_"), id, text, form, name=self._results._names.get(id))
        self._results._submit([work], "no_agent" if form == "spoken" else "silent")

    def _ids_gone(self, ids: Sequence[str], now: float) -> None:
        for id in ids:
            self._ledger.mark_answered(id, "withdrawn")
        self._results._ids_gone(ids)
        for id in ids:
            group = self._groups.get(id)
            self._leave_group(id)
            if group is not None:
                ready = group.ready.pop(id, None)
                if ready is not None:                      # it was waiting for the others
                    ready.without()
                self._try_group(group, now)

    def on_link_replaced(self, now: float) -> None:
        """Provider ids are dead. Every task goes on; its answer goes out unbound."""
        self._ids_gone(self._ledger.unanswered(), now)

    # ---- voice-called tools (6.6) ----
    def _start_tool(self, ev: WorkCall, now: float) -> None:
        """Calls that overlap share one task, with one record per call in it. The gateway decides as for the agent."""
        name = ev.tool or ""
        head = self._ledger.active
        job = self._jobs.get(head.id) if head is not None else None
        if job is None or job.kind != "tool" or job.phase != "running" or head is None or head.status is TaskStatus.STOPPING:
            record = self._ledger.open(f"{name}({json.dumps(dict(ev.arguments), ensure_ascii=False, default=str)})",
                                       origin="tool_call", provider_id=ev.work_id,
                                       stage_rev=self._runtime.view().stage_revision)
            job = self._jobs[record.id] = _Job(record.id, "tool", now, phase="running")
            self._results._begin(record.id, now)
            self._count(job, now)
            self._changed(self._ledger.set_status(record.id, TaskStatus.RUNNING), "the voice called a tool")
        else:
            self._ledger.attach(job.id, ev.work_id)
        job.calls[ev.work_id] = False
        revision = self._ledger.get(job.id).revision
        self._runtime.spawn(f"tool:{ev.work_id}", self._call_tool(job.id, revision, ev.work_id, name, ev.arguments))

    async def _call_tool(self, task_id: str, revision: int, work_id: str, name: str, arguments: Mapping[str, Any]) -> None:
        text, end = "", _ToolEnd(work_id, cancelled=True)
        self._jobs[task_id].calls[work_id] = True
        try:
            tools = self._gateway.for_task(task_id, revision, "voice")
            result = await tools.call(name, **arguments)
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
            end = _ToolEnd(work_id, ok=True)
        except ToolRefused as refusal:
            text, end = refusal.reason or str(refusal), _ToolEnd(work_id)
        except Exception as failure:
            self._problem("tool_failed", task_id, failure)
            unknown = getattr(failure, "code", "") == "EASYV2V_E107"       # the voice made the name up: no advice for developers
            text, end = wrap.denied(f"there is no tool named {name}") if unknown else f"{name} failed: {failure}", _ToolEnd(work_id)
        finally:
            self._runtime.post(BrainUpdate(at=self._runtime.now, task_id=task_id, revision=revision,
                                           update=Answer(text, "done" if end.ok else "failed", data=end)))

    def _tool_ended(self, job: _Job, text: str, end: _ToolEnd, now: float) -> None:
        job.calls.pop(end.work_id, None)
        if job.phase == "over" or end.cancelled or self._ledger.get(job.id).status is TaskStatus.STOPPING:
            self._try_stopped(job, now)
            self._pump(now)
            return
        inline = end.work_id in self._ledger.unanswered()
        if not inline:
            job.late.append((text, end.ok))
        if not job.calls:
            status = TaskStatus.DONE if end.ok or any(ok for _, ok in job.late) else TaskStatus.FAILED
            self._changed(self._ledger.set_status(job.id, status, answer=text), "the tool has ended")
            self._finish(job)
        if inline:
            self._tool_answer(job, end, text, now)
        if not job.calls and job.late:                     # one unbound answer for everything the voice still waits for
            late = "\n".join(item for item, _ in job.late)
            ok = any(good for _, good in job.late)
            self._results._answer_unbound(self._ledger.get(job.id), Answer(late, "done" if ok else "failed"))
        self._pump(now)

    def _tool_answer(self, job: _Job, end: _ToolEnd, text: str, now: float) -> None:
        def work() -> AnswerWork:
            return self._results._tool_work(self._ledger.get(job.id), text, end.work_id, end.ok)

        def alone() -> None:
            self._results._submit([work()], "answers")

        def without() -> None:                             # withdrawn while it waited for a sibling
            self._results._answer_unbound(self._ledger.get(job.id), Answer(text, "done" if end.ok else "failed"))

        group = self._groups.get(end.work_id)
        if group is None:
            alone()
        else:
            group.ready[end.work_id] = _Ready(alone, work, without)
            self._try_group(group, now)

    # ---- timers and the end ----
    def on_timer(self, name: str, now: float) -> None:
        kind, _, id = name.removeprefix("bridge:").partition(":")
        if kind == "settle" and id in self._jobs and self._jobs[id].phase == "settling":
            self._settle(self._jobs[id], now)
        elif kind == "second":
            self._settle_second(now)
        elif kind == "deadline" and id in self._jobs:
            self._deadline(self._jobs[id], now)
        elif kind == "stopping" and id in self._jobs:
            self._stop_waiting(self._jobs[id], now)
        elif kind == "ending" and self._run is not None and self._run.name == id and not self._closing:
            self._abandon(self._run)
            self._pump(now)
        elif kind == "stop_settle" and self._stopping:
            self._stopping = False
            if self._only_a_stop(self._utterance):
                self.stop("the caller asked to stop", now)
            self._gateway.unblock_writes("stop_phrase")    # the task itself is closed for writes
        elif kind in ("inline", "join"):
            for group in {item for item in self._groups.values() if item.name == id}:
                self._try_group(group, now, due=kind == "inline")

    async def shutdown(self, *, budget_s: float) -> None:
        """Teardown step 3 for the agent: signal the runs, close every id that is owed an answer, wait for the runs."""
        self._closing = True
        now, self._second = self._runtime.now, None
        for record in [item for item in self._ledger.all if item.status not in _ENDED]:
            for id in self._results._open_ids(record.id):
                self._leave_group(id)
                self._results.close_silently(id, self._results._truth(record, "stopped"), now)
            job = self._jobs.get(record.id)
            if job is None:
                continue
            if job.phase in ("settling", "ready") and self._ledger.active is not None and record.id != self._ledger.active.id:
                self._changed(self._ledger.set_status(record.id, TaskStatus.STOPPED), "the call is ending")
                self._finish(job)
            elif record.status is not TaskStatus.STOPPING:
                self._halt(job, TaskStatus.STOPPING, "the call is ending", now)
        for id in self._ledger.unanswered():               # ended tasks whose answer has not left
            self._leave_group(id)
            self._results.close_silently(id, wrap.REVISED, now)
        run, thread = self._run, self._thread
        try:
            async with asyncio.timeout(budget_s):
                if run is not None:
                    await run.ended.wait()
                if thread is not None:
                    self._thread = None
                    await thread.aclose()
        except TimeoutError:
            self._runtime.emit(Problem(code="agent_slow_to_stop", message=f"the agent did not end within {budget_s:g} s",
                                       fatal=False))
        except Exception as failure:
            self._problem("agent_failed", run.task_id if run else "", failure)
        for job in list(self._jobs.values()):
            self._try_stopped(job, now)

    # ---- helpers ----
    def _current(self) -> _Job | None:
        """The task new words are about: the open one, else one that is done but whose answer is still held."""
        active = self._ledger.active
        if active is not None:
            return self._jobs.get(active.id)
        last = self._last
        if last is None or last.kind != "agent":
            return None
        record = self._ledger.get(last.id)
        return last if record.status is TaskStatus.DONE and record.told is Told.READY else None

    def _claim(self, now: float) -> None:
        self._claimed, self._claimed_at = self._words, now

    def _changed(self, record: TaskRecord, why: str) -> None:
        self._runtime.emit(TaskChanged(task=record, why=why, cause=record.id))

    def _problem(self, code: str, task_id: str, failure: BaseException) -> None:
        self._runtime.emit(Problem(code=code, message=f"{type(failure).__name__}: {failure}", fatal=False, cause=task_id))


class _Context:
    """BrainContext of one run."""
    def __init__(self, bridge: Bridge, run: _Run) -> None:
        self._bridge = bridge
        self._run = run
        self._call = cast("CallHandle", _TaskCall(bridge._runtime.call_handle(), bridge._results._own_moves, run.task_id))

    @property
    def tools(self) -> ToolGateway:
        return self._run.tools

    async def ask(self, question: Question, *, tool: str | None = None, arguments: Mapping[str, Any] | None = None,
                  call_id: str | None = None) -> Reply:
        return await self._bridge._gateway.ask(self._run.task_id, self._run.revision, question, tool=tool, arguments=arguments)

    def progress(self, text: str) -> None:
        self._bridge._post(self._run, Progress(text))

    @property
    def deps(self) -> Any:
        return self._call.deps

    @property
    def current(self) -> bool:
        return self._bridge._ledger.is_current(self._run.task_id, self._run.revision)

    @property
    def memory(self) -> dict[str, Any]:
        return self._bridge._memory

    @property
    def call(self) -> CallHandle:
        return self._call


class _TaskCall:
    """The call handle of a run. It remembers that this task changed the stage itself, so its answer is still spoken."""
    def __init__(self, handle: CallHandle, own_moves: set[str], task_id: str) -> None:
        self._handle = handle
        self._own_moves = own_moves
        self._task_id = task_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._handle, name)

    def go_to_stage(self, name: str, *, reason: str = "") -> StageDecision:
        decision = self._handle.go_to_stage(name, reason=reason)
        if decision.moved:
            self._own_moves.add(self._task_id)
        return decision


def _reached(due: float, now: float) -> bool:
    """A timer may fire a rounding error early."""
    return now >= due - 1e-6
