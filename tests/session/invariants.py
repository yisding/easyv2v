"""The invariants of 6.12, checked from the outside while a session runs.

`Checker(call)` looks on: it wraps the seams of one started or unstarted session and never changes what they do. After
every step it compares the state with what it saw before. `violations` collects what was wrong, as "I4: ..."."""

from __future__ import annotations

import threading
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from easyv2v.audio.formats import Clip
from easyv2v.events import AnswerTold, BargeIn, Event, QuestionAnswered
from easyv2v.models import protocol as p
from easyv2v.models.capabilities import OutputTiming
from easyv2v.playback.ledger import Fate
from easyv2v.session import ports
from easyv2v.steering.delivery import Pending, Release
from easyv2v.steering.directives import Correct, Kind, Say, Silence
from easyv2v.steering.receipts import EvidenceKind, Receipt, ReceiptState, Route
from easyv2v.types import Floor, FloorState, Told
from tests.session.kit import Call

UNTRUSTED = "zq"                                   # every word that is not ours to trust contains this
_LATE_S = 0.03                                     # a claim is expired by the tick after its deadline
_STEP_S = 0.045                                    # what the 20 ms grid of frames and ticks adds to the reserve
_CAPPED = {Kind.GUIDE, Kind.TELL, Kind.SAY}
_CLOSING = {Kind.ANSWER: "spoken", Kind.STATUS: "status"}
_SEQUENCE = {Kind.STOP, Kind.SILENCE, Kind.CORRECT}
_LIMIT_S = 10.0                                    # the longest one of the waits that a cap does not end (speech owed)


@dataclass(slots=True)
class _Chunk:
    samples: int
    at: float
    clean: bool                                    # nothing of ours has delayed it, or anything it waits behind


class Checker:
    def __init__(self, call: Call) -> None:
        self.call, self.core, self.parts = call, call.core, call.core.parts
        self.violations: list[str] = []
        self.thread = threading.get_ident()
        self.trace: list[str] = []                 # playback, wire and publish, in this step
        self.spoken: list[tuple[float, str]] = []  # what the caller said: (when it began, words); filled by the test
        self.fed_work: dict[str, int] = {}         # hand-off id -> the link it came from
        self.dropped: set[int] = set()             # links that ended before the call did
        self.withdrawn: dict[str, float] = {}
        self.replies: list[tuple[str, str, float]] = []      # (work id, form, at)
        self.answered: dict[str, float] = {}       # task id -> when its answer first left
        self._stale = 0
        self._epoch, self._cursor = 0, 0
        self._receipts: dict[str, ReceiptState] = {}
        self._queues: dict[int, deque[_Chunk]] = {}
        self._dirty = False
        self._order: dict[tuple[Any, ...], int] = {}
        self._issued: dict[str, int] = {}                              # the place in the queue
        self._own: dict[str, int] = {}                                 # for a replacement: the place it would have had
        self._item: ports.Input | None = None
        self._tasks = self._statuses()
        self._conn = 0
        self._answering: dict[str, str] = {}
        self._enforced = Counter[str]()                                # clip id -> receipts that say it was played
        self._barged = False
        self._watch()

    def fail(self, name: str, text: str) -> None:
        if len(self.violations) < 20:
            self.violations.append(f"{name}: {text} (at {self.call.now:.2f})")

    # ---- the seams ----
    def _around(self, owner: Any, name: str, before: Callable[..., None] | None = None,
                after: Callable[..., None] | None = None) -> None:
        real = getattr(owner, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if before is not None:
                before(*args, **kwargs)
            result = real(*args, **kwargs)
            if after is not None:
                after(*args, **kwargs)
            return result
        setattr(owner, name, wrapped)

    def _watch(self) -> None:
        core, player = self.core, self.parts.player
        self._around(core, "_finish_step", after=self._after_step)
        self._around(core, "_write", before=self._leaving)
        self._around(core.shell, "publish", before=self._published)
        self._around(self.call.transport, "write", before=lambda *_, **__: self._did("playback"))
        self._around(self.call.transport, "clear", before=lambda: self._did("playback"))
        self._around(player.ledger, "received", before=self._received)
        self._around(player.ledger, "written", before=self._written)
        self._around(player.ledger, "dropped", before=self._dropped)
        self._around(player.ledger, "clip_written", before=self._clip_written)
        handle = core._handle

        def handled(item: ports.Input) -> None:
            self._item = item
            stale = isinstance(item, ports.FromModel) and item.conn < core.conn
            before = self._state() if stale else None
            handle(item)
            if stale and self._state() != before:
                self.fail("I15", f"{item} of an old connection changed something")
        core._handle = handled                                         # type: ignore[method-assign]

    def watch_link(self, link: Any) -> None:
        """Every new connection: what is submitted on it."""
        self._around(link, "submit", before=self._submitted)

    def _did(self, what: str) -> None:
        if threading.get_ident() != self.thread:
            self.fail("I23", f"{what} on another thread")
        if what == "playback" and self.trace and self.trace[-1] != "playback":
            self.fail("I16", f"playback after {self.trace[-1]}, in the step of {self._item}")
        if what == "wire" and "publish" in self.trace:
            self.fail("I16", f"an op after an event, in the step of {self._item}")
        self.trace.append(what)

    def _state(self) -> tuple[Any, ...]:
        player, ledger = self.parts.player, self.parts.ledger
        return (player.segment, player.gate.stale_through, player._rx_ms, self.core.turns(), ledger.all, len(self.replies),
                dict(self._receipts), self.core.shell.facts and dict(self.core.shell.facts))

    def _statuses(self) -> dict[str, str]:
        return {task.id: str(task.status) for task in self.parts.ledger.all}

    # ---- playback: I1, I4, I19 ----
    def _received(self, segment: int, samples: int, voiced: bool) -> None:
        queue = self._queues.setdefault(segment, deque())
        waiting = [chunk for other in self._queues.values() for chunk in other]
        clean = not self._held_up() and all(chunk.clean for chunk in waiting)
        queue.append(_Chunk(samples, self.call.now, clean))

    def _held_up(self) -> bool:
        player = self.parts.player
        return player.hold_armed or player.gate.state() != "open" or player._clip is not None

    def _leaves(self, segment: int, samples: int) -> float | None:
        """Take these samples off the queue; the wait of the oldest one that nothing of ours has held up."""
        queue, wait = self._queues.get(segment, deque()), None
        while samples > 0:
            if not queue:
                self.fail("I2", f"{samples} more samples of segment {segment} have a fate than were received")
                return None
            chunk = queue[0]
            if chunk.clean and wait is None:
                wait = self.call.now - chunk.at
            taken = min(samples, chunk.samples)
            samples -= taken
            chunk.samples -= taken
            if not chunk.samples:
                queue.popleft()
        return wait

    def _dropped(self, segment: int, samples: int, fate: Fate) -> None:
        self._leaves(segment, samples)

    def _written(self, segment: int, samples: int, cursor: int, fate: Fate) -> None:
        gate = self.parts.player.gate
        if segment <= gate.stale_through:
            self.fail("I1", f"segment {segment} was written although everything up to {gate.stale_through} is fenced")
        if gate.state() != "open":
            self.fail("I4", f"model audio was written while the gate was {gate.state()} for {gate.effective()}")
        if fate not in (Fate.PLAYED, Fate.DUCKED):
            self.fail("I2", f"written audio was given the fate {fate}")
        wait, row = self._leaves(segment, samples), self.parts.row
        if wait is not None and row.capabilities.output_timing is not OutputTiming.BURST:
            most = max(row.behaviour.reserve_max_ms.value, row.behaviour.reserve_ms.value) / 1000 + _STEP_S
            if wait > most:
                self.fail("I19", f"a frame of segment {segment} waited {wait * 1000:.0f} ms with nothing holding it")

    def _clip_written(self, clip_id: str, samples: int, cursor: int, total: int) -> None:
        claim = self.parts.player.gate.effective()
        if self.parts.player.gate.state() != "exclusive" or claim is None:
            self.fail("I4", f"{clip_id} was written while the gate was {self.parts.player.gate.state()}")

    # ---- the wire: I8, I12, I13, I17, I18, I20 ----
    def _leaving(self, release: Release, floor: FloorState, now: float) -> None:
        self._answering = {item.directive.work_id: _CLOSING[item.kind] for item in release.items
                           if item.kind in _CLOSING and item.directive.work_id is not None}
        for item in release.items:
            receipt = self.parts.receipts.get(item.receipt_id)
            if receipt.settled:
                continue
            slot, directive = item.plan.slot, item.directive
            if item.kind is Kind.ANSWER and directive.task_id is not None:
                self.answered.setdefault(directive.task_id, now)
            if slot is None or item.kind in _SEQUENCE:
                continue
            hazard = Floor.CALLER not in slot.send_in                  # a turn-based model takes a note at any time
            if item.kind is Kind.NOTE and hazard and not release.forced and floor.floor in (Floor.CALLER, Floor.UNDECIDED):
                self.fail("I12", f"a note left while the floor was {floor.floor}: {directive}")
            bound = item.plan.route is Route.WORK_ANSWER or item.plan.route is Route.OPEN_CALL
            if floor.ack_owed and not release.forced and not (bound and directive.work_id == floor.ack_owed_for):
                self.fail("I12", f"a {item.kind} left while an acknowledgement is owed")
            self._in_order(item, receipt)

    def _in_order(self, item: Pending, receipt: Receipt) -> None:
        if item.kind is Kind.ANSWER or receipt.attempts > 1:           # an answer waits for words about its own task
            return
        line = (item.kind, item.plan.route, item.plan.slot)
        number = self._issued.setdefault(item.receipt_id, len(self._issued))
        # A replacement stands in the older line's place, but its cap runs from its own issue: a line behind it can reach its
        # cap first. So it may leave as late as its own number allows.
        if max(number, self._own.get(item.receipt_id, 0)) < self._order.get(line, 0):
            self.fail("I13", f"{item.receipt_id} left after a {item.kind} that was issued later")
        self._order[line] = max(number, self._order.get(line, 0))

    def _submitted(self, op: p.ModelOp) -> None:
        self._did("wire")
        if self.core.closing and not isinstance(op, p.AnswerWork | p.AnswerWorkBatch) and getattr(op, "work_id", None) is None:
            self.fail("I17", f"{type(op).__name__} left after admission was closed")
        if isinstance(op, p.AppendRule) and UNTRUSTED in op.text:
            self.fail("I18", f"untrusted text on the rule channel: {op.text}")
        if isinstance(op, p.RequestSpeech):
            gate, speech = self.parts.player.gate, self.core.speech
            if gate.state() != "open" and speech._correction is None:
                self.fail("I20", f"speech was asked for while the gate was {gate.state()}")
        for answer in op.answers if isinstance(op, p.AnswerWorkBatch) else (op,):
            work_id = getattr(answer, "work_id", None)
            if work_id is None:
                continue
            if not isinstance(answer, p.AnswerWork):                    # an append bound to a hand-off closes it when it
                form = self._answering.pop(work_id, None)               # carries the answer; a note or a question never does,
                if form is not None:                                    # and a status line only for a hand-off that asked for it
                    self.replies.append((work_id, form, self.call.now))
                continue
            if work_id in self.withdrawn:
                self.fail("I9", f"{work_id} was answered after it had been withdrawn")
            self.replies.append((work_id, answer.form, self.call.now))
            if answer.form == "spoken":
                for task in self.parts.ledger.all:
                    if work_id in task.provider_ids:
                        self.answered.setdefault(task.id, self.call.now)

    # ---- after every step ----
    def _published(self, event: Event) -> None:
        self._did("publish")
        if isinstance(event, BargeIn) and event.phase == "committed":
            self._barged = True
        elif isinstance(event, QuestionAnswered) and event.kind == "yes":
            self._approved(event)
        elif isinstance(event, AnswerTold) and event.told == Told.HEARD:
            since = self.answered.get(event.task_id, 0.0)
            if not self._sound_since(since):
                self.fail("I10", f"the answer of {event.task_id} counts as heard, and no sound was played since {since:.2f}")

    def _sound_since(self, when: float) -> bool:
        """Has the caller heard a sound, the model's or a clip's, after this moment? By the samples that were played."""
        fmt = self.call.transport.output_format
        return any(any(pcm[max(0, int((when - run.at) * fmt.rate)) * fmt.sample_width:])
                   for run, pcm, _ in self.call.transport.played_runs())

    def _approved(self, event: QuestionAnswered) -> None:
        """I11: a yes that began when the caller had heard the question to its last value."""
        yes = [began for began, words in self.spoken if "yes" in words]
        if not yes:
            self.fail("I11", "approved without a yes")
        elif "friday" not in self.heard_by(yes[-1]):
            self.fail("I11", f"the yes began at {yes[-1]:.2f}, before the question had been heard")

    def heard_by(self, when: float) -> str:
        transport, words = self.call.transport, []
        fmt = transport.output_format
        decode = transport._decoder
        assert decode is not None
        stretch = b""
        for run, pcm, begins in transport.played_runs():
            if begins:
                words.append(decode(stretch, fmt))
                stretch = b""
            stretch += pcm[:max(0, int((when - run.at) * fmt.rate + 1)) * fmt.sample_width]
        return " ".join([*words, decode(stretch, fmt)])

    def _after_step(self) -> None:
        if threading.get_ident() != self.thread:
            self.fail("I23", "a step on another thread")
        self.trace.clear()
        now, player = self.call.now, self.parts.player
        gate, ledger = player.gate, player.ledger
        if gate.stale_through < self._stale:
            self.fail("I1", f"the fence moved back from {self._stale} to {gate.stale_through}")
        self._stale = gate.stale_through
        if self._held_up():
            for queue in self._queues.values():
                for chunk in queue:
                    chunk.clean = False
        self._playhead(ledger)
        for claim in gate._live.values():
            if claim.deadline < self.core.now - _LATE_S:
                self.fail("I5", f"{claim} has outlived its deadline")
        if not gate._live and gate.state() != "open":
            self.fail("I5", f"the gate is {gate.state()} and nobody claims it")
        self._check_receipts()
        self._check_tasks()
        for item in self.parts.delivery.pending:
            slot = item.plan.slot
            if (item.kind in _CAPPED and slot is not None and slot.cap_s is not None and self.core.link.up
                    and item.plan.route is not Route.FACT and now - item.issued_at > slot.cap_s + _LIMIT_S):
                self.fail("I13", f"a {item.kind} is still held {now - item.issued_at:.1f} s after it was issued")
        if not self.core.link.up and not self.call.transport.closed:   # lost, or between two connections: its ids are dead
            self.dropped.add(len(self.call.model.links))
        if self.core.conn != self._conn:                               # what was under way is queued again
            self._conn = self.core.conn
            self._order.clear()

    def _playhead(self, ledger: Any) -> None:
        """I3 and I21: against what the transport really played."""
        epoch = ledger._epochs[ledger._epoch]
        if ledger._epoch == self._epoch and epoch.played < self._cursor:
            self.fail("I3", f"the playhead moved back from {self._cursor} to {epoch.played}")
        self._epoch, self._cursor = ledger._epoch, epoch.played
        if epoch.played > epoch.written:
            self.fail("I3", f"played {epoch.played} of {epoch.written} written samples")
        transport = self.call.transport
        if ledger._epoch == transport._epoch and epoch.played > transport._played(transport._now()) + 1:
            self.fail("I21", f"the ledger has played {epoch.played}, the caller has heard {transport._played(self.call.now)}")
        if ledger._segments:
            newest = max(ledger._segments)
            said, heard = ledger._segments[newest].text, ledger.heard(newest)
            if not said.startswith(heard.text.rstrip()):
                self.fail("I3", f"heard {heard.text!r} of {said!r}")

    def _check_receipts(self) -> None:
        for receipt in list(self.parts.receipts._receipts.values()):
            self._issued.setdefault(receipt.id, len(self._issued))
            before, state = self._receipts.get(receipt.id), receipt.state
            if state is before:
                continue
            self._receipts[receipt.id] = state
            if state is ReceiptState.SUPERSEDED and receipt.why.startswith("replaced by r"):       # in its place in the queue
                newer = receipt.why.split()[2].rstrip(",")
                self._own.setdefault(newer, self._issued.setdefault(newer, len(self._issued)))
                self._issued[newer] = self._issued[receipt.id]
            directive, kinds = receipt.directive, {evidence.kind for evidence in receipt.evidence}
            if state is ReceiptState.SENT and directive.task_id is not None and directive.task_rev is not None \
                    and not self.parts.ledger.is_current(directive.task_id, directive.task_rev):
                self.fail("I8", f"{directive} left under an old revision")
            if state is ReceiptState.OBSERVED and not (kinds & {EvidenceKind.MATCH_HEARD, EvidenceKind.PLAYED}
                                                       and self.call.played):
                self.fail("I10", f"observed on {sorted(kinds)}, with {self.call.played!r} played")
            if state is ReceiptState.ENFORCED:
                if isinstance(directive, Say):
                    self._confirmed(directive)
                elif not kinds & {EvidenceKind.PLAYED, EvidenceKind.SILENCED} and not isinstance(directive, Silence | Correct) \
                        and receipt.plan.route is not Route.LOCAL:
                    self.fail("I10", f"enforced on {sorted(kinds)}: {directive}")

    def _confirmed(self, directive: Say) -> None:
        """Each enforced receipt needs a playing of its own. The next playing of the same clip may have begun already."""
        clip, ledger = directive.line, self.parts.player.ledger
        if isinstance(clip, Clip):
            self._enforced[clip.id] += 1
            whole = sum(name == clip.id and playing.written >= playing.total
                        and ledger._epochs[playing.epoch].confirmed >= playing.start + playing.total
                        for name, playing in ledger._clips)
            if self._enforced[clip.id] > min(whole, self.call.played.count(clip.text)):
                self.fail("I22", f"{clip.text!r} is enforced; played was {self.call.played!r}")

    def _check_tasks(self) -> None:
        tasks = self._statuses()
        quiet = isinstance(self._item, ports.CallerVoice) or (
            isinstance(self._item, ports.FromModel) and isinstance(self._item.event, p.GenerationEnded | p.AudioOut))
        if self._barged and quiet and any(tasks.get(name) != status for name, status in self._tasks.items()):
            self.fail("I14", f"a barge-in changed {self._tasks} to {tasks}")
        self._tasks, self._barged = tasks, False

    # ---- when it is over ----
    def finish(self) -> None:
        player = self.parts.player
        queued = Counter[int]()
        for chunk in player._queue:
            queued[chunk.speech.number] += player._size(chunk)
        for number, seg in player.ledger._segments.items():
            fates = sum(player.ledger.fates(number).values()) + queued[number]
            if fates != seg.received:
                self.fail("I2", f"segment {number}: {seg.received} samples received, {fates} have a fate")
        inline = self.parts.row.capabilities.work == "function_call"   # there a receipt is the one reply to the call
        final = Counter(work_id for work_id, form, _ in self.replies if inline or form not in ("receipt", "status"))
        statuses = {work_id for work_id, form, _ in self.replies if form == "status"}
        offers = Counter(work_id for work_id, form, _ in self.replies if form == "spoken")
        last = len(self.call.model.links)
        for work_id, conn in self.fed_work.items():
            if work_id in self.withdrawn or conn != last or conn in self.dropped:              # nothing is owed on a connection that is gone
                continue
            if final[work_id] != 1 and not (final[work_id] == 0 and work_id in statuses):
                self.fail("I9", f"{work_id} was closed {final[work_id]} times: "
                                f"{[reply for reply in self.replies if reply[0] == work_id]}")
        for work_id, count in offers.items():
            if count > 2:
                self.fail("I9", f"{work_id} was offered {count} times")
        for receipt in self.parts.receipts._receipts.values():
            if not receipt.settled:
                self.fail("I13", f"{receipt.id} ({type(receipt.directive).__name__}) never ended: {receipt.state}")
