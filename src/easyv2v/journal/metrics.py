"""Every latency and hand-off figure, computed from journal records alone."""

from __future__ import annotations

import math
import textwrap
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, TypeVar

from easyv2v.steering.receipts import ReceiptRecord, ReceiptState
from easyv2v.text import key_words
from easyv2v.types import ActionRecord, Confidence, TaskRecord, TaskStatus, Told, Turn

T_ = TypeVar("T_")

RESUMED_S = 0.7                                  # the caller talks again this soon after an onset: the voice cut in
_PROVEN = frozenset({ReceiptState.ENFORCED, ReceiptState.OBSERVED})
_P95_FROM = 20                                   # fewer samples than this give no p95
_ENDED = frozenset({TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.STOPPED, TaskStatus.NOISE})


@dataclass(frozen=True, slots=True)
class Stat:
    count: int
    missing: int                                  # never hidden: a p50 over 3 of 40 turns says so
    p50_ms: float | None                          # None when count == 0; never a made-up number
    p95_ms: float | None                          # None below 20 samples
    max_ms: float | None
    low_confidence: int = 0                       # samples whose end point was interpolated (reported, and included)
    def within(self, ms: float) -> bool:
        # max <= ms. False with zero samples: an empty budget fails
        return self.max_ms is not None and self.max_ms <= ms


@dataclass(frozen=True, slots=True)
class LatencyReport:
    first_word: Stat                              # turns with a cut-in are excluded and counted as missing
    answer: Stat
    answer_done: Stat
    steer: Mapping[str, Stat]                     # by verb; proven receipts only
    opportunity: Mapping[str, Stat]
    held: Mapping[str, Stat]
    stop: Stat
    added_hold: Stat                              # delay WE put on assistant audio; reserve excluded
    reserve: Stat
    released_unchecked_ms: int                    # held audio that was played without a check
    cut_ins: int                                  # voice onsets while the caller talked, or that the caller resumed over within 700 ms
    longest_silence_s: float
    longest_unexplained_silence_s: float          # 3.1: no open task, or no acknowledgement or status heard for it


@dataclass(frozen=True, slots=True)
class HandoffReport:
    caller_turns: int; delegated: int; recovered: int; adopted: int
    delegated_share: float | None                 # delegated / caller_turns; None with no turns
    recovery_missed: int                          # ClaimUnbacked, or the caller repeated a request no task covered
    answers: int; unheard: int; reoffered: int; gave_up: int
    status_reoffered: int                         # spoken updates that needed their second offer
    superseded: int                               # TASKS superseded by a newer revision (steers are in SessionReport.steers)
    refused_stale: int; forced_sends: int; false_claims: int


@dataclass(frozen=True, slots=True)
class SessionReport:
    reason: str
    turns: tuple[Turn, ...]
    receipts: tuple[ReceiptRecord, ...]           # plain data, so a saved journal yields the same report
    steers: Mapping[str, int]                     # directives by final ReceiptState value; "forced" counted too
    tasks: tuple[TaskRecord, ...]
    latency: LatencyReport
    handoffs: HandoffReport
    usage: Mapping[str, float]                    # voice seconds and agent runs metered apart
    usage_confirmed: bool
    journal: Path | None


def report_from(records: Iterable[Mapping[str, Any]]) -> SessionReport:
    """The same code for a live session and a saved journal: it reads nothing but the records."""
    call = _Call(records)
    header = call.first("header")
    ended = call.last("session_ended")
    steers = Counter(str(receipt.state) for receipt in call.receipts)
    forced = sum(receipt.forced for receipt in call.receipts)
    if forced:
        steers["forced"] = forced
    usage, confirmed = _usage(call)
    return SessionReport(
        reason=str(ended.get("reason", "")), turns=_turns(call), receipts=tuple(call.receipts), steers=dict(steers),
        tasks=tuple(call.tasks), latency=_latency(call), handoffs=_handoffs(call), usage=usage, usage_confirmed=confirmed,
        journal=Path(header["path"]) if header.get("path") else None)


# ---- reading the records --------------------------------------------------------------------------------
@dataclass(slots=True)
class _Exchange:
    """The caller stopped (at `start`, the last voiced frame) and the voice began. cut_in: it did not wait, or not enough."""
    start: float | None; onset: float; cut_in: bool = False


@dataclass(slots=True)
class _Span:
    who: Literal["caller", "voice", "clip"]; start: float; end: float; seq: int; segment: int = -1


class _Call:
    """One pass over the records, sorted into what the figures need."""
    def __init__(self, records: Iterable[Mapping[str, Any]]) -> None:
        self.records = [record for record in records if record["data"].keys() != {"unreadable"}]
        self.end = max((float(record["t"]) for record in self.records), default=0.0)
        self.named: dict[str, list[tuple[float, Mapping[str, Any], str | None]]] = {}
        for record in self.records:
            self.named.setdefault(record["name"], []).append((float(record["t"]), record["data"], record.get("cause")))
        self._origin = float(self.first("header").get("loop_origin") or 0.0)
        self.receipts, self.issued = self._read_receipts()
        self.task_log = self._read_tasks()
        self.tasks = list({task.id: task for _, task in self.task_log}.values())
        self.exchanges: list[_Exchange] = []
        self.unanswered = 0                              # caller utterances that nothing was said to
        self.spans = self._read_audio()

    def of(self, name: str) -> list[tuple[float, Mapping[str, Any], str | None]]:
        return self.named.get(name, [])

    def first(self, name: str) -> Mapping[str, Any]:
        return self.of(name)[0][1] if self.of(name) else {}

    def last(self, name: str) -> Mapping[str, Any]:
        return self.of(name)[-1][1] if self.of(name) else {}

    def said(self, who: str) -> list[_Span]:
        return [span for span in self.spans if span.who == who]

    def _at(self, value: float | None, t: float) -> float:
        """An `_at` field in session time. One in loop time is recognised, because it lies after its own record."""
        if value is None:
            return t
        return min(t, value - self._origin if value > t + 0.001 else value)

    def _read_receipts(self) -> tuple[list[ReceiptRecord], dict[str, float]]:
        latest: dict[str, ReceiptRecord] = {}
        issued: dict[str, float] = {}
        for t, name, data in self.directives():
            receipt = _record(ReceiptRecord, data["record"])
            latest[receipt.id] = receipt
            if name == "directive_issued" or receipt.id not in issued:
                issued[receipt.id] = t
        return list(latest.values()), issued

    def _read_tasks(self) -> list[tuple[float, TaskRecord]]:
        """Every state of every task, in order. An answer_told record moves `told` and `offers` without a task_changed."""
        log: list[tuple[float, TaskRecord]] = []
        latest: dict[str, TaskRecord] = {}
        for record in self.records:
            data = record["data"]
            if record["name"] == "task_changed":
                task = _record(TaskRecord, data["task"])
            elif record["name"] == "answer_told" and data["task_id"] in latest:
                task = replace(latest[data["task_id"]], told=Told(data["told"]), offers=data["offers"])
            else:
                continue
            latest[task.id] = task
            log.append((float(record["t"]), task))
        return log

    def directives(self) -> list[tuple[float, str, Mapping[str, Any]]]:
        return [(float(record["t"]), record["name"], record["data"]) for record in self.records
                if record["name"] in ("directive_issued", "directive_state")]

    def _read_audio(self) -> list[_Span]:
        """Who was audible when, and which reply belongs to which caller utterance."""
        spans: list[_Span] = []
        caller: _Span | None = None                      # talking now
        voice: dict[int, _Span] = {}
        clips: dict[str, _Span] = {}
        waiting: float | None = None                     # the end of an utterance that has had no reply yet
        for seq, record in enumerate(self.records):
            t, name, data, cause = float(record["t"]), record["name"], record["data"], record.get("cause")
            if name == "caller_started":
                caller = _Span("caller", t, self.end, seq)
                spans.append(caller)
                last = self.exchanges[-1] if self.exchanges else None
                if last is not None and t - last.onset < RESUMED_S:
                    last.cut_in = True                   # the voice took a pause for the end
            elif name == "caller_stopped":
                stopped = self._at(data.get("last_voiced_at"), t)
                if caller is not None:
                    caller.end = max(caller.start, stopped)
                    caller = None
                last = self.exchanges[-1] if self.exchanges else None
                if last is not None and last.start is None and stopped <= last.onset:
                    last.start, last.cut_in = stopped, False         # the caller was silent; the detector was not sure yet
                    waiting = None
                else:
                    waiting = stopped
            elif name == "assistant_started":
                voice[data["segment"]] = span = _Span("voice", t, self.end, seq, data["segment"])
                spans.append(span)
                if caller is not None:
                    self.exchanges.append(_Exchange(None, t, cut_in=True))
                elif waiting is not None:
                    self.exchanges.append(_Exchange(waiting, t))
                    waiting = None
            elif name == "assistant_stopped":
                if data["segment"] in voice:
                    voice.pop(data["segment"]).end = t
            elif name == "barge_in" and data["phase"] == "dismissed":
                waiting = None                           # "mm-hm" while the voice talked: nobody owes a reply
            elif name == "directive_state" and data["record"]["state"] == ReceiptState.PLAYING:
                clips[data["record"]["id"]] = span = _Span("clip", t, self.end, seq)
                spans.append(span)
            elif name == "directive_state" and data["record"]["id"] in clips:
                clips.pop(data["record"]["id"]).end = t
            elif name == "clip_played":
                if cause in clips:
                    clips.pop(cause).end = t
                elif not any(span.who == "clip" and span.end == t for span in spans):
                    spans.append(_Span("clip", t, t, seq))
        self.unanswered = int(waiting is not None)
        return sorted(spans, key=lambda span: (span.start, span.end))


def _record(cls: Callable[..., T_], data: Mapping[str, Any]) -> T_:
    """A frozen dataclass from its journal form. Unknown keys are ignored."""
    known = {field.name: data[field.name] for field in fields(cls) if field.name in data}  # type: ignore[arg-type]
    if cls is ReceiptRecord:
        known["state"] = ReceiptState(known["state"])
    elif cls is TaskRecord:
        known.update(status=TaskStatus(known["status"]), told=Told(known["told"]),
                     provider_ids=tuple(known.get("provider_ids", ())),
                     actions=tuple(_record(ActionRecord, action) for action in known.get("actions", ())))
    return cls(**known)


# ---- latency --------------------------------------------------------------------------------------------
def _stat(samples: Iterable[float | None], *, missing: int = 0, low: int = 0) -> Stat:
    """None is a missing value. It is counted, and it never becomes a number."""
    everything = list(samples)
    known = sorted(value for value in everything if value is not None)
    missing += len(everything) - len(known)
    if not known:
        return Stat(0, missing, None, None, None, low)
    middle = len(known) // 2
    p50 = known[middle] if len(known) % 2 else (known[middle - 1] + known[middle]) / 2
    p95 = known[math.ceil(0.95 * len(known)) - 1] if len(known) >= _P95_FROM else None
    return Stat(len(known), missing, p50, p95, known[-1], low)


def _latency(call: _Call) -> LatencyReport:
    timed = [data for _, data, _ in call.of("reply_timed")]
    first_word, cut_ins = _first_word(call)
    answers = _answers(call)
    moves = [data for _, data, _ in call.of("hold_changed")]
    held_back = [data["added_hold_ms"] for data in timed] or [data["added_ms"] for data in moves if data["added_ms"] > 0]
    verbs: dict[str, list[ReceiptRecord]] = {}
    for receipt in call.receipts:
        verbs.setdefault(receipt.verb, []).append(receipt)
    longest, unexplained = _silence(call)
    return LatencyReport(
        first_word=first_word,
        answer=_stat(answer for answer, _ in answers),
        answer_done=_stat(done for _, done in answers),
        steer={verb: _steer(receipts) for verb, receipts in verbs.items()},
        opportunity={verb: _stat(receipt.opportunity_ms for receipt in receipts) for verb, receipts in verbs.items()},
        held={verb: _stat(receipt.held_ms for receipt in receipts) for verb, receipts in verbs.items()},
        stop=_steer(verbs.get("silence", [])),
        added_hold=_stat(held_back),
        reserve=_stat(data["reserve_ms"] for data in timed),
        released_unchecked_ms=round(sum(data["released_unchecked_ms"] for data in moves)),
        cut_ins=cut_ins, longest_silence_s=longest, longest_unexplained_silence_s=unexplained)


def _steer(receipts: Sequence[ReceiptRecord]) -> Stat:
    """Compliance: only a receipt that was proven has a value."""
    proven = [receipt for receipt in receipts if receipt.state in _PROVEN and receipt.steer_latency_ms is not None]
    return _stat((receipt.steer_latency_ms for receipt in proven), missing=len(receipts) - len(proven),
                 low=sum(receipt.confidence == Confidence.LOW for receipt in proven))


def _first_word(call: _Call) -> tuple[Stat, int]:
    """From reply_timed where the session wrote it, else from the voice edges. Cut-ins are taken from both."""
    timed = call.of("reply_timed")
    samples: list[float | None] = []
    for t, data, _ in timed:
        exchange = next((item for item in reversed(call.exchanges) if item.onset <= t), None)
        cut_in = data["cut_in"]
        if exchange is not None and data["first_word_ms"] is not None:
            cut_in = cut_in or exchange.cut_in
        if exchange is not None and cut_in:
            exchange.cut_in = True
        samples.append(None if cut_in else data["first_word_ms"])
    cut_ins = sum(item.cut_in for item in call.exchanges)
    if timed:
        return _stat(samples), max(cut_ins, sum(data["cut_in"] for _, data, _ in timed))
    return _stat((None if item.cut_in or item.start is None else (item.onset - item.start) * 1000
                  for item in call.exchanges), missing=call.unanswered), cut_ins


def _answers(call: _Call) -> list[tuple[float | None, float | None]]:
    """(answer, answer done) of every task that had an answer; None where the caller did not hear it."""
    told = {data["task_id"]: data for _, data, _ in call.of("answer_told")}
    found: list[tuple[float | None, float | None]] = []
    for task in call.tasks:
        if (task.answer is None and task.id not in told) or task.told is Told.SILENT:
            continue                                     # SILENT: it was not to be spoken
        answer_ms: float | None = told[task.id]["answer_ms"] if task.id in told else None
        heard = task.told is Told.HEARD or told.get(task.id, {}).get("told") == Told.HEARD
        line = _answer_line(call, task) if heard else None
        asked = _asked_at(call, task)
        if line is None or asked is None:
            found.append((answer_ms if heard else None, None))
            continue
        start, end = line
        found.append((answer_ms if answer_ms is not None else (start - asked) * 1000, (end - asked) * 1000))
    if not found:                                        # a session without task records may still have timed its replies
        found = [(data["answer_ms"], None) for _, data, _ in call.of("reply_timed") if data["answer_ms"] is not None]
    return found


def _asked_at(call: _Call, task: TaskRecord) -> float | None:
    """The end of the caller's speech that led to the task's current revision."""
    since = next(t for t, record in call.task_log if record.id == task.id and record.revision == task.revision)
    return next((span.end for span in reversed(call.said("caller")) if span.start <= since), None)


def _answer_line(call: _Call, task: TaskRecord) -> tuple[float, float] | None:
    """When the line that carried the answer was heard: the speech in which the check matched."""
    receipt = next((receipt for receipt in reversed(call.receipts) if receipt.task_id == task.id and receipt.state in _PROVEN
                    and receipt.verb in ("answer", "tell", "say") and receipt.steer_latency_ms is not None), None)
    if receipt is None or receipt.steer_latency_ms is None:
        return None
    issued = call.issued[receipt.id]
    effect = issued + receipt.steer_latency_ms / 1000
    # the match may be reported a moment before or after the onset that it belongs to
    spoken = [span for span in call.spans if span.who != "caller" and span.start <= effect + 0.05]
    if not spoken or spoken[-1].end < effect - 0.05:
        return effect, effect
    return (spoken[-1].start if spoken[-1].start >= issued else effect), max(effect, spoken[-1].end)


def _silence(call: _Call) -> tuple[float, float]:
    """The longest time nobody was audible, and the longest part of one that nothing explained to the caller.

    Explained: a task is open and the caller has heard the voice or a clip since their own last words."""
    if not call.spans:                                   # no voice edges on this transport: what the session noticed
        noticed = [(data["seconds"], data["explained"]) for _, data, _ in call.of("dead_air")]
        return (max((seconds for seconds, _ in noticed), default=0.0),
                max((seconds for seconds, explained in noticed if not explained), default=0.0))
    open_times = _open_times(call)
    longest = unexplained = 0.0
    until, last = call.spans[0].end, call.spans[0]
    gaps: list[tuple[float, float]] = []
    for span in call.spans[1:]:
        if span.start > until:
            gaps.append((until, span.start))
        if span.end >= until:
            until, last = span.end, span
    if call.end > until and (last.who == "caller" or any(end > until for _, end in open_times)):
        gaps.append((until, call.end))                   # the call ended while somebody was waiting
    for start, end in gaps:
        longest = max(longest, end - start)
        spoke = max((span.end for span in call.said("caller") if span.end <= start), default=float("-inf"))
        informed = any(span.who != "caller" and spoke <= span.start <= start for span in call.spans)
        at = start
        for opened, closed in open_times if informed else ():
            if closed > at and opened < end:
                unexplained = max(unexplained, opened - at)
                at = max(at, closed)
        unexplained = max(unexplained, end - at)
    return round(longest, 3), round(unexplained, 3)


def _open_times(call: _Call) -> list[tuple[float, float]]:
    """When at least one task was open. One whose answer is still to be told is open: the caller is waiting for it."""
    times: list[tuple[float, float]] = []
    opened: dict[str, float] = {}
    for t, task in call.task_log:
        waiting = task.status not in _ENDED or (
            task.answer is not None and task.told in (Told.NOTHING, Told.READY, Told.SENT, Told.CUT_OFF))
        if waiting:
            opened.setdefault(task.id, t)
        elif task.id in opened:
            times.append((opened.pop(task.id), t))
    return sorted(times + [(t, call.end) for t in opened.values()])


# ---- hand-offs, turns, usage ------------------------------------------------------------------------------
def _handoffs(call: _Call) -> HandoffReport:
    caller = [(t, str(data["text"])) for t, data, _ in call.of("caller_said") if data["settled"]]
    history: dict[str, list[TaskRecord]] = {}
    for _, task in call.task_log:
        history.setdefault(task.id, []).append(task)
    delegated = min(len(caller), len(_delegated_turns(call)))
    unheard = [task for task, states in history.items() if any(state.told in (Told.CUT_OFF, Told.GAVE_UP) for state in states)]
    claims = [t for t, _, _ in call.of("claim_unbacked")]
    return HandoffReport(
        caller_turns=len(caller), delegated=delegated, recovered=len(call.of("handoff_recovered")),
        adopted=len(call.of("handoff_adopted")), delegated_share=delegated / len(caller) if caller else None,
        recovery_missed=sum(_uncovered(call, t, caller) for t in claims) + _repeated(call, caller),
        answers=sum(task.answer is not None for task in call.tasks), unheard=len(unheard),
        reoffered=sum(any(state.offers >= 2 for state in states) for states in history.values()),      # of any revision
        gave_up=sum(task.told is Told.GAVE_UP for task in call.tasks), status_reoffered=_second_status(call),
        superseded=sum(any(new.revision > old.revision and new.status not in (TaskStatus.STOPPING, TaskStatus.STOPPED)
                           for old, new in pairwise(states)) for states in history.values()),
        refused_stale=sum(data["rule"] == "stale" for _, data, _ in call.of("tool_denied")),
        forced_sends=sum(receipt.forced for receipt in call.receipts), false_claims=len(claims))


def _delegated_turns(call: _Call) -> set[int]:
    """The caller utterances after which the voice handed something over by itself."""
    adopted = {data["provider_id"] for _, data, _ in call.of("handoff_adopted")}
    starts = [span.start for span in call.said("caller")] or [t for t, data, _ in call.of("caller_said") if data["settled"]]
    known: set[str] = set()
    turns: set[int] = set()
    for t, task in call.task_log:
        new = set(task.provider_ids) - known
        known |= new
        if new - adopted:
            turns.add(sum(start <= t for start in starts))
    return turns


def _uncovered(call: _Call, t: float, caller: Sequence[tuple[float, str]]) -> bool:
    """A claim that no open task backed, and that recovery did not pick up before the caller spoke again."""
    if any(start <= t <= end for start, end in _open_times(call)):
        return False
    until = next((said for said, _ in caller if said > t), call.end)
    return not any(t <= at <= until for at, _, _ in call.of("handoff_recovered"))


def _repeated(call: _Call, caller: Sequence[tuple[float, str]]) -> int:
    """Caller turns that ask again for what the turn before, or the one before that, asked, with no task in between."""
    language = str(call.first("header").get("language") or "en")
    words = [set(key_words(text, language)) for _, text in caller] if len(caller) > 1 else []
    count = 0
    for later in range(1, len(words)):
        for earlier in range(max(0, later - 2), later):
            common = words[later] & words[earlier]
            covered = any(caller[earlier][0] - 2.0 <= t < caller[later][0] for t, _, _ in call.of("task_changed"))
            if len(common) >= 2 and len(common) >= 0.6 * min(len(words[later]), len(words[earlier])) and not covered:
                count += 1
                break
    return count


def _second_status(call: _Call) -> int:
    """Spoken updates sent because the one before, for the same task, was not heard."""
    count = 0
    before: dict[str | None, ReceiptRecord] = {}
    for receipt in call.receipts:
        if receipt.verb == "status":
            last = before.get(receipt.task_id)
            count += receipt.attempts > 1 or (last is not None and last.state in (ReceiptState.FAILED, ReceiptState.CUT_OFF))
            before[receipt.task_id] = receipt
    return count


def _turns(call: _Call) -> tuple[Turn, ...]:
    """The conversation as heard, in the order in which it began."""
    return tuple(sorted((turn for _, turn in _heard(call)), key=lambda turn: turn.started_at))


def _heard(call: _Call) -> list[tuple[int, Turn]]:
    """Every turn, with the place of the record that opened it."""
    caller, voice, app = list[tuple[int, Turn]](), dict[int, tuple[int, Turn]](), list[tuple[int, Turn]]()
    spans, voices = call.said("caller"), {span.segment: span for span in call.said("voice")}
    texts = {receipt.id: receipt.text for receipt in call.receipts}
    for seq, record in enumerate(call.records):
        t, name, data = float(record["t"]), record["name"], record["data"]
        if name == "caller_said" and data["settled"]:
            span = next((span for span in reversed(spans) if span.start <= t), None)
            if span is None or any(turn.started_at == span.start for _, turn in caller):
                span = _Span("caller", t, t, seq)
            caller.append((span.seq, Turn("caller", data["text"].strip(), span.start, span.end)))
        elif name == "assistant_said":                   # a later one corrects it
            span = voices.get(data["segment"]) or _Span("voice", t, t, seq)
            voice[data["segment"]] = span.seq, Turn(
                "assistant", data["text"].strip(), span.start, span.end, unheard=data["unheard"].strip(),
                interrupted=data["interrupted"], confidence=Confidence(data["confidence"]))
        elif name == "clip_played":
            span = next((span for span in reversed(call.said("clip")) if span.end <= t), None) or _Span("clip", t, t, seq)
            text = texts.get(record.get("cause") or "", "")
            words = _clip_words(text, data["fraction"])
            app.append((span.seq, Turn("app", words or ("" if text else data["clip_id"]), span.start, t,
                                       unheard=text[len(words):].strip(), interrupted=data["fraction"] < 1.0)))
    return [*caller, *voice.values(), *app]


def _clip_words(text: str, fraction: float) -> str:
    """The words of a clip that were certainly heard: rounded down, by words and by characters, as the player does it."""
    words = text.split(" ")
    count = len(words)
    while fraction < 1.0 and count and (count > fraction * len(words)
                                        or len(" ".join(words[:count])) + 1 > fraction * (len(text) + 1)):
        count -= 1
    return " ".join(words[:count])


def _usage(call: _Call) -> tuple[dict[str, float], bool]:
    """The provider's totals are cumulative per connection: the last of each is kept, then they are added."""
    latest = {data["conn"]: data for _, data, _ in call.of("usage")}
    total: Counter[str] = Counter()
    for data in latest.values():
        for name, value in data["totals"].items():
            total["voice_seconds" if name == "seconds" else name] += value
    runs = {(task.id, task.revision) for _, task in call.task_log if task.status is TaskStatus.RUNNING}
    usage = {name: float(value) for name, value in total.items()} | {"agent_runs": float(len(runs))}
    return usage, bool(latest) and all(data["confirmed"] for data in latest.values())


# ---- the timeline -----------------------------------------------------------------------------------------
Lane = Literal["caller", "voice", "runtime"]


def render_timeline(records: Iterable[Mapping[str, Any]], *, width: int = 110) -> str:
    """Four lanes: time, caller, voice, runtime. Caller lines are stamped at their end."""
    call = _Call(records)
    room = max(width, 60) - 8
    left, middle = room * 30 // 100, room * 38 // 100
    sizes: dict[Lane, tuple[int, int]] = {
        "caller": (0, left - 1), "voice": (left, middle - 1), "runtime": (left + middle, room - left - middle)}
    lines = [f"  {'time':<6}{'caller':<{left}}{'voice':<{middle}}runtime"]
    for t, _, lane, text in sorted(_entries(call), key=lambda entry: entry[:2]):
        indent, size = sizes[lane]
        for number, part in enumerate(textwrap.wrap(text, size) or [""]):
            stamp = f"{t:04.1f}" if number == 0 else ""
            lines.append(f"  {stamp:<6}{' ' * indent}{part}".rstrip())
    return "\n".join(lines)


def _entries(call: _Call) -> Iterable[tuple[float, int, Lane, str]]:
    """The lines with their time and the place of their record, which orders the lines of one moment."""
    for seq, turn in _heard(call):
        if turn.who == "caller":
            yield (turn.ended_at or turn.started_at), seq, "caller", turn.text
        elif turn.who == "app":
            yield turn.started_at, seq, "voice", f"[clip] {turn.text}" + ("--" if turn.interrupted else "")
        else:
            yield turn.started_at, seq, "voice", turn.text + ("--" if turn.interrupted else "")
    told = {record["data"]["task_id"]: seq for seq, record in enumerate(call.records) if record["name"] == "answer_told"}
    ended: set[str] = set()
    before: dict[str, TaskRecord] = {}
    for seq, record in enumerate(call.records):
        t, name, data = float(record["t"]), record["name"], record["data"]
        line = ""
        if name == "reply_timed":
            if data["cut_in"]:
                line = "cut-in: the voice began while the caller was not done"
            elif data["first_word_ms"] is not None:
                line = f"first word {data['first_word_ms'] / 1000:.1f} s"
        elif name in ("directive_issued", "directive_state"):
            receipt = _record(ReceiptRecord, data["record"])
            if receipt.state not in (ReceiptState.HELD, ReceiptState.SENT, ReceiptState.ACKED, ReceiptState.PLAYING) and (
                    receipt.id not in ended):
                ended.add(receipt.id)
                line = _receipt_line(receipt)
        elif name == "answer_told" and told[data["task_id"]] == seq:
            took = f", answer {data['answer_ms'] / 1000:.1f} s" if data["answer_ms"] is not None else ""
            line = f"{data['task_id']} told: {data['told']}{took}"
        elif name == "task_changed":
            task = _record(TaskRecord, data["task"])
            old = before.get(task.id)
            before[task.id] = task
            if old is not None and task.revision > old.revision:
                line = f"task {task.id} revised (rev {task.revision}): {task.status}"
            elif old is None or task.status != old.status:
                asks = f": {task.asking}" if task.status is TaskStatus.ASKING and task.asking else ""
                line = f"task {task.id} {task.status}{asks}"
        elif name in _LINES:
            line = _LINES[name](data)
        if line:
            yield t, seq, "runtime", line


def _receipt_line(receipt: ReceiptRecord) -> str:
    state = receipt.state.upper() if receipt.state is ReceiptState.FAILED else str(receipt.state)
    parts = [state]
    if receipt.held_ms is not None and receipt.held_ms >= 1000:
        parts.append(f"held {receipt.held_ms / 1000:.1f} s")
    if receipt.state in _PROVEN and receipt.steer_latency_ms is not None:
        parts.append(f"steer {receipt.steer_latency_ms / 1000:.1f} s")
    if receipt.forced:
        parts.append("forced")
    if receipt.state not in _PROVEN and receipt.why:
        parts.append(receipt.why)
    return f"{receipt.verb:<8} {', '.join(parts)}"


_LINES: Mapping[str, Callable[[Mapping[str, Any]], str]] = {
    "stage_changed": lambda data: f"stage    {data['before'] or '(start)'} -> {data['after']} (rev {data['revision']})",
    "stage_refused": lambda data: f"stage    x {data['stage']} -> {data['to']} refused: {data['reason']}",
    "tool_denied": lambda data: f"tool   x {data['name']} denied: {data['rule']}",
    "tool_finished": lambda data: f"tool   + {data['name']}" if data["ok"] else f"tool   ! {data['name']} failed or was stopped",
    "monitor_tripped": lambda data: f"monitor  ! {data['monitor']} tripped, {data['escaped_ms'] / 1000:.1f} s escaped",
    "handoff_recovered": lambda data: f"recovery ! no hand-off ({data['rule']}) -> task {data['task_id']}",
    "promise_unbacked": lambda data: f'recovery ! no work behind "{data["text"].strip()}"',
    "claim_unbacked": lambda data: f'recovery ! nothing backs "{data["text"]}"',
    "question_answered": lambda data: f"{data['task_id']} question answered: {data['kind']}",
    "dead_air": lambda data: f"silence  {data['seconds']:.1f} s" + (f", waiting on {data['waiting_on']}" if data["waiting_on"] else ""),
    "link_lost": lambda data: f"link     ! lost: {data['reason']}",
    "link_restored": lambda data: f"link     restored by {data['how']}, gap {data['gap_ms'] / 1000:.1f} s",
    "problem": lambda data: f"problem  ! {data['code']}: {data['message']}",
    "session_ended": lambda data: f"ended    {data['reason']}",
}
