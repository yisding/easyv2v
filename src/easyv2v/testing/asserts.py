"""Assertions over a session, a rehearsal, a report or a journal."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import fields as fields_of, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from easyv2v.events import EVENTS, journal_name
from easyv2v.journal.metrics import SessionReport, report_from
from easyv2v.journal.writer import _plain, read_journal
from easyv2v.steering.receipts import ReceiptState
from easyv2v.text import normalise
from easyv2v.types import TaskStatus, Told

if TYPE_CHECKING:
    from easyv2v.events import Event
    from easyv2v.types import TaskRecord

Subject = Any

_OPEN = (TaskStatus.SETTLING, TaskStatus.RUNNING, TaskStatus.ASKING, TaskStatus.STOPPING)
_PROVEN = (ReceiptState.ENFORCED, ReceiptState.OBSERVED)


def _records(subject: Subject) -> list[Mapping[str, Any]] | None:
    """The journal of a subject. None: a report without a journal file."""
    if isinstance(subject, str | Path):
        return list(read_journal(Path(subject)))
    if isinstance(subject, SessionReport):
        saved = subject.journal is not None and subject.journal.exists()
        return list(read_journal(subject.journal)) if saved and subject.journal is not None else None
    journal = getattr(getattr(subject, "session", subject), "_journal", None)
    if journal is None:
        raise TypeError(f"expected a Session, a Rehearsal, a SessionReport or a journal path, not {type(subject).__name__}")
    return list(journal.records())


def _report(subject: Subject) -> SessionReport:
    return subject if isinstance(subject, SessionReport) else report_from(_records(subject) or ())


def _tasks(subject: Subject) -> list[TaskRecord]:
    """The tasks of the report. `told` is what the journal said last: a task_changed record or an answer_told record."""
    told: dict[str, str] = {}
    for record in _records(subject) or ():
        if record["name"] == "task_changed":
            told[record["data"]["task"]["id"]] = record["data"]["task"]["told"]
        elif record["name"] == "answer_told":
            told[record["data"]["task_id"]] = record["data"]["told"]
    return [replace(task, told=Told(told[task.id])) if task.id in told else task for task in _report(subject).tasks]


def _named(subject: Subject, name: str) -> list[Mapping[str, Any]]:
    records = _records(subject)
    if records is None:
        raise AssertionError(f"{name} records are in the journal only, and this report has no journal file")
    return [record for record in records if record["name"] == name]


def _heard(subject: Subject) -> str:
    played = [record["data"]["words"] for record in _records(subject) or () if record["name"] == "played_words"]
    if played:
        return str(played[-1])
    caller = getattr(subject, "caller", None)              # a rehearsal that is still running: what was played so far
    if caller is not None:
        return str(caller.heard_text)
    warnings.warn("no played_words record: this checks the runtime's own estimate of what was heard, not the audio "
                  "that was played", UserWarning, stacklevel=3)
    return " ".join(turn.text for turn in _report(subject).turns if turn.who != "caller")


def _contains(heard: str, text: str, *, exact: bool = False) -> bool:
    if not normalise(text):
        raise ValueError("the text to look for holds no word")
    if exact:
        return " ".join(text.split()) in " ".join(heard.split())
    return f" {normalise(text)} " in f" {normalise(heard)} "


def assert_heard(subject: Subject, text: str, *, exact: bool = False) -> None:
    """The caller heard these words in a row. exact: case and punctuation count too."""
    heard = _heard(subject)
    assert _contains(heard, text, exact=exact), f"the caller did not hear {text!r}. Heard: {heard!r}"


def assert_not_heard(subject: Subject, text: str) -> None:
    # both use the journal's `played_words` record (ground truth from the memory transport) when it exists;
    # with a bare SessionReport or a journal without it they fall back to ledger turns and emit a UserWarning
    heard = _heard(subject)
    assert not _contains(heard, text), f"the caller heard {text!r}. Heard: {heard!r}"


def assert_receipt(subject: Subject, verb: str, state: str, *, count: int = 1) -> None:
    """Exactly `count` directives of this verb ended (or are now) in this state."""
    receipts = [receipt for receipt in _report(subject).receipts if receipt.verb == verb]
    found = Counter(str(receipt.state) for receipt in receipts)
    assert found[state] == count, f"{found[state]} {verb} receipts are {state!r}, not {count}. " + (
        f"All: {[(receipt.id, str(receipt.state), receipt.why) for receipt in receipts]}" if receipts else "There are none")


def assert_event(subject: Subject, event: type[Event] | str, **fields: Any) -> None:
    # at least one such event
    """Values are compared in their journal form, so a dataclass, an enum member and its value all work."""
    name = event if isinstance(event, str) else journal_name(event)
    if name in EVENTS and (unknown := set(fields) - {field.name for field in fields_of(EVENTS[name])}):
        raise TypeError(f"{EVENTS[name].__name__} has no field {', '.join(sorted(unknown))}")
    events = [{**record["data"], "seq": record["seq"], "at": record["t"], "cause": record["cause"]}
              for record in _named(subject, name)]
    wanted = {key: _plain(value) for key, value in fields.items()}
    assert any(all(key in found and found[key] == value for key, value in wanted.items()) for found in events), (
        f"no {name} event with {wanted}. " + (f"There are {len(events)}: {events[:10]}" if events else "There is none"))


def assert_task(subject: Subject, task_id: str | None = None, *, origin: str | None = None,
                revision: int | None = None, status: str | None = None, told: str | None = None) -> None:
    """At least one task is like this, in its latest state."""
    wanted = {"id": task_id, "origin": origin, "revision": revision, "status": status, "told": told}
    wanted = {key: value for key, value in wanted.items() if value is not None}
    tasks = _tasks(subject)
    assert any(all(getattr(task, key) == value for key, value in wanted.items()) for task in tasks), (
        f"no task with {wanted}. All: "
        f"{[(task.id, task.origin, task.revision, str(task.status), str(task.told)) for task in tasks]}")


def assert_tool_denied(subject: Subject, name: str) -> None:
    denied = [record["data"] for record in _named(subject, "tool_denied")]
    assert any(data["name"] == name for data in denied), (
        f"{name} was not denied. Denied: {[(data['name'], data['rule'], data['reason']) for data in denied]}")


def assert_tool_ran(subject: Subject, name: str, *, times: int = 1) -> None:
    """It really ran this often, with whatever result. A replayed result is not a run."""
    ran = Counter(record["data"]["name"] for record in _named(subject, "tool_finished") if not record["data"]["replayed"])
    assert ran[name] == times, f"{name} ran {ran[name]} times, not {times}. Ran: {dict(ran)}"


def assert_wire(subject: Subject, types: Sequence[str], *, ordered: bool = True) -> None:
    # matches data["type"] (5.15)
    """These messages crossed the wire, in either direction. ordered: in this order, with others in between."""
    records = _records(subject) or []
    seen = [str(record["data"].get("type")) for record in records if record["name"] in ("wire_out", "wire_in")]
    assert seen, "the journal holds no wire records: set EASYV2V_WIRE=1 before the session is made"
    if ordered:
        rest = iter(seen)
        missing = [kind for kind in types if kind not in rest]
    else:
        missing = list((Counter(types) - Counter(seen)).elements())
    assert not missing, f"not on the wire{' in this order' if ordered else ''}: {missing}. Seen: {seen}"


def assert_steer_latency(subject: Subject, *, verb: str | None = None, within_ms: float | None = None,
                         p95_ms: float | None = None) -> None:
    # within_ms: every sample at or under it; fails with zero samples. p95_ms: needs 20 samples and says so otherwise
    """Over proven receipts, as in the report."""
    if within_ms is None and p95_ms is None:
        raise ValueError("give within_ms or p95_ms")
    samples = sorted(receipt.steer_latency_ms for receipt in _report(subject).receipts
                     if verb in (None, receipt.verb) and receipt.state in _PROVEN and receipt.steer_latency_ms is not None)
    what = f"{verb or 'steer'} latency"
    assert samples, f"{what}: there is no proven sample"
    if within_ms is not None:
        assert samples[-1] <= within_ms, f"{what}: {samples[-1]:.0f} ms is over {within_ms:.0f} ms. All: {samples}"
    if p95_ms is not None:
        assert len(samples) >= 20, f"{what}: a p95 needs 20 samples, there are {len(samples)}. Use within_ms"
        p95 = samples[-(-95 * len(samples) // 100) - 1]                # nearest rank
        assert p95 <= p95_ms, f"{what}: p95 is {p95:.0f} ms, over {p95_ms:.0f} ms"


def assert_no_added_delay(subject: Subject) -> None:
    # fails if there were no turns to measure
    hold = _report(subject).latency.added_hold
    assert hold.count, "there were no turns to measure"
    assert hold.within(0), f"we held the voice back for up to {hold.max_ms:.0f} ms"


def assert_every_handoff_answered(subject: Subject) -> None:
    """No task was left open. Passes when nothing was handed off."""
    left = [(task.id, str(task.status), task.request) for task in _report(subject).tasks if task.status in _OPEN]
    assert not left, f"never answered: {left}"


def assert_every_answer_told(subject: Subject) -> None:
    """Every answer was heard, or kept silent on purpose. Passes when there was no answer."""
    lost = [(task.id, str(task.told), task.answer) for task in _tasks(subject)
            if task.answer is not None and task.status is not TaskStatus.STOPPED and task.told not in (Told.HEARD, Told.SILENT)]
    assert not lost, f"answers the caller never heard: {lost}"


def assert_longest_silence(subject: Subject, *, at_most_s: float, unexplained: bool = True) -> None:
    """unexplained: count only silence in which the caller did not know what was going on."""
    latency = _report(subject).latency
    longest = latency.longest_unexplained_silence_s if unexplained else latency.longest_silence_s
    assert longest <= at_most_s, f"{longest:.1f} s of {'unexplained ' if unexplained else ''}silence, over {at_most_s:g} s"
