"""The assertions, over a journal written by hand: one short call with a hand-off, a denied tool and some steering."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from easyv2v import events as ev
from easyv2v.journal.metrics import SessionReport, report_from
from easyv2v.journal.writer import Journal
from easyv2v.steering.receipts import ReceiptRecord, ReceiptState
from easyv2v.testing import asserts as a
from easyv2v.testing.rehearse import Rehearsal
from easyv2v.testing.scripted import ScriptedVoiceModel
from easyv2v.types import TaskStatus, Told
from tests.support import make_task, make_tool_call

HEARD = "Hello there. Friday at three is free."


class Log:
    """A Session as far as the assertions look: it has a journal."""
    def __init__(self, path: Path | None = None, *, wire: bool = False) -> None:
        self._journal = Journal(path, session_id="s_1", wire=wire)
        self.now = 0.0
        self._journal.clock = lambda: self.now
        self._journal.write("header", {})

    def emit(self, *events: ev.Event) -> Log:
        base = {field.name for field in dataclasses.fields(ev.Event)} - {"estimated"}
        for event in events:
            data = {field.name: getattr(event, field.name) for field in dataclasses.fields(event) if field.name not in base}
            self._journal.write(ev.journal_name(event), data, cause=event.cause)
        return self

    def at(self, now: float) -> Log:
        self.now = now
        return self

    def report(self) -> SessionReport:
        return report_from(self._journal.records())


def _receipt(id: str, verb: str, state: ReceiptState, ms: float | None = None) -> ev.Event:
    return ev.DirectiveState(record=ReceiptRecord(id, verb, "text", state, steer_latency_ms=ms))


def _call(path: Path | None = None, *, played: bool = True) -> Log:
    log = Log(path, wire=True)
    log.at(1.0).emit(ev.AssistantStarted(segment=1, in_force=()))
    log.at(3.0).emit(ev.AssistantStopped(segment=1), ev.AssistantSaid(
        text="Hello there, I think.", unheard="", interrupted=False, confidence="high", segment=1))
    call = make_tool_call("book_slot", id="c1")
    log.emit(ev.ToolRequested(call=call, cause="t1"), ev.ToolDenied(call_id="c1", name="book_slot", reason="verify", rule="stage"),
             ev.ToolFinished(call_id="c2", name="find_slot", ok=True, ms=5.0, replayed=False, cause="t1"),
             ev.ToolFinished(call_id="c3", name="find_slot", ok=True, ms=0.0, replayed=True, cause="t1"))
    log.emit(ev.TaskChanged(task=make_task("t1", status=TaskStatus.DONE, told=Told.HEARD, answer="Friday"), why="told"))
    log.emit(_receipt("r1", "tell", ReceiptState.SENT), _receipt("r1", "tell", ReceiptState.OBSERVED, 900.0),
             _receipt("r2", "note", ReceiptState.SENT))
    for kind in ("session.start", "session.updated", "session.close"):
        log._journal.write("wire_in" if kind.endswith("updated") else "wire_out", {"type": kind})
    log.at(8.0).emit(ev.AssistantStarted(segment=2, in_force=()))
    log.at(9.0).emit(ev.AssistantStopped(segment=2))
    if played:
        log._journal.write("played_words", {"words": HEARD})
    return log


def _subjects(path: Path) -> Iterator[tuple[str, Any]]:
    log = _call(path)
    log._journal.close()
    rehearsal = Rehearsal(ScriptedVoiceModel(), lambda caller: None)             # type: ignore[arg-type, return-value]
    rehearsal.session = log                                                      # type: ignore[assignment]
    yield from {"session": log, "rehearsal": rehearsal, "report": log.report(), "path": path, "str": str(path)}.items()


def test_asserts_accept_session_rehearsal_report_and_journal(tmp_path: Path) -> None:
    for name, subject in _subjects(tmp_path / "call.jsonl"):
        good: list[Callable[[], None]] = [
            partial(a.assert_heard, subject, "friday at THREE"), partial(a.assert_not_heard, subject, "Thursday"),
            partial(a.assert_receipt, subject, "tell", "observed"), partial(a.assert_receipt, subject, "tell", "sent", count=0),
            partial(a.assert_event, subject, ev.ToolDenied, name="book_slot"),
            partial(a.assert_task, subject, "t1", origin="handoff", revision=1, status="done", told="heard"),
            partial(a.assert_tool_denied, subject, "book_slot"), partial(a.assert_tool_ran, subject, "find_slot"),
            partial(a.assert_tool_ran, subject, "book_slot", times=0),
            partial(a.assert_wire, subject, ["session.start", "session.close"]),
            partial(a.assert_wire, subject, ["session.close", "session.updated"], ordered=False),
            partial(a.assert_steer_latency, subject, verb="tell", within_ms=900),
            partial(a.assert_every_handoff_answered, subject), partial(a.assert_every_answer_told, subject),
            partial(a.assert_longest_silence, subject, at_most_s=100)]
        bad: list[Callable[[], None]] = [
            partial(a.assert_heard, subject, "Thursday"), partial(a.assert_not_heard, subject, "hello there"),
            partial(a.assert_receipt, subject, "tell", "failed"), partial(a.assert_receipt, subject, "note", "sent", count=2),
            partial(a.assert_event, subject, "tool_denied", name="find_slot"), partial(a.assert_event, subject, ev.Underrun),
            partial(a.assert_task, subject, "t1", told="gave_up"), partial(a.assert_task, subject, "t2"),
            partial(a.assert_tool_denied, subject, "find_slot"), partial(a.assert_tool_ran, subject, "find_slot", times=2),
            partial(a.assert_wire, subject, ["session.close", "session.start"]),
            partial(a.assert_wire, subject, ["session.start", "session.start"], ordered=False),
            partial(a.assert_steer_latency, subject, verb="note", within_ms=9_000),
            partial(a.assert_no_added_delay, subject), partial(a.assert_longest_silence, subject, at_most_s=0.1, unexplained=False)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                       # played words are there: no fallback
            for check in good:
                check()
            for index, check in enumerate(bad):
                with pytest.raises(AssertionError):
                    check()
                    pytest.fail(f"{name}: check {index} accepted what is not so", pytrace=False)
    with pytest.raises(TypeError, match="expected a Session"):
        a.assert_heard(42, "hello")


def test_assert_heard_prefers_played_words_and_warns_without() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a.assert_heard(_call(), "three is free")                                 # only the audio has it
        a.assert_not_heard(_call(), "I think")                                   # only the ledger has it
        a.assert_heard(_call(), "Hello there. Friday", exact=True)
        for text in ("hello there. friday", "Hello there Friday"):
            with pytest.raises(AssertionError):
                a.assert_heard(_call(), text, exact=True)
        with pytest.raises(AssertionError):
            a.assert_heard(_call(), "day at three")                              # whole words only
    for subject in (_call(played=False), _call().report()):                      # a report without a file has no records
        with pytest.warns(UserWarning, match="no played_words"):
            a.assert_heard(subject, "I think")
        with pytest.warns(UserWarning, match="no played_words"):
            a.assert_not_heard(subject, "three is free")
    with pytest.raises(AssertionError, match="no journal file"):
        a.assert_event(_call().report(), ev.ToolDenied)
    with pytest.raises(ValueError, match="no word"):
        a.assert_not_heard(_call(), "...")


def test_assert_steer_latency_within_and_p95() -> None:
    def log(*samples: float) -> Log:
        return Log().emit(*(_receipt(f"r{index}", "tell", ReceiptState.OBSERVED, ms) for index, ms in enumerate(samples)),
                          _receipt("x1", "tell", ReceiptState.FAILED, 60_000.0), _receipt("x2", "note", ReceiptState.OBSERVED))
    a.assert_steer_latency(log(100, 200), within_ms=200)
    with pytest.raises(AssertionError, match="200 ms is over 199 ms"):
        a.assert_steer_latency(log(100, 200), within_ms=199)
    with pytest.raises(AssertionError, match="no proven sample"):
        a.assert_steer_latency(log(), within_ms=1_000)
    with pytest.raises(AssertionError, match="no proven sample"):
        a.assert_steer_latency(log(100), verb="say", within_ms=1_000)
    with pytest.raises(AssertionError, match="needs 20 samples, there are 19"):
        a.assert_steer_latency(log(*[100] * 19), p95_ms=1_000)
    twenty = log(*[100] * 18, 300, 5_000)
    a.assert_steer_latency(twenty, p95_ms=300)
    assert twenty.report().latency.steer["tell"].p95_ms == 300, "the report and the assertion agree"
    with pytest.raises(AssertionError, match="p95 is 300 ms"):
        a.assert_steer_latency(twenty, p95_ms=299)
    with pytest.raises(ValueError, match="within_ms or p95_ms"):
        a.assert_steer_latency(twenty)


def test_assert_event() -> None:
    log = _call()
    a.assert_event(log, ev.ToolDenied)
    a.assert_event(log, "tool_denied", name="book_slot", rule="stage")
    a.assert_event(log, ev.ToolFinished, cause="t1", replayed=True)
    a.assert_event(log, ev.ToolRequested, call=make_tool_call("book_slot", id="c1"))
    a.assert_event(log, ev.DirectiveState, record=ReceiptRecord("r2", "note", "text", ReceiptState.SENT))
    with pytest.raises(AssertionError, match="no tool_denied event with"):
        a.assert_event(log, ev.ToolDenied, name="book_slot", rule="gate")
    with pytest.raises(AssertionError):                                          # each field is right, but not in one event
        a.assert_event(log, ev.ToolFinished, call_id="c2", replayed=True)
    with pytest.raises(AssertionError, match="There is none"):
        a.assert_event(log, ev.DeadAir)
    with pytest.raises(TypeError, match="ToolDenied has no field tool"):
        a.assert_event(log, ev.ToolDenied, tool="book_slot")


def test_open_tasks_and_unheard_answers_fail() -> None:
    log = Log().emit(ev.TaskChanged(task=make_task("t1", status=TaskStatus.RUNNING), why="started"))
    a.assert_every_answer_told(log)
    with pytest.raises(AssertionError, match="never answered"):
        a.assert_every_handoff_answered(log)
    log.emit(ev.TaskChanged(task=make_task("t1", status=TaskStatus.DONE, answer="Friday", told=Told.GAVE_UP), why="told"))
    a.assert_every_handoff_answered(log)
    with pytest.raises(AssertionError, match="never heard"):
        a.assert_every_answer_told(log)


def test_told_is_what_the_journal_said_last() -> None:
    """The bridge reports that an answer was heard with AnswerTold; the task of the report still says `nothing`."""
    done = make_task("t1", status=TaskStatus.DONE, answer="Friday")
    log = Log().emit(ev.TaskChanged(task=done, why="done"))
    with pytest.raises(AssertionError, match="never heard"):
        a.assert_every_answer_told(log)
    log.emit(ev.AnswerTold(task_id="t1", told="heard", offers=1, answer_ms=900.0))
    assert log.report().tasks[0].told is Told.NOTHING, "this test is about a report that does not follow answer_told"
    a.assert_every_answer_told(log)
    a.assert_task(log, "t1", status="done", told="heard")
    with pytest.raises(AssertionError, match="no task with"):
        a.assert_task(log, "t1", told="nothing")
    log.emit(ev.TaskChanged(task=dataclasses.replace(done, told=Told.GAVE_UP), why="gave up"))     # the newest record counts
    with pytest.raises(AssertionError, match="never heard"):
        a.assert_every_answer_told(log)
    a.assert_task(log, "t1", told="gave_up")
    silent = Log().emit(ev.TaskChanged(task=done, why="done"), ev.AnswerTold(task_id="t1", told="silent", offers=0, answer_ms=None))
    a.assert_every_answer_told(silent)


def test_a_running_rehearsal_is_asked_what_the_caller_heard() -> None:
    """played_words is written when the call stops. Inside the `with` block the caller's own ears are the ground truth."""
    rehearsal = Rehearsal(ScriptedVoiceModel(), lambda caller: None)             # type: ignore[arg-type, return-value]
    rehearsal.session = _call(played=False)                                      # type: ignore[assignment]
    rehearsal.caller = SimpleNamespace(heard_text="Welcome to Bright Dental.")   # type: ignore[assignment]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a.assert_heard(rehearsal, "bright dental")
        a.assert_not_heard(rehearsal, "I think")                                 # only the ledger of this call has it
        with pytest.raises(AssertionError, match="did not hear"):
            a.assert_heard(rehearsal, "I think")
    rehearsal.session._journal.write("played_words", {"words": HEARD})           # after the stop the record counts
    a.assert_heard(rehearsal, "three is free")
    a.assert_not_heard(rehearsal, "bright dental")


def test_added_delay() -> None:
    def turn(held: float, reserve: float = 0.0) -> ev.Event:
        return ev.ReplyTimed(first_word_ms=900.0, added_hold_ms=held, reserve_ms=reserve, cut_in=False)
    a.assert_no_added_delay(Log().emit(turn(0.0), turn(0.0, reserve=80.0)))
    with pytest.raises(AssertionError, match="up to 120 ms"):
        a.assert_no_added_delay(Log().emit(turn(0.0), turn(120.0)))
    with pytest.raises(AssertionError, match="no turns"):
        a.assert_no_added_delay(Log())


def test_wire_needs_records() -> None:
    with pytest.raises(AssertionError, match="EASYV2V_WIRE=1"):
        a.assert_wire(SimpleNamespace(_journal=Log()._journal), ["session.start"])
