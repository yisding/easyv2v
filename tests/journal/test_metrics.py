"""Every figure of 3.1, from journal records alone."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest

from easyv2v import events as ev
from easyv2v.events import Event, journal_name
from easyv2v.journal.metrics import SessionReport, Stat, render_timeline, report_from
from easyv2v.journal.writer import Journal, read_journal
from easyv2v.steering.receipts import ReceiptRecord, ReceiptState
from easyv2v.types import ActionRecord, TaskStatus, Told
from tests.support.build import make_action, make_task

pytestmark = pytest.mark.usefixtures("simple_text")
BASE = {field.name for field in fields(Event)}


class Script:
    """Writes the records of a call by hand, at the times a test gives."""
    def __init__(self, path: Path | None = None, *, origin: float = 0.0) -> None:
        self.origin = self.now = origin
        self.journal = Journal(path, session_id="s1", wire=False)
        self.journal.clock = lambda: self.now
        self.journal.write("header", {"language": "en"})
        self.segment = 0

    def add(self, t: float, event: Event) -> None:
        assert self.origin + t >= self.now, "records are written in order"
        self.now = self.origin + t
        data = {field.name: getattr(event, field.name) for field in fields(event) if field.name not in BASE}
        self.journal.write(journal_name(event), data, cause=event.cause)

    def raw(self, t: float, name: str, **data: Any) -> None:
        self.now = self.origin + t
        self.journal.write(name, data)

    def caller(self, start: float, end: float, text: str = "") -> None:
        """The local detector reports the end 200 ms after the last voiced frame."""
        self.add(start, ev.CallerStarted())
        self.add(end + 0.2, ev.CallerStopped(last_voiced_at=end))
        if text:
            self.add(end + 0.2, ev.CallerSaid(text=text, settled=True))

    def starts(self, t: float) -> int:
        self.segment += 1
        self.add(t, ev.AssistantStarted(segment=self.segment, in_force=()))
        return self.segment

    def stops(self, t: float, text: str = "", **said: Any) -> None:
        self.add(t, ev.AssistantStopped(segment=self.segment))
        if text:
            self.add(t, ev.AssistantSaid(**{"text": text, "unheard": "", "interrupted": False, "confidence": "high",
                                            "segment": self.segment, **said}))

    def voice(self, start: float, end: float, text: str = "") -> None:
        self.starts(start)
        self.stops(end, text)

    def receipt(self, t: float, id: str, verb: str, state: ReceiptState, *, at: float | None = None, **more: Any) -> None:
        self.add(t, ev.DirectiveIssued(record=ReceiptRecord(id, verb, more.get("text", ""), ReceiptState.HELD)))
        record = ReceiptRecord(id, verb, **{"text": "", "state": state, **more})
        self.add(t if at is None else at, ev.DirectiveState(record=record, cause=id))

    def task(self, t: float, id: str = "t1", **more: Any) -> None:
        self.add(t, ev.TaskChanged(task=make_task(id, **more), why="test"))

    def timed(self, t: float, first: float | None, *, hold: float = 0.0, reserve: float = 0.0, cut_in: bool = False) -> None:
        self.add(t, ev.ReplyTimed(first_word_ms=first, added_hold_ms=hold, reserve_ms=reserve, cut_in=cut_in))

    def report(self) -> SessionReport:
        return report_from(self.journal.records())


def busy_call(path: Path | None = None, *, origin: float = 0.0) -> Script:
    """A greeting, a hand-off that is revised once, a denied tool, an answer that is heard at the second offer."""
    call = Script(path, origin=origin)
    call.add(0.0, ev.SessionStarted(model="m", transport="memory", profile="balanced", patience="normal", conversation_id="c",
                                    row_digest="d", agent=None, notes=()))
    call.receipt(0.0, "r1", "say", ReceiptState.PLAYING, text="This call is recorded.")
    call.receipt(0.0, "r1", "say", ReceiptState.ENFORCED, at=1.5, text="This call is recorded.", steer_latency_ms=0.0, held_ms=0.0)
    call.add(1.5, ev.ClipPlayed(clip_id="c1", fraction=1.0, confirmed=True, cause="r1"))
    call.voice(2.0, 3.0, "Bright Dental, how can I help?")
    call.caller(4.0, 6.0, "Tomorrow morning at nine please")
    call.task(6.5, status=TaskStatus.RUNNING)
    call.voice(7.5, 8.0, "Let me look.")
    call.caller(8.6, 9.6, "Actually make it Thursday")
    call.task(9.9, revision=2, status=TaskStatus.RUNNING)
    call.voice(10.6, 11.0, "Sure, Thursday.")
    call.add(11.2, ev.ToolDenied(call_id="x", name="book_slot", reason="old", rule="stale"))
    call.task(12.0, revision=2, status=TaskStatus.DONE, told=Told.READY, answer="Nine thirty.", actions=(make_action(),))
    call.receipt(12.0, "r2", "answer", ReceiptState.CUT_OFF, at=13.0, task_id="t1", held_ms=100.0, opportunity_ms=500.0)
    call.task(13.0, revision=2, status=TaskStatus.DONE, told=Told.CUT_OFF, answer="Nine thirty.", offers=1)
    third = ReceiptRecord("r3", "tell", "", ReceiptState.HELD, task_id="t1")
    call.add(13.0, ev.DirectiveIssued(record=third))
    call.starts(14.0)
    call.add(15.0, ev.DirectiveState(record=replace(third, state=ReceiptState.OBSERVED, held_ms=400.0, forced=True,
                                                    steer_latency_ms=1500.0, opportunity_ms=1000.0, confidence="low")))
    call.stops(16.0, "I have nine thirty.")
    call.task(16.0, revision=2, status=TaskStatus.DONE, told=Told.HEARD, answer="Nine thirty.", offers=2)
    call.raw(16.5, "usage", conn=1, totals={"seconds": 10}, confirmed=False)
    call.raw(17.0, "usage", conn=1, totals={"seconds": 17}, confirmed=True)
    call.raw(17.0, "usage", conn=2, totals={"seconds": 3}, confirmed=True)
    call.add(17.0, ev.SessionEnded(reason="hangup", duration_s=17.0))
    return call


def test_metrics_from_records_only() -> None:
    report = busy_call().report()
    latency, handoffs = report.latency, report.handoffs
    assert report.reason == "hangup" and report.journal is None
    # first word: 6.0 -> 7.5 and 9.6 -> 10.6. The clip and the greeting answer nobody
    assert (latency.first_word.count, latency.first_word.missing, latency.first_word.max_ms) == (2, 0, 1500.0)
    assert latency.first_word.p50_ms == 1250.0 and latency.first_word.p95_ms is None
    # answer: from the words that led to the revision that was answered, to the line that carried the answer
    assert latency.answer.p50_ms == pytest.approx(4400.0) and latency.answer_done.p50_ms == pytest.approx(6400.0)
    assert latency.steer["tell"] == Stat(1, 0, 1500.0, None, 1500.0, low_confidence=1)
    assert latency.steer["answer"].count == 0 and latency.steer["answer"].missing == 1
    assert latency.held["answer"].p50_ms == 100.0 and latency.opportunity["tell"].p50_ms == 1000.0
    assert latency.cut_ins == 0
    assert report.steers == {"enforced": 1, "cut_off": 1, "observed": 1, "forced": 1}
    assert [receipt.id for receipt in report.receipts] == ["r1", "r2", "r3"]
    [task] = report.tasks
    assert task.told is Told.HEARD and task.revision == 2 and task.offers == 2 and task.actions == ()
    assert (handoffs.caller_turns, handoffs.delegated, handoffs.delegated_share) == (2, 1, 0.5)
    assert (handoffs.answers, handoffs.unheard, handoffs.reoffered, handoffs.gave_up) == (1, 1, 1, 0)
    assert (handoffs.superseded, handoffs.refused_stale, handoffs.forced_sends) == (1, 1, 1)
    assert [(turn.who, turn.text) for turn in report.turns] == [
        ("app", "This call is recorded."), ("assistant", "Bright Dental, how can I help?"),
        ("caller", "Tomorrow morning at nine please"), ("assistant", "Let me look."),
        ("caller", "Actually make it Thursday"), ("assistant", "Sure, Thursday."), ("assistant", "I have nine thirty.")]
    # provider totals are cumulative per connection; the last of each counts
    assert report.usage == {"voice_seconds": 20.0, "agent_runs": 2.0} and report.usage_confirmed


def test_report_from_journal_equals_live_report(tmp_path: Path) -> None:
    path = tmp_path / "s1.jsonl"
    call = busy_call(path, origin=1234.5)                  # the loop's clock did not begin with the session
    live = call.report()
    call.journal.close()
    assert live.journal == path
    assert report_from(read_journal(path)) == live
    assert render_timeline(read_journal(path)) == render_timeline(call.journal.records())
    assert live.latency == busy_call().report().latency


def test_missing_values_counted_not_zero() -> None:
    empty = report_from([])
    assert empty.latency.first_word == Stat(0, 0, None, None, None)
    assert empty.handoffs.delegated_share is None and not empty.usage_confirmed
    call = Script()
    for turn in range(5):                                  # two of five turns get no reply
        call.caller(turn * 10.0, turn * 10.0 + 1, "hello there")
        call.timed(turn * 10.0 + 9, None if turn > 2 else 800.0 + turn)
    call.task(50.0, status=TaskStatus.DONE, told=Told.GAVE_UP, answer="It is open.")
    call.receipt(50.0, "r1", "guide", ReceiptState.FAILED)
    latency = call.report().latency
    assert latency.first_word == Stat(3, 2, 801.0, None, 802.0)
    assert latency.answer == Stat(0, 1, None, None, None) and latency.answer_done.missing == 1
    assert latency.steer["guide"].missing == 1 and latency.held["guide"].missing == 1
    # the same without reply_timed: a caller who was never answered is missing
    call = Script()
    call.caller(0.0, 1.0)
    call.voice(2.0, 3.0)
    call.caller(4.0, 5.0)
    assert call.report().latency.first_word == Stat(1, 1, 1000.0, None, 1000.0)


def test_stat_within_fails_on_empty() -> None:
    assert not Stat(0, 0, None, None, None).within(10_000)
    assert not Stat(0, 7, None, None, None).within(10_000)
    assert Stat(1, 0, 900.0, None, 900.0).within(900)
    assert not Stat(3, 0, 100.0, None, 901.0).within(900)


def test_p95_needs_twenty_samples() -> None:
    def first_words(count: int) -> Stat:
        call = Script()
        for index in range(count):
            call.timed(float(index), 100.0 * (index + 1))
        return call.report().latency.first_word
    assert first_words(19).p95_ms is None
    assert first_words(20).p95_ms == 1900.0 and first_words(20).max_ms == 2000.0


def test_added_hold_excludes_reserve() -> None:
    call = Script()
    call.timed(1.0, 900.0, hold=0.0, reserve=100.0)
    call.timed(2.0, 900.0, hold=0.0, reserve=100.0)
    latency = call.report().latency
    assert latency.added_hold == Stat(2, 0, 0.0, None, 0.0)              # a true zero, measured twice
    assert latency.reserve.p50_ms == 100.0
    call.timed(3.0, 900.0, hold=1100.0, reserve=100.0)
    call.add(3.0, ev.HoldChanged(armed=False, by="monitor", added_ms=1100.0, released_unchecked_ms=240.0,
                                 dropped_unchecked_ms=0.0))
    latency = call.report().latency
    assert latency.added_hold.max_ms == 1100.0 and latency.reserve.max_ms == 100.0
    assert latency.released_unchecked_ms == 240


def test_explained_and_unexplained_silence() -> None:
    call = Script()
    call.caller(0.0, 2.0)
    call.task(2.5)
    call.voice(3.0, 4.0)                                   # "let me check"
    call.voice(13.0, 14.0)                                 # 9 s of silence, explained: a task, and it was acknowledged
    call.task(14.0, status=TaskStatus.DONE, told=Told.HEARD, answer="Yes.")
    call.voice(19.0, 20.0)                                 # 5 s with nothing open
    call.caller(21.0, 22.0)
    latency = call.report().latency
    assert latency.longest_silence_s == pytest.approx(9.0)
    assert latency.longest_unexplained_silence_s == pytest.approx(5.0)

    call = Script()                                        # a task alone explains nothing: the caller heard no word of it
    call.caller(0.0, 2.0)
    call.task(2.5)
    call.voice(8.0, 9.0)
    assert call.report().latency.longest_unexplained_silence_s == pytest.approx(6.0)

    call = Script()                                        # what was heard before the caller's last words does not count
    call.caller(0.0, 1.0)
    call.task(1.2)
    call.voice(2.0, 3.0)
    call.caller(4.0, 5.0)
    call.voice(12.0, 13.0)
    assert call.report().latency.longest_unexplained_silence_s == pytest.approx(7.0)

    call = Script()                                        # a transport without voice edges: what the session noticed
    call.add(9.0, ev.DeadAir(seconds=8.0, waiting_on="lookup", explained=True))
    call.add(20.0, ev.DeadAir(seconds=4.0, waiting_on="", explained=False))
    latency = call.report().latency
    assert (latency.longest_silence_s, latency.longest_unexplained_silence_s) == (8.0, 4.0)


def test_cut_ins_counted_and_excluded() -> None:
    call = Script()
    call.caller(0.0, 1.0)
    call.voice(2.0, 3.0)                                   # an ordinary reply
    call.add(5.0, ev.CallerStarted())
    call.starts(5.5)                                       # the voice begins while the caller talks
    call.add(6.2, ev.CallerStopped(last_voiced_at=6.0))
    call.stops(6.5)
    call.voice(7.0, 8.0)
    call.caller(10.0, 11.0)
    call.starts(11.8)
    call.add(12.2, ev.CallerStarted())                     # 400 ms after the onset the caller goes on: it was a pause
    call.stops(12.4)
    call.add(13.2, ev.CallerStopped(last_voiced_at=13.0))
    call.voice(14.0, 15.0)
    latency = call.report().latency
    assert latency.cut_ins == 2
    assert latency.first_word.missing == 2                 # both are missing, not fast
    assert latency.first_word.count == 3 and latency.first_word.max_ms == 1000.0

    call = Script()                                        # the detector still says "talking", but the caller had finished
    call.add(0.0, ev.CallerStarted())
    call.starts(1.1)
    call.add(1.2, ev.CallerStopped(last_voiced_at=1.0))
    call.stops(2.0)
    latency = call.report().latency
    assert latency.cut_ins == 0 and latency.first_word.max_ms == pytest.approx(100.0)

    call = Script()                                        # the same rules where the session timed the replies itself
    call.caller(0.0, 1.0)
    call.starts(1.5)
    call.add(1.9, ev.CallerStarted())
    call.stops(2.0)
    call.timed(2.0, 500.0)
    call.timed(9.0, None, cut_in=True)
    latency = call.report().latency
    assert latency.first_word == Stat(0, 2, None, None, None) and latency.cut_ins >= 1


def test_a_hum_while_the_voice_talks_waits_for_no_reply() -> None:
    call = Script()
    call.starts(0.0)
    call.caller(1.0, 1.3)
    call.add(1.6, ev.BargeIn(phase="dismissed", heard="mm-hm"))
    call.stops(5.0)
    call.voice(30.0, 31.0)
    assert call.report().latency.first_word == Stat(0, 0, None, None, None)


def test_answer_told_records_reach_the_tasks(tmp_path: Path) -> None:
    path = tmp_path / "s1.jsonl"
    call = Script(path)
    done: dict[str, Any] = {"status": TaskStatus.DONE, "answer": "Nine thirty."}
    call.caller(0.0, 1.0)
    call.task(1.5, "t1", **done, told=Told.SENT, offers=1)
    call.voice(2.0, 3.0)
    call.add(3.0, ev.AnswerTold(task_id="t1", told="heard", offers=2, answer_ms=1000.0))
    call.voice(9.0, 10.0)                                  # t1 was told: nothing explains these 6 s
    report = call.report()
    [task] = report.tasks
    assert task.told is Told.HEARD and task.offers == 2 and task.answer == "Nine thirty."
    assert (report.handoffs.answers, report.handoffs.reoffered, report.handoffs.unheard) == (1, 1, 0)
    assert report.latency.longest_unexplained_silence_s == pytest.approx(6.0)
    # a later task_changed wins, but the second offer of the earlier revision still counts
    call.task(11.0, "t1", revision=2, status=TaskStatus.RUNNING)
    call.task(12.0, "t2", **done, told=Told.SENT, offers=1)
    call.add(13.0, ev.AnswerTold(task_id="t2", told="gave_up", offers=1))
    call.add(13.0, ev.AnswerTold(task_id="unknown", told="heard", offers=1))
    report = call.report()
    assert [(task.told, task.offers) for task in report.tasks] == [(Told.NOTHING, 0), (Told.GAVE_UP, 1)]
    assert (report.handoffs.reoffered, report.handoffs.unheard, report.handoffs.gave_up) == (1, 1, 1)
    call.journal.close()
    assert report_from(read_journal(path)) == report


def test_an_answer_told_is_no_task_for_a_repeated_request() -> None:
    call = Script()
    call.task(0.0, status=TaskStatus.DONE, answer="Yes.", told=Told.SENT)
    call.caller(5.0, 6.0, "Cancel my appointment on Friday")
    call.add(7.0, ev.AnswerTold(task_id="t1", told="heard", offers=1))
    call.caller(8.0, 9.0, "I said cancel the appointment on Friday")
    assert call.report().handoffs.recovery_missed == 1


def test_delegated_share_and_steers() -> None:
    call = Script()
    for turn in range(4):
        call.caller(turn * 10.0, turn * 10.0 + 1, f"question number {turn}")
        call.voice(turn * 10.0 + 2, turn * 10.0 + 3)
    call.now = 31.5
    call.task(31.5, "t1", provider_ids=("w1",))
    call.task(31.6, "t1", provider_ids=("w1", "w2"))       # the same turn again
    call.task(32.0, "t2", origin="recovered", provider_ids=())
    call.add(32.0, ev.HandoffRecovered(task_id="t2", rule="promise"))
    call.add(33.0, ev.HandoffAdopted(task_id="t2", provider_id="w3"))
    call.task(33.0, "t2", origin="recovered", provider_ids=("w3",))
    call.receipt(34.0, "r1", "note", ReceiptState.DELIVERED, forced=True)
    call.receipt(34.1, "r2", "note", ReceiptState.SUPERSEDED)
    call.receipt(34.2, "r3", "guide", ReceiptState.SUPERSEDED)
    call.receipt(34.3, "r4", "silence", ReceiptState.ENFORCED, steer_latency_ms=40.0)
    report = call.report()
    assert report.handoffs.caller_turns == 4 and report.handoffs.delegated == 1
    assert report.handoffs.delegated_share == 0.25
    assert (report.handoffs.recovered, report.handoffs.adopted) == (1, 1)
    assert report.steers == {"delivered": 1, "superseded": 2, "enforced": 1, "forced": 1}
    assert report.handoffs.superseded == 0                 # steers are not tasks
    assert report.latency.stop.max_ms == 40.0


def test_missed_hand_offs_and_second_status() -> None:
    call = Script()
    call.caller(0.0, 1.0, "Cancel my appointment on Friday")
    call.voice(2.0, 3.0)
    call.caller(4.0, 5.0, "I said cancel the appointment on Friday")
    call.add(8.0, ev.ClaimUnbacked(text="It is cancelled."))
    call.receipt(9.0, "r1", "status", ReceiptState.CUT_OFF, task_id="t1")
    call.receipt(9.5, "r2", "status", ReceiptState.OBSERVED, task_id="t1", steer_latency_ms=500.0)
    handoffs = call.report().handoffs
    assert handoffs.false_claims == 1
    assert handoffs.recovery_missed == 2                   # the claim, and the request that was made twice
    assert handoffs.status_reoffered == 1
    covered = Script()
    covered.caller(0.0, 1.0, "Cancel my appointment on Friday")
    covered.task(1.5)
    covered.caller(4.0, 5.0, "I said cancel the appointment on Friday")
    covered.add(8.0, ev.ClaimUnbacked(text="It is cancelled."))
    assert covered.report().handoffs.recovery_missed == 0


def test_actions_and_unknown_keys_survive_the_journal() -> None:
    call = Script()
    call.task(1.0, actions=(make_action(result={"slot": 9}),))
    records: list[Any] = list(call.journal.records())
    records[-1]["data"]["task"]["added_later"] = 1
    [task] = report_from(records).tasks
    assert isinstance(task.actions[0], ActionRecord) and task.actions[0].result == {"slot": 9}


def lanes(records: Iterable[Any], width: int) -> list[str]:
    return render_timeline(records, width=width).splitlines()


def test_timeline_has_four_lanes_and_keeps_its_width() -> None:
    call = busy_call()
    call.add(18.0, ev.MonitorTripped(monitor="promises", text="guaranteed", escaped_ms=900.0))
    lines = lanes(call.journal.records(), 110)
    head = lines[0]
    assert head.split() == ["time", "caller", "voice", "runtime"]
    clip = next(line for line in lines if "[clip] This call is recorded." in line)
    assert clip.index("[clip]") == head.index("voice")
    asked = next(line for line in lines if "Actually make it Thursday" in line)
    assert asked.split()[0] == "09.6" and asked.index("Actually") == head.index("caller")          # stamped at its end
    assert any("book_slot denied: stale" in line and line.index("tool") == head.index("runtime") for line in lines)
    assert any("task t1 revised (rev 2)" in line for line in lines)
    for width in (70, 110):
        assert all(len(line) <= width for line in lanes(call.journal.records(), width))


def test_an_interrupted_clip_claims_only_the_words_that_were_played() -> None:
    call = Script()
    for number, (text, fraction) in enumerate((("one two three four five six", 0.55), ("a b c extraordinarily", 0.75),
                                               ("This call is recorded.", 1.0), ("", 0.5))):
        call.receipt(number, f"r{number}", "say", ReceiptState.PLAYING, text=text)
        call.add(number + 0.5, ev.ClipPlayed(clip_id=f"c{number}", fraction=fraction, confirmed=True, cause=f"r{number}"))
    assert [(turn.text, turn.unheard, turn.interrupted) for turn in call.report().turns] == [
        ("one two three", "four five six", True), ("a b c", "extraordinarily", True), ("This call is recorded.", "", False),
        ("c3", "", True)]
    call = Script()                                        # by words alone this would be four of five
    call.receipt(0.0, "r1", "say", ReceiptState.PLAYING, text="extraordinarily long words come first")
    call.add(1.0, ev.ClipPlayed(clip_id="c1", fraction=0.4, confirmed=True, cause="r1"))
    assert call.report().turns[0].text == ""


def test_turns_carry_no_space_of_the_transcript() -> None:
    call = Script()
    call.caller(0.0, 1.0, " Hello there")
    call.starts(2.0)
    call.stops(3.0, " Okay, tell me", unheard=" more.", interrupted=True)
    assert [(turn.text, turn.unheard) for turn in call.report().turns] == [("Hello there", ""), ("Okay, tell me", "more.")]


def test_lines_of_one_moment_keep_the_order_of_the_records() -> None:
    call = Script()
    call.caller(0.0, 1.0, "Yes")
    call.task(2.0, status=TaskStatus.ASKING)
    call.add(3.0, ev.QuestionAnswered(task_id="t1", kind="yes", words="Yes"))
    call.task(3.0, status=TaskStatus.RUNNING)
    call.add(3.0, ev.ToolFinished(call_id="x", name="book_slot", ok=True, ms=5.0, replayed=False))
    call.add(3.0, ev.StageChanged(before="schedule", after="wrap_up", revision=2, by="app"))
    call.starts(3.0)
    call.timed(3.0, 2000.0)
    call.add(3.0, ev.PromiseUnbacked(text=" I'll check that."))
    call.stops(4.0, "Booked.")
    lines = [" ".join(line.split()) for line in lanes(call.journal.records(), 200)]
    parts = ("question answered: yes", "task t1 running", "tool + book_slot", "stage schedule -> wrap_up", "Booked.",
             "first word 2.0 s", 'recovery ! no work behind "I\'ll check that."')
    assert [next(at for at, line in enumerate(lines) if part in line) for part in parts] == list(range(3, 10)), lines
