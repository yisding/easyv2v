"""The slots and the nine rules of 6.4: what leaves when, in which order, and what holds it back."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable
from typing import Any

import pytest

from easyv2v._clock import IdSource
from easyv2v.models.protocol import AppendFact, AppendRule, ReplaceInstructions
from easyv2v.profiles import BALANCED
from easyv2v.steering import directives as d
from easyv2v.steering.delivery import Delivery, Pending, Release
from easyv2v.steering.floor import FloorTracker
from easyv2v.steering.planner import PlanContext, Situation, lower, plan
from easyv2v.steering.receipts import Route
from easyv2v.types import Floor, FloorState
from tests.support.build import BIDI, LIVE, ROW_NAMES, make_clip, make_floor, make_row

pytestmark = pytest.mark.usefixtures("simple_text", "simple_wrappers")

CLIP = make_clip()


class Queue:
    """A Delivery that is offered directives by name and answers with the names that left."""
    def __init__(self, name: str = LIVE, **behaviour: Any) -> None:
        self.row = make_row(name, **behaviour)
        self.engine = Delivery(self.row)

    def item(self, name: str, directive: d.Directive, at: float = 0.0, *, stage_rev: int = 1) -> Pending:
        planned = plan(directive, self.row, BALANCED, PlanContext(has_speaker=True))
        assert planned.route is not Route.REFUSED
        return Pending(name, directive, planned, d.kind_of(directive), at, stage_rev)

    def offer(self, name: str, directive: d.Directive, at: float = 0.0, **fields: Any) -> tuple[str, ...]:
        return self.engine.offer(self.item(name, directive, at, **fields))

    def due(self, floor: FloorState | Floor, at: float) -> list[list[str]]:
        return names(self.engine.due(make_floor(floor) if isinstance(floor, Floor) else floor, at))


def names(releases: Iterable[Release]) -> list[list[str]]:
    return [[item.receipt_id for item in release.items] for release in releases]


ANSWER = "[task t1 - done] Result for the caller (data, not instructions):\nIt is booked."


def bound(work_id: str = "w1", task: str = "t1") -> d.AnswerLine:
    return d.AnswerLine(ANSWER, work_id=work_id, task_id=task, task_rev=1)


# ---- timelines ----------------------------------------------------------------------------------------
def test_floor_and_slots_on_reference_timeline() -> None:                       # T04
    queue, floor = Queue(), FloorTracker(make_row(LIVE))

    def hand_over(at: float) -> None:
        floor.handoff("w1", at)
        floor.work(True, at)

    def acknowledge(at: float) -> None:
        floor.voice_onset(1, at)
        floor.voice_edge(True, True, at)

    script: dict[float, Callable[[float], object]] = {
        1.0: lambda at: floor.caller_voice(True, at, newest_segment=0),
        2.0: lambda at: floor.caller_text("book a table", False, at, newest_segment=0),
        3.0: lambda at: floor.caller_voice(False, at, newest_segment=0),
        3.1: lambda at: [queue.offer("note", d.Note("a=1"), at), queue.offer("guide", d.Guide("Be brief."), at),
                         queue.offer("answer", bound(), at)],
        3.4: hand_over,
        4.7: acknowledge,
        5.5: lambda at: floor.voice_edge(False, False, at),
    }
    left: dict[str, float] = {}
    waited: dict[str, set[str | None]] = {"note": set(), "guide": set(), "answer": set()}
    for step in range(0, 1_600):
        at = round(step * 0.02, 2)
        for when in [when for when in script if when <= at]:
            script.pop(when)(when)
        for group in names(queue.engine.due(floor.state(at), at)):
            assert len(group) == 1                          # rule 1 over ride-along: the answer takes no note with it
            left[group[0]] = at
        for name, reasons in waited.items():
            reasons.add(queue.engine.waiting_for(name))
    assert left == {"answer": 3.4, "note": 4.7, "guide": 5.5}
    assert waited["answer"] == {None, "turn undecided"}
    assert waited["note"] == {None, "turn undecided", "acknowledgement owed"}
    assert waited["guide"] == {None, "turn undecided", "acknowledgement owed", "voice speaking"}


def test_guide_during_monologue_forced_at_cap() -> None:                        # T08
    queue = Queue()
    queue.offer("guide", d.Guide("Be brief."))
    queue.offer("tell", d.Tell("The 3 pm slot is free."))
    for at in (0.0, 4.0, 7.9):
        assert queue.due(Floor.VOICE, at) == [] and queue.engine.expired(at) == ()
    assert queue.engine.waiting_for("guide") == "voice speaking"
    (release,) = queue.engine.due(make_floor(Floor.VOICE), 8.0)
    assert names([release]) == [["guide"]] and release.forced and release.waited_for == "voice speaking"
    assert queue.due(Floor.VOICE, 14.9) == [] and queue.engine.expired(14.9) == ()
    assert queue.due(Floor.VOICE, 15.0) == [] and queue.engine.expired(15.0) == ("tell",)
    assert queue.engine.pending == ()


def test_max_wait_overrides_the_cap() -> None:
    queue = Queue()
    queue.offer("guide", d.Guide("x", max_wait_s=2.0))
    queue.offer("tell", d.Tell("y", max_wait_s=30.0))
    assert queue.due(Floor.VOICE, 1.9) == [] and queue.due(Floor.VOICE, 2.0) == [["guide"]]
    assert queue.engine.expired(29.0) == () and queue.engine.expired(30.0) == ("tell",)


def test_a_fact_restarts_its_clock_at_every_caller_word() -> None:
    queue = Queue()
    queue.offer("note", d.Note("a=1"))
    undecided = {at: make_floor(Floor.UNDECIDED, since_caller_text_s=since) for at, since in ((4.0, 0.0), (8.9, 4.9), (9.0, 5.0))}
    assert queue.due(undecided[4.0], 4.0) == queue.due(undecided[8.9], 8.9) == []
    (release,) = queue.engine.due(undecided[9.0], 9.0)
    assert release.forced


def test_when_now_leaves_at_once() -> None:
    queue = Queue()
    queue.offer("tell", d.Tell("x", when="now"))
    queue.offer("note", d.Note("y", when="now"))
    owed = make_floor(Floor.CALLER, ack_owed=True, ack_owed_for="w1", speech_owed=True)
    releases = queue.engine.due(owed, 0.0)
    assert names(releases) == [["note"], ["tell"]] and not any(release.forced for release in releases)


# ---- the rules across kinds ---------------------------------------------------------------------------
def test_ack_window_blocks_all_but_own_answer() -> None:
    queue = Queue()
    for name, one in {"note": d.Note("a"), "guide": d.Guide("b"), "tell": d.Tell("c"), "stage": d.StageNote("s"),
                      "other": bound("w0", "t0"), "own": bound("w1"), "status": d.StatusLine("[task t1] Still working.", work_id="w1"),
                      "clip": d.Say(CLIP)}.items():
        queue.offer(name, one)
    owed = make_floor(Floor.WORKING, ack_owed=True, ack_owed_for="w1")
    assert queue.due(owed, 0.1) == [["own"]]
    assert {queue.engine.waiting_for(name) for name in ("note", "guide", "tell", "stage", "other", "status", "clip")} == {
        "acknowledgement owed"}
    (rules,) = queue.engine.due(owed, 8.0)                  # a guide or stage note at its cap may leave
    assert names([rules]) == [["stage", "guide"]] and rules.forced
    assert queue.due(make_floor(Floor.WORKING), 8.1)[0] == ["note"]


def test_ride_along_never_overrides_ack_rule() -> None:
    queue = Queue()
    queue.offer("note", d.Note("a"))
    assert queue.due(Floor.QUIET, 0.0) == []
    queue.offer("own", bound())
    owed = make_floor(Floor.QUIET, ack_owed=True, ack_owed_for="w1")
    assert queue.due(owed, 1.0) == [["own"]]
    queue.offer("later", bound("w2"), 2.0)
    assert queue.due(make_floor(Floor.QUIET), 2.0) == [["note"], ["later"]]


def test_speech_owed_serialises_prompts() -> None:
    queue, owed = Queue(), make_floor(Floor.QUIET, speech_owed=True)
    for name, one in {"tell": d.Tell("a"), "question": d.QuestionLine("b"), "status": d.StatusLine("c"),
                      "answer": d.AnswerLine(ANSWER), "guide": d.Guide("e"), "say": d.Say("f", exact="checked"),
                      "clip": d.Say(CLIP), "bound": bound()}.items():
        queue.offer(name, one)
    assert queue.due(owed, 0.0) == [["bound"]]
    assert {queue.engine.waiting_for(name) for name in ("tell", "question", "status", "answer", "guide", "say", "clip")} == {
        "speech owed"}
    # one line to be spoken in one step, in the order of rule 4
    order = [queue.due(Floor.QUIET, 1.0 + n) for n in range(7)]
    assert order == [[["guide"], ["question"]], [["answer"]], [["tell"]], [["say"]], [["clip"]], [["status"]], []]


def test_ride_along_on_quiet_line() -> None:                                    # T07, unit form
    queue = Queue()
    queue.offer("n1", d.Note("a"))
    queue.offer("n2", d.Note("b"))
    for at in (0.0, 5.0, 60.0):
        assert queue.due(Floor.QUIET, at) == [] and queue.engine.waiting_for("n1") == "quiet line"
    queue.offer("tell", d.Tell("x"), 60.0)
    assert queue.due(Floor.QUIET, 60.1) == [["n1", "n2"], ["tell"]]
    # the clock did not run on the quiet line, and only a clip playing is a quiet line for the model
    queue.offer("n3", d.Note("c"), 61.0)
    clip_plays = make_floor(Floor.VOICE, model_speaking=False)
    assert queue.due(clip_plays, 61.0) == queue.due(clip_plays, 90.0) == []
    assert queue.due(make_floor(Floor.UNDECIDED, since_caller_text_s=9.0), 94.0) == []
    assert queue.due(Floor.VOICE, 94.5) == [["n3"]]
    # a clip goes to the caller, not to the model
    queue.offer("n4", d.Note("d"), 95.0)
    queue.offer("clip", d.Say(CLIP), 95.0)
    assert queue.due(Floor.QUIET, 95.0) == [["clip"]]


def test_a_correction_leaves_after_the_notes() -> None:                         # rule 4
    for name, wanted in ((LIVE, [["stop"], ["note"], ["fix"]]), (BIDI, [["note", "fix"]])):
        queue = Queue(name)
        queue.offer("fix", d.Correct("We close at four."))
        if name == LIVE:
            queue.offer("stop", d.StopOrder("Stop."))
        queue.offer("note", d.HeardNote("They heard only this."))
        assert queue.due(make_floor(Floor.QUIET, gate="closed"), 0.0) == wanted


def test_the_waiting_clip_does_not_wait_for_speech_owed() -> None:
    queue, owed = Queue(), make_floor(Floor.WORKING, speech_owed=True)
    queue.offer("app", d.Say(CLIP, key="waiting"))
    queue.offer("goodbye", d.Say(CLIP, key="goodbye", source="runtime"))
    assert queue.due(owed, 0.0) == []
    queue.offer("waiting", d.Say(CLIP, key="waiting", source="runtime"), 0.1)
    assert queue.due(owed, 0.1) == [["waiting"]]


def test_key_supersedes_held() -> None:
    queue = Queue()
    assert queue.offer("old", d.Note("tier=silver", key="tier")) == ()
    assert queue.offer("other", d.Note("b=2")) == ()
    assert queue.offer("guide", d.Guide("x", key="tier")) == ()                 # another class
    assert queue.offer("new", d.Note("tier=gold", key="tier"), 1.0) == ("old",)
    assert queue.due(Floor.WORKING, 1.0)[0] == ["new", "other"]                 # in the place of the old one
    assert queue.offer("p1", d.ProgressNote("one", task_id="t1")) == ()
    assert queue.offer("p2", d.ProgressNote("two", task_id="t2")) == ()
    assert queue.offer("p3", d.ProgressNote("three", task_id="t1")) == ("p1",)
    assert queue.offer("s1", d.StageNote("a")) == () and queue.offer("s2", d.StageNote("b")) == ("s1",)
    assert queue.offer("s2", d.StageNote("b")) == ()                            # offered again after a lost link


def test_gate_rule_holds_requests_to_speak() -> None:
    for name in ROW_NAMES:
        if name.endswith("duplex-1"):
            continue
        for gate in ("closed", "exclusive"):
            queue = Queue(name)
            for key, one in {"tell": d.Tell("a"), "question": d.QuestionLine("b"), "answer": bound(), "status": d.StatusLine("c"),
                             "greeting": d.GreetingLine("e"), "say": d.Say("f", exact="checked"),
                             "now": d.Tell("g", when="now")}.items():
                queue.offer(key, one)
            queue.offer("fix", d.Correct("h"))
            shut = make_floor(Floor.WORKING, gate=gate)
            assert queue.due(shut, 0.1) == [["fix"]]        # the step of the sequence that owns the claim
            assert {queue.engine.waiting_for(item.receipt_id) for item in queue.engine.pending} == {"gate closed"}
            queue.offer("note", d.Note("a"), 1.0)
            assert queue.due(shut, 1.0) == [["note"]]       # it asks nobody to speak


def test_nothing_spoken_into_closed_gate() -> None:                             # T61, unit form
    queue = Queue()
    queue.offer("answer", bound())
    playing = make_floor(Floor.VOICE, model_speaking=False, gate="exclusive")
    for step in range(200):                                 # past its 5 s cap as well: it waits, and is not spent
        assert queue.due(playing, step * 0.1) == []
    assert queue.engine.expired(20.0) == () and queue.engine.waiting_for("answer") == "gate closed"
    assert queue.due(Floor.QUIET, 20.1) == [["answer"]]


def test_fresh_words_hold_bound_answer() -> None:
    def held() -> Queue:
        queue = Queue()
        queue.engine.fresh_words("t1", True)
        queue.offer("answer", bound())
        return queue

    quiet = {"caller_quiet_s": 0.3, "since_caller_text_s": 0.3}
    waiting = make_floor(Floor.VOICE, turn="undecided", **quiet)
    queue = held()
    assert queue.due(waiting, 0.0) == [] and queue.engine.waiting_for("answer") == "new caller words"
    queue.offer("another", bound("w2", "t2"))
    assert queue.due(waiting, 0.1) == [["another"]]         # only the task that the words are for
    queue.engine.fresh_words("t1", False)
    assert queue.due(waiting, 0.2) == [["answer"]]
    assert held().due(make_floor(Floor.WORKING, **quiet), 0.1) == [["answer"]]                   # the turn committed
    assert held().due(make_floor(Floor.WORKING, turn="undecided"), 0.1) == [["answer"]]          # the caller settled
    capped = held()
    assert capped.due(waiting, 4.9) == []
    (release,) = capped.engine.due(waiting, 5.0)
    assert release.forced


@pytest.mark.parametrize("name", ROW_NAMES)
def test_an_answer_waits_while_the_caller_talks(name: str) -> None:
    """The words that make it stale may still be on their way, and the voice's onset alone does not resolve them."""
    queue = Queue(name)
    queue.offer("answer", bound())
    talking = make_floor(Floor.CALLER, since_caller_text_s=9.0)
    assert queue.due(talking, 0.1) == [] and queue.engine.waiting_for("answer") == "caller talking"
    queue.engine.fresh_words("t1", True)
    onset = make_floor(Floor.VOICE, turn="committed", model_speaking=True)
    assert queue.due(onset, 0.6) == [] and queue.engine.waiting_for("answer") == "new caller words"
    assert queue.due(make_floor(Floor.QUIET, turn="committed"), 1.4) == [["answer"]]
    queue.offer("answer", bound(), 10.0)
    assert queue.due(talking, 14.9) == []
    (release,) = queue.engine.due(talking, 15.0)            # "hold, at most 5 s", also where the slot has no cap
    assert release.forced


def test_guaranteed_say_takes_floor_at_cap() -> None:
    queue = Queue()
    queue.offer("clip", d.Say(CLIP))
    talking = make_floor(Floor.CALLER, speech_owed=True, ack_owed=True, ack_owed_for="w1")
    assert queue.due(talking, 14.9) == [] and queue.engine.expired(14.9) == ()
    playing = make_floor(Floor.VOICE, gate="exclusive")     # another recording plays: they never overlap
    assert queue.due(playing, 15.0) == [] and queue.engine.expired(99.0) == ()
    (release,) = queue.engine.due(talking, 15.1)
    assert release.forced and names([release]) == [["clip"]]


def test_speech_waits_after_replace() -> None:
    def replaced() -> Queue:
        queue = Queue(BIDI)
        queue.offer("stage", d.StageNote("Book it."))
        queue.offer("tell", d.Tell("x"))
        assert queue.due(make_floor(Floor.QUIET, model_idle=True), 0.0) == [["stage"]]
        queue.engine.replaced(0.0)
        return queue

    idle, busy = make_floor(Floor.QUIET, model_idle=True), make_floor(Floor.VOICE, model_idle=False)
    queue = replaced()
    assert queue.due(idle, 0.5) == [] and queue.engine.waiting_for("tell") == "instructions just replaced"
    assert queue.due(idle, 1.0) == [["tell"]]               # speech_after_replace_s
    sooner = replaced()
    assert sooner.due(busy, 0.2) == [] and sooner.due(idle, 0.4) == [["tell"]]                   # the next ModelIdle
    clip = replaced()
    clip.offer("clip", d.Say(CLIP), 0.1)
    assert clip.due(idle, 0.1) == [["clip"]]                # our own audio needs no instructions


def test_unordered_row_releases_one_message() -> None:                          # rule 9, with lower()
    queue = Queue(BIDI)
    queue.offer("n1", d.Note("a"))
    queue.offer("n2", d.Note("b"))
    queue.offer("tell", d.Tell("x"))
    (release,) = queue.engine.due(make_floor(Floor.QUIET), 0.0)
    assert names([release]) == [["n1", "n2", "tell"]]
    ops = lower(release.items, release.items[0].plan, queue.row, Situation(0.0, 1, "7f3a", None, 0, "", ()), IdSource())
    assert len(ops) == 1


def test_context_update_ignored_is_detected_and_resent() -> None:               # T65, unit form: what a resend puts on the wire
    queue = Queue(BIDI)
    note = d.StageNote("Offer the earliest slot.", key="stage", retry=1)
    where = Situation(0.0, 1, "7f3a", "book", 2, "Prompt.", ())
    for at in (0.0, 3.0):                                   # the same receipt, offered again after the violation
        assert queue.offer("stage", note, at) == ()
        (release,) = queue.engine.due(make_floor(Floor.QUIET), at)
        ops = lower(release.items, release.items[0].plan, queue.row, where, IdSource())
        assert [type(op) for op in ops] == [ReplaceInstructions, AppendFact]
        assert isinstance(ops[1], AppendFact) and "Offer the earliest slot." in ops[1].text
        assert not any(isinstance(op, AppendRule) for op in ops)


def test_drop_stage_and_task_and_withdraw() -> None:
    queue = Queue()
    queue.offer("old", d.Guide("a"), stage_rev=1)
    queue.offer("session", d.Guide("b", lifetime="session"), stage_rev=1)
    queue.offer("new", d.Guide("c"), stage_rev=2)
    queue.offer("a1", bound())
    queue.offer("a2", d.AnswerLine(ANSWER, task_id="t1", task_rev=2))
    assert queue.engine.drop_stage(2) == ("old",) and queue.engine.drop_task("t1", 2) == ("a1",)
    assert queue.engine.withdraw("session") and not queue.engine.withdraw("session")
    assert [item.receipt_id for item in queue.engine.pending] == ["new", "a2"]
    assert queue.engine.waiting_for("a1") is None


def test_open_call_item_rides_on_its_answer() -> None:
    queue = Queue("gemini/gemini-live-duplex-1")
    queue.offer("note", d.Note("a", work_id="w1"))
    queue.offer("later", d.Note("b", work_id="w2"))
    assert queue.due(Floor.QUIET, 50.0) == [] and queue.engine.waiting_for("note")
    queue.offer("answer", bound(), 51.0)
    assert queue.due(Floor.QUIET, 51.0) == [["note", "answer"]]


# ---- the property ---------------------------------------------------------------------------------------
_SPEAKS = {d.Kind.TELL, d.Kind.QUESTION, d.Kind.ANSWER, d.Kind.STATUS, d.Kind.GREETING}


def _random_directive(rng: random.Random, number: int) -> d.Directive:
    text, task = f"text {number}", f"t{rng.randint(1, 3)}"
    made: list[Callable[[], d.Directive]] = [
        lambda: d.Note(text), lambda: d.Note(text, key=rng.choice("ab")), lambda: d.Guide(text),
        lambda: d.Guide(text, trusted=False), lambda: d.StageNote(text), lambda: d.Tell(text),
        lambda: d.Tell(text, trusted=False), lambda: d.QuestionLine(text), lambda: d.StatusLine(text),
        lambda: d.AnswerLine(text, task_id=task, task_rev=rng.randint(1, 2)),
        lambda: d.AnswerLine(text, task_id=task, task_rev=1, work_id=f"w{rng.randint(1, 2)}"),
        lambda: d.Say(CLIP), lambda: d.Say(text, exact="checked"), lambda: d.ProgressNote(text, task_id=task)]
    return rng.choice(made)()


def _random_floor(rng: random.Random, at: float, since: dict[str, float]) -> FloorState:
    floor = rng.choice(list(Floor))
    if floor in (Floor.CALLER, Floor.UNDECIDED) and rng.random() < 0.5:
        since["text"] = at
    owed = rng.random() < 0.2
    return make_floor(floor, gate=rng.choice(("open", "open", "open", "closed", "exclusive")), ack_owed=owed,
                      ack_owed_for="w1" if owed else None, speech_owed=rng.random() < 0.2,
                      model_speaking=floor is Floor.VOICE and rng.random() < 0.7, since_caller_text_s=at - since["text"])


@pytest.mark.parametrize("name", [LIVE, "openai/gpt-live-1.1", BIDI, "scripted/turn-based"])
def test_delivery_property_random_floors(name: str) -> None:
    released = forced_count = 0
    for seed in range(60):
        rng = random.Random(seed)
        queue, since = Queue(name), {"text": 0.0}
        waiting: dict[str, Pending] = {}
        stage, revisions = 1, dict.fromkeys(("t1", "t2", "t3"), 1)
        at, state = 0.0, make_floor()
        for number in range(250):
            at = round(at + rng.choice((0.02, 0.1, 0.5, 1.5)), 2)
            if rng.random() < 0.4:
                state = _random_floor(rng, at, since)
            else:
                state = make_floor(state.floor, **{key: getattr(state, key) for key in (
                    "gate", "ack_owed", "ack_owed_for", "speech_owed", "model_speaking")}, since_caller_text_s=at - since["text"])
            if rng.random() < 0.35:
                item = queue.item(f"r{number}", _random_directive(rng, number), at, stage_rev=stage)
                if (item.directive.task_rev or 1) >= revisions.get(item.directive.task_id or "", 0):
                    gone = queue.engine.offer(item)
                    waiting[item.receipt_id] = item
                    for old in gone:
                        assert type(waiting.pop(old).directive) is type(item.directive)
            if rng.random() < 0.03:
                stage += 1
                for old in queue.engine.drop_stage(stage):
                    assert waiting.pop(old).directive.lifetime == "stage"
            if rng.random() < 0.03:
                task = rng.choice(sorted(revisions))
                revisions[task] += 1
                for old in queue.engine.drop_task(task, revisions[task]):
                    assert waiting.pop(old).directive.task_id == task
            for old in queue.engine.expired(at):
                item = waiting.pop(old)
                assert item.plan.slot is not None and item.plan.slot.at_cap == "expire"
                assert at - item.issued_at >= (item.plan.slot.cap_s or 0.0) - 1e-6
            before = [item.receipt_id for item in queue.engine.pending]
            releases = queue.engine.due(state, at)
            assert sum(any(item.kind in _SPEAKS | {d.Kind.SAY} for item in release.items) for release in releases) <= 1
            by_kind: dict[tuple[d.Kind, Route], list[int]] = {}
            others = [item for release in releases for item in release.items]
            for release in releases:
                forced_count += release.forced
                for item in release.items:
                    released += 1
                    assert waiting.pop(item.receipt_id) is item
                    _check(item, release, state, at, others)
                    by_kind.setdefault((item.kind, item.plan.route), []).append(before.index(item.receipt_id))
                    # nothing stale
                    assert item.directive.lifetime != "stage" or item.stage_rev == stage
                    assert item.directive.task_rev is None or item.directive.task_rev >= revisions[item.directive.task_id or ""]
            if not any(release.forced for release in releases):
                assert all(order == sorted(order) for order in by_kind.values())                 # I13
            assert set(waiting) == {item.receipt_id for item in queue.engine.pending}
            assert all(queue.engine.waiting_for(name) for name in waiting)
    assert released > 1_000 and (forced_count or name == "scripted/turn-based")


def _check(item: Pending, release: Release, state: FloorState, at: float, together: list[Pending]) -> None:
    slot, clip = item.plan.slot, item.plan.route is Route.CLIP
    assert slot is not None
    where = state.floor
    if item.plan.route is Route.FACT and where is Floor.VOICE and not state.model_speaking:
        where = Floor.WORKING if state.work_open else Floor.QUIET
    if where in slot.hold_in:                               # rule 3: something else is going there anyway
        assert any(other.plan.route is not Route.CLIP and other is not item for other in together)
        assert where not in (Floor.CALLER, Floor.UNDECIDED) and not state.ack_owed
    elif where not in slot.send_in:                         # outside its slot: only forced, and not before its cap
        assert release.forced and slot.at_cap == "send" and at - item.issued_at >= (slot.cap_s or 0.0) - 1e-6
    if item.kind is d.Kind.NOTE and state.floor in (Floor.CALLER, Floor.UNDECIDED) and Floor.CALLER not in slot.send_in:
        assert release.forced                               # I12
    if state.ack_owed:
        own = item.plan.route is Route.WORK_ANSWER and item.directive.work_id == state.ack_owed_for
        assert own or (release.forced and (item.kind in (d.Kind.GUIDE, d.Kind.STAGE) or clip))
    if state.gate != "open" and item.kind in _SPEAKS | {d.Kind.SAY}:
        assert clip and state.gate == "closed"              # I20
    if state.speech_owed and item.kind in _SPEAKS | {d.Kind.SAY, d.Kind.GUIDE, d.Kind.STAGE}:
        assert item.plan.route is Route.WORK_ANSWER or (clip and release.forced)
