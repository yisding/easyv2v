"""Directors: when a review runs, and what becomes of its result."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import pytest

from easyv2v import _clock
from easyv2v.errors import EasyV2VError
from easyv2v.events import DirectorActed, Problem, SteerDropped
from easyv2v.oversight import Action, DirectorPolicy, EndCall, GoToStage, Oversight, StopWork
from easyv2v.profiles import BALANCED, BridgePolicy
from easyv2v.session.ports import ReviewDone
from easyv2v.steering.directives import Correct, Directive, Guide, Note, Say, Silence, StageNote, Tell
from easyv2v.types import Floor
from easyv2v.view import ConversationView, current_call
from tests.support import FakeRuntime, make_clip, make_row, make_view

pytestmark = pytest.mark.usefixtures("simple_text", "simple_calls")

EVERYTHING = (Note, Guide, Tell, Say, Correct, Silence, GoToStage, StopWork, EndCall)


@pytest.fixture(autouse=True)
def _nothing_is_slow(monkeypatch: pytest.MonkeyPatch) -> None:
    """A busy test machine must not get a function taken off the loop."""
    monkeypatch.setattr(_clock, "perf", lambda: 1_000.0)


def overseer(runtime: FakeRuntime, *directors: Any) -> Oversight:
    return Oversight(directors, (), BALANCED, BridgePolicy(), make_row(), "en", runtime)


def director(review: Callable[[ConversationView], Any] = lambda view: None, name: str = "coach", **policy: Any) -> Any:
    return SimpleNamespace(review=review, name=name, policy=DirectorPolicy(**policy))


def verdict(runtime: FakeRuntime) -> ReviewDone:
    found = [item for item in runtime.posted if isinstance(item, ReviewDone)]
    assert len(found) == 1
    runtime.posted.remove(found[0])
    return found[0]


class Room:
    """An Oversight with one director, and the wiring the Core gives it."""
    def __init__(self, item: Any) -> None:
        self.runtime = FakeRuntime()
        self.oversight = overseer(self.runtime, item)
        self.runtime.set_floor(Floor.QUIET)

    def judge(self, *actions: Action, based_on: int = 0, stage_rev: int = 0, name: str = "coach",
              now: float | None = None, **view: Any) -> tuple[Action, ...]:
        return self.oversight.on_review(name, based_on, stage_rev, actions, make_view(**view),
                                        self.runtime.now if now is None else now)

    def dropped(self) -> list[tuple[str, str]]:
        found = [(event.verb, event.reason) for event in self.runtime.emitted(SteerDropped)]
        self.runtime.events.clear()
        return found


def test_director_staleness_table() -> None:
    clip = make_clip()
    table: Sequence[tuple[Action, str, bool, bool]] = (                # verb, kept after new speech, after a new stage
        (Note("n"), "note", True, True), (Guide("g"), "guide", True, False), (Tell("t"), "tell", False, False),
        (Say(clip), "say", False, False), (Correct("c"), "correct", False, False), (Silence(), "silence", False, False),
        (GoToStage("help"), "go_to_stage", True, False), (StopWork(), "stop_work", False, False),
        (EndCall(), "end_call", False, False))
    for action, verb, after_speech, after_stage in table:
        for spoken, moved, kept in ((0, 0, True), (1, 0, after_speech), (0, 1, after_stage),
                                    (1, 1, after_speech and after_stage)):
            room = Room(director(may=EVERYTHING))
            found = room.judge(action, based_on=4, stage_rev=2, revision=4 + spoken, stage_revision=2 + moved)
            assert len(found) == kept, (verb, spoken, moved)
            if kept:
                assert room.runtime.emitted(DirectorActed)[0].actions == (verb,)
            else:
                assert room.dropped() == [(verb, "stale")] and not room.runtime.emitted(DirectorActed)


def test_accepted_actions_carry_their_origin() -> None:
    room = Room(director(may=EVERYTHING))
    tell, stage = room.judge(Tell("t", otherwise=Note("n")), GoToStage("help"), based_on=7, revision=7)
    assert isinstance(tell, Directive) and (tell.source, tell.based_on) == ("director", 7)
    assert tell.otherwise is not None and (tell.otherwise.source, tell.otherwise.based_on) == ("director", 7)
    assert stage == GoToStage("help")


def test_director_function_and_object() -> None:
    class Object:
        policy = DirectorPolicy(settle_ms=100)

        def __init__(self) -> None:
            self.seen: list[ConversationView] = []

        def review(self, view: ConversationView) -> Action:
            self.seen.append(view)
            return Note("from the object")

    def function(view: ConversationView) -> list[Action]:
        assert current_call().session_id                              # user code can reach the call
        return [Note("one"), Guide("two")]

    runtime, item = FakeRuntime(), Object()
    oversight = overseer(runtime, item, function, function)
    oversight.on_trigger("caller_turn", make_view(), runtime.now)
    assert {name: round(timer.due - runtime.now, 3) for name, timer in runtime.timers.items()} == {
        "oversight:Object": 0.1, "oversight:function": 0.6, "oversight:function_2": 0.6}

    oversight.on_timer("oversight:Object", make_view(revision=3, stage_revision=2), runtime.now)
    done = verdict(runtime)
    assert (done.director, done.based_on, done.stage_rev, done.result) == ("Object", 3, 2, Note("from the object"))
    assert item.seen[0].trigger == "caller_turn"
    oversight.on_timer("oversight:function", make_view(), runtime.now)
    done = verdict(runtime)
    kept = oversight.on_review(done.director, done.based_on, done.stage_rev, done.result, make_view(), runtime.now)
    assert [type(action) for action in kept] == [Note, Guide]

    with pytest.raises(EasyV2VError):
        overseer(runtime, "not a director")
    with pytest.raises(EasyV2VError) as caught:
        overseer(runtime, director(on=frozenset({"caller_turns"})))
    assert caught.value.code == "EASYV2V_E107" and "caller_turns" in str(caught.value)


@pytest.mark.virtual_time
async def test_async_director_function() -> None:
    async def coach(view: ConversationView) -> Action:
        await asyncio.sleep(0.5)
        return Note(current_call().session_id)

    room = Room(coach)
    room.oversight.on_timer("oversight:coach", make_view(revision=2), 100.0)
    assert room.runtime.posted == []                                  # the loop goes on meanwhile
    await room.runtime.settle()
    done = verdict(room.runtime)
    assert (done.based_on, done.result) == (2, Note(room.runtime.call_handle().session_id))


def test_director_review_starts_settle_ms_after_utterance_end() -> None:
    reviews: list[float] = []
    room = Room(director(lambda view: reviews.append(room.runtime.now), settle_ms=600))
    runtime, oversight = room.runtime, room.oversight

    def deliver(item: Any) -> None:
        if hasattr(item, "token"):
            oversight.on_timer(item.name, make_view(), runtime.now)

    runtime.on_input = deliver
    runtime.set_floor(Floor.VOICE)                                # the voice's reply does not delay it
    oversight.on_trigger("assistant_turn", make_view(), runtime.now)  # not in policy.on
    assert not runtime.timers
    oversight.on_trigger("caller_turn", make_view(), runtime.now)
    runtime.advance(0.59)
    assert reviews == []
    runtime.advance(0.02)
    assert reviews == [pytest.approx(100.6)]

    room.judge()                                                      # the review is over
    oversight.on_trigger("caller_turn", make_view(), runtime.now)
    assert runtime.timers["oversight:coach"].due == pytest.approx(102.6)       # min_interval_s after the last start
    runtime.set_floor(Floor.CALLER, caller_talking=True)              # they go on: it waits for the end of that, too
    runtime.advance(2.1)
    assert len(reviews) == 1
    runtime.set_floor(Floor.QUIET, caller_talking=False)
    runtime.advance(0.7)
    assert len(reviews) == 2


@pytest.mark.virtual_time
async def test_director_one_review_in_flight_and_coalescing() -> None:
    release, started = asyncio.Event(), list[int]()

    async def coach(view: ConversationView) -> None:
        started.append(view.revision)
        await release.wait()

    room = Room(director(coach, min_interval_s=0.0))
    oversight, runtime = room.oversight, room.runtime
    oversight.on_timer("oversight:coach", make_view(revision=1), 100.0)
    await asyncio.sleep(0)
    for revision in (2, 3, 4):
        oversight.on_trigger("caller_turn", make_view(revision=revision), 101.0)
        runtime.timers.clear()
        oversight.on_timer("oversight:coach", make_view(revision=revision), 102.0)
    await asyncio.sleep(0)
    assert started == [1]

    release.set()
    await runtime.settle()
    done = verdict(runtime)
    oversight.on_review(done.director, done.based_on, done.stage_rev, done.result, make_view(revision=4), 103.0)
    assert list(runtime.timers) == ["oversight:coach"]                # three triggers, one follow-up
    runtime.timers.clear()
    oversight.on_timer("oversight:coach", make_view(revision=4), 104.0)
    await runtime.settle()
    assert started == [1, 4]
    done = verdict(runtime)
    oversight.on_review(done.director, done.based_on, done.stage_rev, done.result, make_view(revision=4), 105.0)
    assert not runtime.timers


@pytest.mark.virtual_time
@pytest.mark.parametrize("fails", ["timeout", "exception"])
async def test_failed_review_is_no_action_and_a_problem(fails: str) -> None:
    async def coach(view: ConversationView) -> Action:
        if fails == "exception":
            raise ValueError("no such patient")
        await asyncio.sleep(60)
        return Note("too late")

    room = Room(director(coach, timeout_s=2.0))
    room.oversight.on_timer("oversight:coach", make_view(), 100.0)
    before = _clock.now()
    await room.runtime.settle()
    assert _clock.now() - before == pytest.approx(2.0 if fails == "timeout" else 0.0)
    done = verdict(room.runtime)
    assert room.oversight.on_review("coach", 0, 0, done.result, make_view(), 102.0) == ()
    problem, = room.runtime.emitted(Problem)
    assert problem.code == f"director_{'timeout' if fails == 'timeout' else 'failed'}" and not problem.fatal

    room.oversight.on_timer("oversight:coach", make_view(), 110.0)    # it is not stuck
    assert room.runtime.tasks
    await room.runtime.settle()


def test_only_allowed_actions() -> None:
    room = Room(director(may=(Note, Guide)))
    assert room.judge(Tell("t"), EndCall(), StageNote("sneaky")) == ()
    assert room.judge(Note("n", otherwise=Tell("t"))) == ()           # nor behind an allowed one
    assert room.dropped() == [("tell", "not allowed"), ("end_call", "not allowed"), ("stage", "not allowed"),
                              ("note", "not allowed")]
    room.judge("nonsense")  # type: ignore[arg-type]
    assert [event.code for event in room.runtime.emitted(Problem)] == ["director_failed"]


def test_guides_are_not_repeated_and_not_piled_up() -> None:
    room = Room(director(max_in_force=2))
    first, second = Guide("one"), Guide("two", key="pace")
    in_force: Any = room.judge(first, second)
    assert len(in_force) == 2
    assert room.judge(Guide("one"), in_force=in_force) == () and room.dropped() == [("guide", "already in force")]
    assert room.judge(Guide("three"), in_force=in_force) == ()
    (verb, reason), = room.dropped()
    assert verb == "guide" and "E408" in reason
    assert len(room.judge(Guide("faster", key="pace"), in_force=in_force)) == 1        # replaces its own
    assert len(room.judge(Guide("three"), in_force=(in_force[0],))) == 0               # "faster" may still be waiting
    assert len(room.judge(Guide("three"), in_force=(in_force[0],), now=200.0)) == 1    # it never came into force


def test_one_spoken_action_per_interval() -> None:
    room = Room(director(may=EVERYTHING, spoken_every_s=8.0))
    assert len(room.judge(Tell("one"), Correct("two"), now=100.0)) == 1
    assert room.judge(Tell("three"), now=107.9) == () and len(room.judge(Note("n"), now=107.9)) == 1
    assert len(room.judge(Tell("four"), now=108.0)) == 1


@pytest.mark.parametrize(("owner", "kept"), [("app", 0), ("agent", 0), ("stage", 0), ("monitor", 0), ("director", 1)])
def test_a_key_of_somebody_above_is_left_alone(owner: Any, kept: int) -> None:
    room = Room(director())
    mine = Guide("faster", key="pace")
    assert len(room.judge(mine, in_force=(Guide("slower", key="pace", source=owner),))) == kept
    assert len(room.judge(Note("x", key="pace"), in_force=(Guide("slower", key="pace", source=owner),))) == 1


@pytest.mark.virtual_time
async def test_slow_director_function_leaves_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    wall = [0.0]
    monkeypatch.setattr(_clock, "perf", lambda: wall[0])

    def coach(view: ConversationView) -> Action:
        wall[0] += 0.030
        return Note("n")

    room = Room(coach)
    for _ in range(2):
        room.oversight.on_timer("oversight:coach", make_view(), 100.0)
        assert not room.runtime.tasks
        room.judge(verdict(room.runtime).result)  # type: ignore[arg-type]
    assert [(event.code, event.message) for event in room.runtime.emitted(Problem)] == [("slow_inline_check", "coach")]
    room.oversight.on_timer("oversight:coach", make_view(), 100.0)
    assert room.runtime.posted == [] and room.runtime.tasks
    await room.runtime.settle()
    assert verdict(room.runtime).result == Note("n")


@pytest.mark.virtual_time
async def test_a_director_class_gives_one_object_per_call() -> None:
    made: list[Any] = []

    class Coach:
        def __init__(self) -> None:
            made.append(self)
            self.views: list[ConversationView] = []

        async def review(self, view: ConversationView) -> Action:
            self.views.append(view)
            return Note("n")

    rooms = [Room(Coach), Room(Coach)]
    assert len(made) == 2 and made[0] is not made[1]
    view = make_view()
    rooms[0].oversight.on_timer("oversight:Coach", view, 100.0)
    await rooms[0].runtime.settle()
    done = verdict(rooms[0].runtime)
    assert done.director == "Coach" and done.result == Note("n")
    assert made[0].views == [view] and made[1].views == []


# ---- adversarial ----------------------------------------------------------------------------------------------

async def test_review_cancelled_by_its_own_code_frees_the_director() -> None:
    reviews: list[int] = []

    async def gives_up(view: ConversationView) -> None:
        reviews.append(view.revision)
        raise asyncio.CancelledError

    room = Room(director(gives_up))
    views = [make_view(), make_view(revision=1)]

    def deliver(item: Any) -> None:
        if hasattr(item, "token"):
            room.oversight.on_timer(item.name, views[0], room.runtime.now)

    room.runtime.on_input = deliver
    room.oversight.on_trigger("caller_turn", views[0], room.runtime.now)
    room.runtime.advance(0.6)
    await room.runtime.settle()
    done = verdict(room.runtime)                                      # the review reported, although it never returned
    assert isinstance(done.result, asyncio.CancelledError)
    assert room.oversight.on_review(done.director, done.based_on, done.stage_rev, done.result, make_view(), 101.0) == ()
    assert [event.code for event in room.runtime.emitted(Problem)] == ["director_failed"]
    del views[0]
    room.oversight.on_trigger("caller_turn", views[0], room.runtime.now)
    room.runtime.advance(2.0)
    await room.runtime.settle()
    assert reviews == [0, 1]                                          # the next review started: nothing stayed in flight
