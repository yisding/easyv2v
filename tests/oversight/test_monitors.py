"""Monitors, the hold and the stop-phrase reflex."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from easyv2v import _clock
from easyv2v.events import Problem, SteerDropped
from easyv2v.oversight import Block, GoToStage, Monitor, Oversight, Speech, StopHeard
from easyv2v.profiles import BALANCED, FAST, STRICT, BridgePolicy, Profile
from easyv2v.session.ports import MonitorVerdict
from easyv2v.steering.directives import Correct, Guide, Note, Tell
from easyv2v.view import ConversationView
from tests.support import FakeRuntime, make_row, make_view

pytestmark = pytest.mark.usefixtures("simple_text", "simple_calls")

VIEW = make_view()


@pytest.fixture(autouse=True)
def _nothing_is_slow(monkeypatch: pytest.MonkeyPatch) -> None:
    """A busy test machine must not get a function taken off the loop."""
    monkeypatch.setattr(_clock, "wall", lambda: 1_000.0)


def speech(text: str, *, segment: int = 1, final: bool = False, stage: str | None = None) -> Speech:
    return Speech(text, text, "", segment, final, 200, stage)


def promise(said: Speech) -> Block | None:
    return Block("promised a price", then=Correct("Prices are not guaranteed.")) if "guarantee" in said.text else None


class Watch:
    def __init__(self, *monitors: Monitor, profile: Profile = BALANCED, stop: tuple[str, ...] | None = None) -> None:
        self.runtime = FakeRuntime()
        self.oversight = Oversight((), monitors, profile, BridgePolicy(stop_phrases=stop), make_row(), "en", self.runtime)

    def voice(self, text: str, view: ConversationView = VIEW, **fields: Any) -> tuple[Any, ...]:
        return self.oversight.on_voice_text(speech(text, **fields), view, self.runtime.now)

    def caller(self, text: str, view: ConversationView = VIEW, **fields: Any) -> tuple[Any, ...]:
        return self.oversight.on_caller_partial(speech(text, **fields), view, self.runtime.now)

    def deliver(self) -> tuple[Any, ...]:
        """Hand every posted verdict back, as the Core does."""
        found: list[Any] = []
        verdicts = [item for item in self.runtime.posted if isinstance(item, MonitorVerdict)]
        self.runtime.posted.clear()
        for item in verdicts:
            found += self.oversight.on_verdict(item.monitor, item.segment, item.result, item.at)
        return tuple(found)

    async def finish(self) -> tuple[Any, ...]:
        found: tuple[Any, ...] = ()
        while self.runtime.tasks or self.runtime.posted:
            await self.runtime.settle()
            found += self.deliver()
        return found

    def problems(self) -> list[tuple[str, str]]:
        return [(event.code, event.message) for event in self.runtime.emitted(Problem)]


# ---- checks ---------------------------------------------------------------------------------------------------

def test_rule_check_answers_in_the_same_step_and_blocks_once() -> None:
    watch = Watch(Monitor(promise, name="price"))
    assert watch.voice("We") == ()
    block, = watch.voice("We guarantee", view=make_view(revision=5))
    assert (block.reason, block.block_writes) == ("promised a price", True)
    # a correction answers the voice: it is not tied to the caller's words, or their "what?" would cancel it
    assert (block.then.source, block.then.based_on, block.then.text) == ("monitor", None, "Prices are not guaranteed.")
    assert watch.oversight.blocked_by == "price"
    assert watch.voice("We guarantee it.") == () and watch.voice("We guarantee it.", final=True) == ()
    assert len(watch.voice("I guarantee", segment=2)) == 1


def test_two_monitors_that_trip_together_are_one_block() -> None:
    other = Monitor(lambda said: Block("too loud", block_writes=False), name="tone")
    watch = Watch(Monitor(promise, name="price"), other)
    block, = watch.voice("We guarantee")
    assert block.reason == "promised a price; too loud" and block.block_writes and block.then is not None
    assert watch.oversight.blocked_by == "price, tone"


def test_sides_stages_and_repeated_actions() -> None:
    seen: list[tuple[str, str]] = []

    def record(name: str) -> Callable[[Speech], Any]:
        def check(said: Speech) -> Any:
            seen.append((name, said.text))
            return [Note("angry"), GoToStage("help")] if name == "caller" else None
        return check

    watch = Watch(Monitor(record("voice"), stages=("verify",)), Monitor(record("caller"), hears="caller"))
    watch.voice("hi", stage="schedule")
    watch.voice("hi", stage="verify")
    note, move = watch.caller("this is", stage="verify")
    assert isinstance(note, Note) and note.source == "monitor" and move == GoToStage("help")
    assert watch.caller("this is bad") == ()                          # the same finding about a longer text
    assert len(watch.caller("again", segment=2)) == 2
    assert seen == [("voice", "hi"), ("caller", "this is"), ("caller", "this is bad"), ("caller", "again")]


def test_a_stage_key_is_not_taken_by_a_monitor() -> None:
    watch = Watch(Monitor(lambda said: Guide("faster", key="pace")))
    owned = make_view(in_force=(Guide("slower", key="pace", source="stage"),))
    assert watch.voice("x", view=owned) == ()
    assert [event.verb for event in watch.runtime.emitted(SteerDropped)] == ["guide"]


@pytest.mark.virtual_time
async def test_monitor_final_fragment_always_checked() -> None:
    seen: list[tuple[str, bool]] = []

    async def check(said: Speech) -> Block | None:
        seen.append((said.text, said.final))
        await asyncio.sleep(0.3)
        return promise(said)

    watch = Watch(Monitor(check, name="price"))
    for text in ("We", "We can", "We can surely", "We can surely guarantee"):
        assert watch.voice(text) == ()
    watch.voice("We can surely guarantee it.", final=True)            # arrives while the first check still runs
    watch.voice("Next", segment=2, final=True)
    block, = await watch.finish()
    assert block.reason == "promised a price"
    assert seen == [("We", False), ("We can surely guarantee it.", True), ("Next", True)]

    short: list[bool] = []
    inline = Watch(Monitor(lambda said: short.append(said.final)))
    inline.voice("Yes.", final=True)
    assert short == [True]


@pytest.mark.virtual_time
async def test_slow_inline_check_is_demoted(monkeypatch: pytest.MonkeyPatch) -> None:
    wall = [0.0]
    monkeypatch.setattr(_clock, "wall", lambda: wall[0])

    def check(said: Speech) -> Block | None:
        wall[0] += 0.030
        return promise(said)

    watch = Watch(Monitor(check, name="price"))
    watch.voice("We")
    assert watch.problems() == []                                     # once is forgiven
    watch.voice("We do")
    assert watch.problems() == [("slow_inline_check", "price")]
    before = wall[0]
    assert watch.voice("We guarantee") == () and wall[0] == before    # it did not run on the loop
    block, = await watch.finish()
    assert block.reason == "promised a price" and len(watch.problems()) == 1

    fast = Watch(Monitor(promise))
    for _ in range(20):
        fast.voice("We")
    assert fast.problems() == [] and not fast.runtime.tasks


# ---- the hold -----------------------------------------------------------------------------------------------------

def test_hold_arming_rules_and_arm_if_fails_closed() -> None:
    def hold(arm_if: Callable[[ConversationView], bool] | None = None, **fields: Any) -> Monitor:
        return Monitor(promise, name="price", mode="hold", arm_if=arm_if, **fields)

    risky = hold(lambda view: bool(view.facts.get("risky")))
    armed, calm = make_view(facts={"risky": True}), make_view(facts={})
    assert Watch(risky).oversight.hold_wanted(armed) and not Watch(risky).oversight.hold_wanted(calm)
    assert not Watch(hold()).oversight.hold_wanted(calm)
    assert not Watch(risky, profile=FAST).oversight.hold_wanted(armed)          # never
    assert Watch(risky, profile=STRICT).oversight.hold_wanted(calm)             # always
    assert not Watch(Monitor(promise, arm_if=lambda view: True)).oversight.hold_wanted(armed)      # it only observes

    elsewhere = Watch(hold(lambda view: True, stages=("schedule",)))
    assert elsewhere.oversight.hold_wanted(make_view(stage="schedule"))
    assert not elsewhere.oversight.hold_wanted(make_view(stage="verify"))

    staged = Watch(hold())
    staged.oversight.hold_stages = frozenset({"pay"})
    assert staged.oversight.hold_wanted(make_view(stage="pay")) and not staged.oversight.hold_wanted(make_view(stage="help"))

    tripped = Watch(hold())
    tripped.voice("We guarantee it.", final=True)
    for segment, wanted in ((2, True), (3, True), (4, False)):
        assert tripped.oversight.hold_wanted(calm) is wanted
        tripped.voice("Fine.", segment=segment, final=True)

    def broken(view: ConversationView) -> bool:
        raise KeyError("risky")

    unsure = Watch(hold(broken))
    assert unsure.oversight.hold_wanted(calm) and unsure.oversight.hold_wanted(calm)
    assert [code for code, _ in unsure.problems()] == ["arm_if_failed"]         # fails closed, reported once


def test_text_passed_for_the_player() -> None:
    watch = Watch(Monitor(promise, mode="hold"))
    watch.voice("We can")
    assert watch.oversight.passed(speech("We can")) == 6
    watch.voice("We can guarantee")
    assert watch.oversight.passed(speech("We can guarantee")) == 6    # what was blocked is never let through
    assert Watch(Monitor(promise)).oversight.passed(speech("We can")) == 6      # nobody holds it back


@pytest.mark.virtual_time
@pytest.mark.parametrize(("on_timeout", "profile", "dropped"), [
    (None, BALANCED, False), (None, STRICT, True), ("drop", BALANCED, True), ("play", STRICT, False), ("drop", FAST, False)])
@pytest.mark.parametrize("fails", ["timeout", "exception"])
async def test_a_check_that_fails_follows_on_timeout(on_timeout: Any, profile: Profile, dropped: bool, fails: str) -> None:
    async def check(said: Speech) -> None:
        if fails == "exception":
            raise ValueError("judge is down")
        await asyncio.sleep(60)

    watch = Watch(Monitor(check, name="judge", mode="hold", timeout_ms=400, on_timeout=on_timeout), profile=profile)
    watch.voice("Hello.", final=True)
    before = _clock.now()
    found = await watch.finish()
    assert _clock.now() - before == pytest.approx(0.4 if fails == "timeout" else 0.0)
    assert [code for code, _ in watch.problems()] == [f"monitor_{'timeout' if fails == 'timeout' else 'failed'}"]
    if dropped:
        block, = found
        assert isinstance(block, Block) and block.then is None and not block.block_writes
        assert watch.oversight.passed(speech("Hello.")) == 0
    else:
        assert found == () and watch.oversight.passed(speech("Hello.")) == 6


# ---- the stop reflex -------------------------------------------------------------------------------------------------

def test_stop_reflex_returns_stop_heard() -> None:
    order: list[str] = []
    watch = Watch(Monitor(lambda said: order.append(said.text), hears="caller"))
    assert watch.caller("I would like") == ()
    assert watch.caller("stop", segment=2) == (StopHeard("stop"),)
    assert watch.caller("stop it", segment=2) == ()                   # once per utterance
    assert watch.caller("stop it.", segment=2, final=True) == ()
    assert watch.caller("stop", segment=3) == (StopHeard("stop"),)
    assert order == ["I would like", "stop", "stop it", "stop it.", "stop"]      # the monitors still see it

    own = Watch(stop=("enough now",))
    assert own.caller("stop") == () and own.caller("enough now", segment=2) == (StopHeard("enough now"),)
    assert watch.voice("stop") == ()                                  # only the caller stops the voice


# ---- adversarial ----------------------------------------------------------------------------------------------

def test_monitor_actions_are_not_made_stale_by_caller_words() -> None:
    reflex = Monitor(lambda said: [Tell("One moment."), Tell("Mine.", based_on=3)] if "angry" in said.text else None,
                     hears="caller")
    watch = Watch(reflex)
    told, own = watch.caller("I am angry", view=make_view(revision=7))
    assert (told.source, told.based_on) == ("monitor", None)          # the next fragment raises caller_rev: it must stay
    assert (own.source, own.based_on) == ("monitor", 3)               # what the author set is kept


async def test_check_cancelled_by_its_own_code_still_reports() -> None:
    calls: list[str] = []

    async def gives_up(said: Speech) -> None:
        calls.append(said.text)
        raise asyncio.CancelledError

    watch = Watch(Monitor(gives_up, name="flaky"))
    assert watch.voice("one") == ()
    assert await watch.finish() == ()                                 # a verdict came back: the runner is free again
    assert watch.problems() == [("monitor_failed", "flaky: CancelledError()")]
    watch.voice("one two")
    await watch.finish()
    assert calls == ["one", "one two"]                                # not stuck behind the first check


async def test_check_cancelled_with_its_task_reports_nothing() -> None:
    started = asyncio.Event()

    async def slow(said: Speech) -> None:
        started.set()
        await asyncio.sleep(3600)

    watch = Watch(Monitor(slow, name="slow", timeout_ms=3_600_000))
    watch.voice("one")
    await started.wait()
    for task in list(watch.runtime.tasks.values()):                   # the session ends
        task.cancel()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not [item for item in watch.runtime.posted if isinstance(item, MonitorVerdict)] and not watch.problems()


def test_tripped_arms_every_monitor_of_a_merged_block() -> None:
    hold = [Monitor(promise, name=name, mode="hold") for name in ("price", "tone")]
    watch = Watch(*hold, Monitor(promise, name="other", mode="hold"))
    assert not watch.oversight.hold_wanted(VIEW)
    watch.oversight.tripped("price, tone", watch.runtime.now)         # Oversight.blocked_by, as the Core passes it on
    armed = {name: one.armed_for for name, one in watch.oversight._watches.items()}
    assert armed == {"price": 2, "tone": 2, "other": 0} and watch.oversight.hold_wanted(VIEW)
