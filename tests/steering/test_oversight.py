"""Directors and monitors: what a check that failed, a slow check, a zero delay and a misspelled option lead to."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from easyv2v.brains.protocol import Answer, BrainContext, BrainEvent, BrainInfo, BrainTask, ToolControl
from easyv2v.errors import EasyV2VError
from easyv2v.oversight import DirectorPolicy, Monitor, Oversight, Speech, StopHeard, agent_director
from easyv2v.profiles import BALANCED, STRICT, BridgePolicy
from easyv2v.session.ports import MonitorVerdict
from easyv2v.types import Floor, TaskStatus
from tests.support import FakeRuntime, make_row, make_task, make_view

pytestmark = pytest.mark.usefixtures("simple_text", "simple_calls")

VIEW = make_view()


def overseer(runtime: FakeRuntime, *, directors: Any = (), monitors: Any = (), profile: Any = BALANCED) -> Oversight:
    return Oversight(directors, monitors, profile, BridgePolicy(), make_row(), "en", runtime)


def speech(text: str, new: str = "", *, final: bool = False) -> Speech:
    return Speech(text, new or text, "", 1, final, 200, None)


async def finish(runtime: FakeRuntime, oversight: Oversight) -> None:
    while runtime.tasks or runtime.posted:
        await runtime.settle()
        verdicts = [item for item in runtime.posted if isinstance(item, MonitorVerdict)]
        runtime.posted.clear()
        for item in verdicts:
            oversight.on_verdict(item.monitor, item.segment, item.result, item.at)


@pytest.mark.virtual_time
async def test_text_let_through_by_a_failed_check_is_not_checked() -> None:
    slow, broken = True, False

    async def judge(said: Speech) -> None:
        if broken:
            raise ValueError("judge is down")
        await asyncio.sleep(60 if slow else 0)

    for profile in (BALANCED, STRICT):
        slow, broken = True, False
        runtime = FakeRuntime()
        oversight = overseer(runtime, monitors=[Monitor(judge, mode="hold", timeout_ms=100, on_timeout="play")], profile=profile)
        oversight.on_voice_text(speech("We guarantee"), VIEW, 0.0)
        await finish(runtime, oversight)
        assert (oversight.passed(speech("We guarantee")), oversight.checked(speech("We guarantee"))) == (12, 0)
        broken = True
        oversight.on_voice_text(speech("We guarantee it"), VIEW, 0.0)
        await finish(runtime, oversight)
        assert (oversight.passed(speech("We guarantee it")), oversight.checked(speech("We guarantee it"))) == (15, 0)
        slow = broken = False                              # it sees the whole text, so everything is checked now
        oversight.on_voice_text(speech("We guarantee it all"), VIEW, 0.0)
        await finish(runtime, oversight)
        assert oversight.passed(speech("We guarantee it all")) == oversight.checked(speech("We guarantee it all")) == 19
    assert overseer(FakeRuntime()).checked(speech("abc")) == 3                  # nobody holds it back


@pytest.mark.virtual_time
async def test_a_slow_monitor_gets_every_fragment_in_new() -> None:
    seen: list[str] = []

    async def check(said: Speech) -> None:
        seen.append(said.new)
        await asyncio.sleep(0.5)

    runtime = FakeRuntime()
    oversight, text = overseer(runtime, monitors=[Monitor(check)]), ""
    for word in ("one", " two", " three", " four", " five"):
        text += word
        oversight.on_voice_text(speech(text, word), VIEW, 0.0)
    await finish(runtime, oversight)
    assert seen == ["one", " two three four five"]


def test_a_director_without_a_delay_waits_for_the_caller_without_spinning() -> None:
    reviews: list[float] = []

    class Coach:
        policy = DirectorPolicy(settle_ms=0, min_interval_s=0.0)

        def review(self, view: Any) -> None:
            reviews.append(runtime.now)

    runtime = FakeRuntime()
    oversight, looks = overseer(runtime, directors=[Coach()]), 0

    def deliver(item: Any) -> None:
        nonlocal looks
        if hasattr(item, "token"):
            looks += 1
            assert looks < 100
            oversight.on_timer(item.name, VIEW, runtime.now)

    runtime.on_input = deliver
    runtime.set_floor(Floor.CALLER, caller_talking=True)
    oversight.on_trigger("caller_turn", VIEW, runtime.now)
    runtime.advance(3.0)
    assert not reviews and 10 <= looks <= 31
    runtime.set_floor(Floor.QUIET, caller_talking=False)
    runtime.advance(0.1)
    assert len(reviews) == 1


def test_options_that_mean_nothing_are_refused() -> None:
    wrong: tuple[dict[str, Any], ...] = ({"mode": "held"}, {"mode": "Hold"}, {"hears": "agent"}, {"on_timeout": "pass"})
    for options in wrong:
        with pytest.raises(EasyV2VError) as caught:
            Monitor(lambda said: None, **options)
        assert caught.value.code == "EASYV2V_E101" and "use one of" in str(caught.value), options

    class Coach:
        def __init__(self, **options: Any) -> None:
            self.policy = DirectorPolicy(**options)

        def review(self, view: Any) -> None: ...

    for options in ({"settle_ms": -1}, {"min_interval_s": -0.1}, {"max_in_force": -1}):
        with pytest.raises(EasyV2VError) as caught:
            overseer(FakeRuntime(), directors=[Coach(**options)])
        assert caught.value.code == "EASYV2V_E107" and next(iter(options)) in str(caught.value)


class Remembers:
    """An agent that keeps one history per conversation id."""
    info = BrainInfo(name="memory", tools=ToolControl.NONE, memory="thread")

    def __init__(self) -> None:
        self.opened: list[str] = []

    async def open(self, conversation_id: str, **options: Any) -> Any:
        self.opened.append(conversation_id)
        return self

    async def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
        yield Answer("")

    async def aclose(self) -> None: ...


async def test_every_review_has_a_conversation_of_its_own() -> None:
    brain = Remembers()
    coach, checker = agent_director(brain, "Coach."), agent_director(brain, "Check.")
    for director in (coach, coach, checker):               # one turn of the call: "caller_turn", then "assistant_turn"
        await director.review(VIEW)
    assert len(set(brain.opened)) == 3 and all(name.startswith(f"{VIEW.session_id}:director:") for name in brain.opened)


def test_a_yes_that_names_what_to_cancel_is_no_stop_phrase() -> None:
    asking = make_view(tasks=(make_task(status=TaskStatus.ASKING, asking="Shall I cancel order 7?"),))
    for text, view, stops in (("Okay, cancel it.", asking, False), ("Okay, cancel it.", VIEW, True), ("Cancel it.", asking, True),
                              ("Okay, never mind.", asking, True), ("Stop.", asking, True)):
        found = overseer(FakeRuntime()).on_caller_partial(speech(text), view, 0.0)
        assert found == ((StopHeard(text),) if stops else ()), (text, stops)
