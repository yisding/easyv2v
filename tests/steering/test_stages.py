"""Stages: what they accept, what moves them, and what one move does."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest

from easyv2v import _clock
from easyv2v.errors import EasyV2VError
from easyv2v.steering.directives import Guide
from easyv2v.steering.receipts import Receipt
from easyv2v.steering.stages import Exit, Stage, StageMachine, check_guidance
from easyv2v.view import ConversationView
from tests.support import FakeReceipt, assistant, make_clip, make_row, make_tool, make_view

pytestmark = pytest.mark.usefixtures("simple_text", "simple_wrappers")


@pytest.fixture(autouse=True)
def _nothing_is_slow(monkeypatch: pytest.MonkeyPatch) -> None:
    """A busy test machine must not get a function taken off the loop."""
    monkeypatch.setattr(_clock, "perf", lambda: 1_000.0)


def yes(view: ConversationView) -> bool:
    return True


def no(view: ConversationView) -> bool:
    return False


def verified(view: ConversationView) -> bool:
    return bool(view.facts.get("verified"))


def clinic(**verify: Any) -> list[Stage]:
    return [Stage("verify", "Confirm the caller's name.", tools=["check_identity"],
                  **{"exits": {"schedule": verified, "help": None}, **verify}),
            Stage("schedule", "Offer the earliest slot.", tools=["find_slots", "book_slot"], exits=["help"]),
            Stage("help", tools="all")]


async def _run() -> str:
    return ""


# ---- moving ------------------------------------------------------------------------------------------------

def test_stage_go_is_atomic_and_calls_on_commit() -> None:
    note = FakeReceipt("r1", None)  # type: ignore[arg-type]
    seen: list[tuple[Any, ...]] = []

    def on_commit(before: Stage | None, after: Stage, revision: int, by: str) -> Receipt | None:
        # everything has changed already when the Core hears of it
        seen.append((before and before.name, after.name, revision, by, machine.current and machine.current.name,
                     machine.revision, machine.allows("find_slots")))
        return note

    machine = StageMachine(clinic(), on_commit=on_commit)
    assert machine.current is not None and (machine.current.name, machine.revision) == ("verify", 1)
    assert seen == []

    decision = machine.go("help", reason="asked for a person", by="tool")
    assert (decision.moved, decision.stage, decision.revision, decision.reason) == (True, "help", 2, "asked for a person")
    assert decision.receipt is note
    assert seen == [("verify", "help", 2, "tool", "help", 2, None)]

    refused = machine.go("verify")
    assert not refused.moved and refused.receipt is None and (refused.stage, refused.revision) == ("help", 2)
    assert "no exit to 'verify'" in refused.reason and "E407" in refused.reason
    assert len(seen) == 1 and machine.revision == 2


def test_first_stage_can_be_entered_once_without_a_new_revision() -> None:
    seen: list[tuple[Any, ...]] = []
    machine = StageMachine(clinic(), on_commit=lambda before, after, revision, by: seen.append(
        (before, after.name, revision, by)))
    assert machine.go("verify", by="start").moved
    assert seen == [(None, "verify", 1, "start")]
    assert not machine.go("verify").moved and len(seen) == 1


def test_guard_is_checked_on_request_and_fails_closed() -> None:
    machine = StageMachine(clinic())
    assert "is not met" in machine.go("schedule").reason             # no view yet: unknown is not true
    machine.evaluate(make_view(facts={"verified": False}))
    assert not machine.go("schedule").moved
    machine.view_now = lambda: make_view(facts={"verified": True})    # the session supplies the present
    assert machine.go("schedule").moved


def test_a_guard_that_raises_counts_as_false_and_is_reported() -> None:
    def broken(view: ConversationView) -> bool:
        raise KeyError("verified")

    problems: list[tuple[str, str]] = []
    machine = StageMachine(clinic(exits={"schedule": broken, "help": yes}))
    machine.on_problem = lambda code, message: problems.append((code, message))
    assert machine.evaluate(make_view()) == "help"                    # the next exit still gets its chance
    assert [code for code, _ in problems] == ["guard_failed"] and "KeyError" in problems[0][1]
    assert not machine.go("schedule").moved


def test_an_exit_found_open_is_not_asked_twice() -> None:
    asked: list[object] = []

    def guard(view: ConversationView) -> bool:
        asked.append(view)
        return len(asked) == 1

    machine = StageMachine(clinic(exits={"schedule": guard, "help": None}))
    assert machine.evaluate(make_view()) == "schedule"
    assert machine.go("schedule").moved and len(asked) == 1


def test_call_from_another_thread_goes_through_the_loop() -> None:
    asked: list[tuple[str, str, str]] = []
    machine = StageMachine(clinic())
    machine.off_loop = lambda name, reason, by: asked.append((name, reason, by))    # None: this is the loop's thread
    assert machine.go("help", reason="r", by="tool").moved and asked == [("help", "r", "tool")]


def test_no_stages_allow_everything() -> None:
    machine = StageMachine(())
    assert machine.current is None and machine.revision == 0
    assert machine.allows("anything") is None and machine.evaluate(make_view()) is None
    assert not machine.go("x").moved


def test_refusal_sentence_for_a_tool() -> None:
    machine = StageMachine([
        Stage("verify", "Confirm the caller's name and date of birth.", tools=["check_identity"], exits=["bare"]),
        Stage("bare")])
    assert machine.allows("check_identity") is None
    assert machine.allows("book_slot") == ("book_slot is not available in stage 'verify'. It has NOT run. "
                                           "Continue with: Confirm the caller's name and date of birth.")
    assert machine.allows("book_slot", any_stage=True) is None
    machine.go("bare")
    assert machine.allows("check_identity") == "check_identity is not available in stage 'bare'. It has NOT run."


# ---- what a stage accepts -------------------------------------------------------------------------------------

def test_stage_exits_list_mapping_and_exit() -> None:
    asked = Exit(None, auto=False)
    assert dict(Stage("a", exits=["b", "c"]).exit_map()) == {"b": asked, "c": asked}
    own = Exit(yes, auto=False)
    assert dict(Stage("a", exits={"b": None, "c": yes, "d": own}).exit_map()) == {"b": asked, "c": Exit(yes), "d": own}

    def machine(exits: Any) -> StageMachine:
        return StageMachine([Stage("a", exits=exits), Stage("b"), Stage("c")])

    view = make_view()
    assert machine(["b", "c"]).evaluate(view) is None                 # a list waits to be asked
    assert machine({"b": None, "c": yes}).evaluate(view) == "c"       # a guard goes by itself
    assert machine({"b": no, "c": yes}).evaluate(view) == "c"
    assert machine({"c": yes, "b": yes}).evaluate(view) == "c"        # declaration order
    by_request = machine({"b": Exit(yes, auto=False), "c": Exit(no, auto=False)})
    assert by_request.evaluate(view) is None
    assert not by_request.go("c").moved and by_request.go("b").moved
    assert machine({"b": Exit(None, auto=True), "c": None}).evaluate(view) is None     # nothing to become true


def test_guards_see_the_view() -> None:
    machine = StageMachine([Stage("a", exits={"b": lambda view: "bye" in view.last_assistant}), Stage("b")])
    assert machine.evaluate(make_view(assistant("hello"))) is None
    assert machine.evaluate(make_view(assistant("bye"))) == "b"


def test_stage_graph_validation() -> None:
    def fails(make: Callable[[], object], *parts: str) -> None:
        with pytest.raises(EasyV2VError) as caught:
            make()
        assert caught.value.code == "EASYV2V_E111"
        for part in parts:
            assert part in str(caught.value)

    fails(lambda: StageMachine([Stage("a"), Stage("a")]), "'a'")
    fails(lambda: StageMachine([Stage("verify", exits=["shedule"]), Stage("schedule")]), "'shedule'")
    fails(lambda: StageMachine([Stage("a", exits=["b"]), Stage("b"), Stage("island", exits=["a"])]), "'island'")
    fails(lambda: StageMachine("ab"), "list of Stage")  # type: ignore[arg-type]
    for option in ("tools", "exits", "enter", "after_heard"):
        bare: dict[str, Any] = {option: "book_slot"}
        fails(partial(Stage, "a", **bare), option, "'book_slot'")
    fails(lambda: Stage("a", after_heard=make_clip()), "after_heard")  # type: ignore[arg-type]
    fails(lambda: Stage("a", exits={"b": "yes"}), "'b'")  # type: ignore[dict-item]
    fails(lambda: Stage(""), "name")
    fails(lambda: Stage("a", tools=[object()]), "tools")  # type: ignore[list-item]
    StageMachine([Stage("a", exits=["b"]), Stage("b", exits=["a"])])                    # a circle is fine


def test_tool_names_from_every_kind_of_tool() -> None:
    def plain() -> None: ...
    spec = make_tool("from_spec", _run)
    foreign = SimpleNamespace(name="from_framework")
    stage = Stage("a", tools=["by_name", plain, spec, foreign])
    assert stage.tool_names() == frozenset({"by_name", "plain", "from_spec", "from_framework"})
    assert Stage("a").tool_names() == frozenset() and Stage("a", tools="all").tool_names() is None


def test_clips_to_be_heard_first() -> None:
    clip = make_clip(id="notice")
    assert Stage("a", after_heard=[clip, "terms"]).clip_ids() == ("notice", "terms")


def test_guidance_must_fit_one_message() -> None:
    long = Stage("verify", "Ask for the date of birth. " * 200)
    limited = make_row(capabilities={"append_limit_tokens": 500})
    with pytest.raises(EasyV2VError) as caught:
        check_guidance([Stage("ok", "Be brief."), long], limited)
    assert caught.value.code == "EASYV2V_E110" and "verify" in str(caught.value)
    check_guidance([Stage("ok", "Be brief.")], limited)
    check_guidance([long], make_row(capabilities={"append_limit_tokens": None}))


# ---- slow guards ------------------------------------------------------------------------------------------------

@pytest.mark.virtual_time
async def test_slow_guard_is_evaluated_one_step_late(monkeypatch: pytest.MonkeyPatch) -> None:
    wall = [1_000.0]
    monkeypatch.setattr(_clock, "perf", lambda: wall[0])
    problems: list[str] = []

    def slow(view: ConversationView) -> bool:
        wall[0] += 0.030
        return bool(view.facts.get("verified"))

    machine = StageMachine(clinic(exits={"schedule": slow, "help": None}))
    machine.on_problem = lambda code, message: problems.append(code)
    for _ in range(2):
        assert machine.evaluate(make_view(facts={})) is None
    assert problems == ["slow_inline_check"]

    ready = make_view(facts={"verified": True})
    assert machine.evaluate(ready) is None                            # started in a thread; no answer in this step
    await asyncio.sleep(0.01)
    assert machine.evaluate(ready) == "schedule"
    assert machine.go("schedule").moved
    assert problems == ["slow_inline_check"]


# ---- adversarial ----------------------------------------------------------------------------------------------

def test_async_guard_is_refused_and_an_awaitable_answer_fails_closed() -> None:
    async def later(view: ConversationView) -> bool:
        return False

    wrong: Any = later
    for exits in ({"schedule": wrong, "help": None}, {"schedule": Exit(wrong), "help": None},
                  {"schedule": Exit(wrong, auto=False), "help": None}):
        with pytest.raises(EasyV2VError) as caught:
            clinic(exits=exits)
        assert caught.value.code == "EASYV2V_E111" and "async" in str(caught.value)
    # the same thing hidden behind a plain function: a coroutine is truthy, so it must not count as "yes"
    problems: list[tuple[str, str]] = []
    machine = StageMachine(clinic(exits={"schedule": lambda view: later(view), "help": None}))
    machine.on_problem = lambda code, message: problems.append((code, message))
    assert machine.evaluate(make_view()) is None
    assert not machine.go("schedule").moved and machine.revision == 1
    assert [code for code, _ in problems] == ["guard_failed", "guard_failed"] and "awaitable" in problems[0][1]


def test_enter_and_after_heard_take_only_their_own_kind() -> None:
    options: tuple[dict[str, Any], ...] = ({"enter": ["Welcome."]}, {"enter": [make_clip()]}, {"after_heard": [42]},
                                           {"after_heard": [None]})
    for wrong in options:
        with pytest.raises(EasyV2VError) as caught:
            Stage("verify", **wrong)
        assert caught.value.code == "EASYV2V_E111"


def test_refused_moves_change_nothing_whatever_is_asked() -> None:
    commits: list[str] = []
    machine = StageMachine(clinic(), on_commit=lambda before, after, revision, by: commits.append(after.name))
    machine.view_now = lambda: make_view(facts={"verified": False})
    for name in ("", "schedule", "Schedule", "verify ", "nowhere", "help\n", "schedul"):
        decision = machine.go(name)
        assert not decision.moved and (decision.stage, decision.revision) == ("verify", 1), name
        assert "E407" in decision.reason, name
    assert "did you mean 'schedule'" in machine.go("schedul").reason
    assert commits == [] and machine.allows("book_slot") is not None and machine.allows("check_identity") is None


def test_authority_has_changed_even_when_the_commit_fails() -> None:
    def on_commit(before: Stage | None, after: Stage, revision: int, by: str) -> Receipt | None:
        raise RuntimeError("the connection is down")

    machine = StageMachine(clinic(), on_commit=on_commit)
    with pytest.raises(RuntimeError):
        machine.go("help")
    assert machine.current is not None and (machine.current.name, machine.revision) == ("help", 2)
    assert machine.allows("book_slot") is None                        # step 1 of 6.10 is done before anything else


def test_a_grant_is_for_the_very_next_request_only() -> None:
    answers = iter((True, False, False))
    machine = StageMachine(clinic(exits={"schedule": lambda view: next(answers), "help": None}))
    assert machine.evaluate(make_view()) == "schedule"
    assert not machine.go("nowhere").moved                            # the grant is spent on the request that followed
    assert not machine.go("schedule").moved                           # asked again: no longer true


def test_revision_counts_every_move_and_tools_follow_it() -> None:
    loop = [Stage("a", tools=["one"], exits=["b"]), Stage("b", tools=["two"], exits=["a"])]
    seen: list[tuple[str, int]] = []
    machine = StageMachine(loop, on_commit=lambda before, after, revision, by: seen.append((after.name, revision)))
    for step in range(1, 9):
        name = "ab"[step % 2]
        assert machine.go(name).revision == step + 1
        assert (machine.allows("one") is None) == (name == "a") and (machine.allows("two") is None) == (name == "b")
        assert machine.allows("one", any_stage=True) is None
    assert seen == [("ab"[step % 2], step + 1) for step in range(1, 9)]


def test_a_directive_of_a_stage_is_checked_when_the_stage_is_made() -> None:
    wrong: Any = "stages"
    with pytest.raises(EasyV2VError) as caught:
        Stage("verify", enter=[Guide("Be brief.", lifetime=wrong)])
    assert caught.value.code == "EASYV2V_E101" and "'stages'" in str(caught.value)
