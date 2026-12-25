"""session.steer: the verbs, what raises at the call site and what comes back as a refused receipt."""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from easyv2v.audio.formats import Clip
from easyv2v.errors import EasyV2VError
from easyv2v.profiles import BALANCED, Profile
from easyv2v.session.ports import AppCommand, Issued
from easyv2v.steering import planner
from easyv2v.steering.api import Steering
from easyv2v.steering.directives import AnswerLine, Correct, Directive, Guide, Note, Say, Silence, Tell
from easyv2v.steering.planner import PlanContext
from easyv2v.steering.receipts import Plan, Receipt, ReceiptBook, ReceiptState, Route
from easyv2v.types import LatencyClass, LatencyCost, Strength
from tests.support import FakeReceipt, FakeRuntime, calls_to, double, make_clip, make_row, make_view

pytestmark = pytest.mark.usefixtures("simple_text", "simple_wrappers", "simple_planner")

LIVE, DUPLEX = "openai/gpt-live-1.2", "gemini/gemini-live-duplex-1"


class Desk:
    """A Steering over a receipt book that only records."""
    def __init__(self, *, row: str = LIVE, profile: Profile = BALANCED, **context: Any) -> None:
        self.runtime = FakeRuntime()
        self.book = double(ReceiptBook, open=self._open, open_receipts=lambda: tuple(self.opened))
        self.steer = Steering(self.book, make_row(row), profile, self.runtime, lambda: PlanContext(**context))
        self.opened: list[Receipt] = []

    def _open(self, directive: Directive, plan: Plan, now: float) -> Receipt:
        receipt = FakeReceipt(f"r{len(self.opened) + 1}", directive, plan, issued=now)
        if plan.route is Route.REFUSED:
            receipt.move(ReceiptState.REFUSED, plan.refusal or "")
        self.opened.append(receipt)
        return receipt

    @property
    def last(self) -> Any:
        return self.opened[-1].directive


def test_steering_verbs_share_common_keywords() -> None:
    common = {"key": None, "when": "soon", "max_wait_s": None, "expect": None, "retry": 0, "otherwise": None,
              "min_strength": Strength.ADVISORY}
    missing = {"note": set(), "guide": set(), "tell": set(), "say": set(),
               "silence": {"when", "expect", "retry", "min_strength"}, "correct": {"when"}}
    for verb, absent in missing.items():
        parameters = inspect.signature(getattr(Steering, verb)).parameters
        for name, default in common.items():
            if name in absent:
                assert name not in parameters
                continue
            assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
            assert parameters[name].default == (1 if (verb, name) == ("tell", "retry") else default)


def test_every_verb_builds_its_directive() -> None:
    desk, clip, other = Desk(has_speaker=True), make_clip(), Note("later")
    common: dict[str, Any] = {"key": "k", "max_wait_s": 2.0, "otherwise": other}
    checked: dict[str, Any] = {**common, "retry": 2, "min_strength": Strength.ADVISORY}
    steer = desk.steer
    made = {
        steer.note("a", when="now", lifetime="stage", **checked): Note("a", when="now", lifetime="stage", **checked),
        steer.guide("b", lifetime="once", **checked): Guide("b", lifetime="once", **checked),
        steer.tell("c", when="now", **checked): Tell("c", when="now", **checked),
        steer.say(clip, interruptible=False, **checked): Say(clip, interruptible=False, **checked),
        steer.say("read me", exact="checked"): Say("read me", exact="checked"),
        steer.silence("why", until="resume", **common): Silence("why", until="resume", **common),
        steer.correct("d", clip=clip, **checked): Correct("d", clip=clip, **checked),
    }
    for receipt, wanted in made.items():
        assert receipt.directive == wanted
    assert desk.runtime.posted == [Issued(at=100.0, receipt_id=receipt.id) for receipt in desk.opened]


def test_a_wrong_argument_raises_at_the_call_site() -> None:
    desk = Desk()
    steer: Any = desk.steer
    wrong: list[tuple[Any, str]] = [
        (lambda: steer.say("x", exact="check"), "'checked'"), (lambda: steer.say(5, exact="checked"), "str or Clip"),
        (lambda: steer.tell("x", when="Now"), "'soon', 'now'"), (lambda: steer.note("x", when="later"), "'soon', 'now'"),
        (lambda: steer.guide("x", lifetime="stages"), "'once', 'stage', 'session'"), (lambda: steer.tell(None), "str"),
        (lambda: steer.tell("x", expect="free"), "Expect"), (lambda: steer.tell("x", otherwise="y"), "Directive"),
        (lambda: steer.tell("x", otherwise=Tell("y", when="Now")), "'soon', 'now'"),       # type: ignore[arg-type]
        (lambda: steer.tell("x", min_strength="native"), "Strength"), (lambda: steer.silence(until="next"), "'resume'"),
        (lambda: steer.correct("x", clip="y"), "Clip"), (lambda: steer.issue(Note(5)), "str")]     # type: ignore[arg-type]
    for call, fix in wrong:
        with pytest.raises(EasyV2VError) as caught:
            call()
        assert caught.value.code == "EASYV2V_E101" and fix in str(caught.value), fix
    assert desk.opened == [] and desk.runtime.posted == []


def test_say_text_without_speaker_raises_e404() -> None:
    desk = Desk()
    with pytest.raises(EasyV2VError) as caught:
        desk.steer.say("This call is recorded.")
    assert caught.value.code == "EASYV2V_E404" and "speaker" in str(caught.value)
    assert desk.opened == [] and desk.runtime.posted == []
    desk.steer.say(make_clip())
    desk.steer.say("in your own voice", exact="checked")
    Desk(has_speaker=True).steer.say("This call is recorded.")
    assert len(desk.opened) == 2
    with pytest.raises(EasyV2VError) as caught:                       # a Clip that holds only its words has no audio either
        desk.steer.say(Clip("This call is recorded."))
    assert caught.value.code == "EASYV2V_E404" and len(desk.opened) == 2
    Desk(has_speaker=True).steer.say(Clip("This call is recorded."))


def refuse(code: str, unless: str | None = None) -> Any:
    def plan(directive: Directive, row: object, profile: object, context: PlanContext) -> Plan:
        if unless is not None and getattr(context, unless):
            return Plan(Route.CLIP, Strength.ENFORCED, LatencyCost(LatencyClass.LOCAL))
        return Plan(Route.REFUSED, Strength.UNSUPPORTED, LatencyCost(LatencyClass.LOCAL), refusal=f"EASYV2V_{code}")
    return plan


def test_a_strength_out_of_reach_raises_at_the_call_site(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(planner, "plan", refuse("E405"))
    desk = Desk()
    with pytest.raises(EasyV2VError) as caught:
        desk.steer.tell("x", min_strength=Strength.ENFORCED)
    assert caught.value.code == "EASYV2V_E405" and desk.opened == []


def test_a_problem_of_the_situation_is_a_refused_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(planner, "plan", refuse("E403"))
    desk = Desk()
    assert desk.steer.note("x").state is ReceiptState.REFUSED
    monkeypatch.setattr(planner, "plan", refuse("E405", unless="has_speaker"))     # out of reach here, not in general
    assert desk.steer.note("x", min_strength=Strength.ENFORCED).state is ReceiptState.REFUSED
    assert desk.runtime.posted == []                                  # nothing for the loop to deliver


def test_plan_is_a_dry_run() -> None:
    desk = Desk()
    assert isinstance(desk.steer.plan(Note("x")), Plan)
    assert desk.opened == [] and desk.runtime.posted == [] and desk.runtime.ops == []


def test_guide_lifetime_follows_the_stages() -> None:
    plain, staged = Desk(), Desk(has_stages=True)
    plain.steer.guide("Be brief.")
    staged.steer.guide("Be brief.")
    assert (plain.last.lifetime, staged.last.lifetime) == ("session", "stage")
    staged.steer.guide("Be brief.", lifetime="session")
    assert staged.last.lifetime == "session"


def test_tell_retry_follows_the_profile_unless_given() -> None:
    quiet = Desk(profile=BALANCED.with_(reoffer_unheard=False))
    quiet.steer.tell("x")
    assert quiet.last.retry == 0
    quiet.steer.tell("x", retry=1)
    assert quiet.last.retry == 1
    normal = Desk()
    normal.steer.tell("x")
    assert normal.last.retry == 1 and type(normal.last.retry) is int


def test_closed_session_refuses_with_e408() -> None:
    desk = Desk()
    desk.steer.closed = True
    assert desk.steer.note("x").state is ReceiptState.REFUSED
    assert desk.opened[0].plan.refusal == "EASYV2V_E408" and desk.runtime.posted == []


def test_an_owed_answer_passes_while_closed() -> None:
    desk = Desk()
    desk.steer.closed = True
    owed = desk.steer.issue(AnswerLine("[task t1 - done] It is booked.", work_id="d1"))
    assert owed.state is not ReceiptState.REFUSED
    assert desk.runtime.posted == [Issued(at=100.0, receipt_id=owed.id)]
    refused = desk.steer.issue(Tell("We close at five."))
    assert refused.state is ReceiptState.REFUSED and refused.plan.refusal == "EASYV2V_E408"
    desk.runtime.on_loop = False                                      # an open receipt always reaches the book
    owed = desk.steer.issue(AnswerLine("[task t2 - done] It is booked.", work_id="d2"))
    assert owed.state is not ReceiptState.REFUSED and desk.runtime.posted[-1].args["receipt"] is owed  # type: ignore[union-attr]


def test_a_verb_on_another_thread_hands_its_receipt_to_the_loop() -> None:
    desk = Desk()
    desk.runtime.on_loop = False
    receipt = desk.steer.tell("We close at five.")
    assert calls_to(desk.book, "open") == []                          # the book belongs to the loop
    command, = desk.runtime.posted
    assert isinstance(command, AppCommand) and command.name == "adopt_receipt"
    assert command.args["receipt"] is receipt
    assert receipt.state is ReceiptState.HELD and receipt.directive == Tell("We close at five.", retry=1)
    assert receipt.timing.issued == 100.0

    desk.steer.closed = True
    assert desk.steer.note("x").state is ReceiptState.REFUSED and len(desk.runtime.posted) == 1


def test_resume_in_force_and_pending() -> None:
    desk, guide = Desk(), Guide("Be brief.")
    desk.steer.resume()
    assert desk.runtime.posted == [AppCommand(at=100.0, name="resume_gate")]
    desk.runtime.set_view(make_view(in_force=(guide,)))
    assert desk.steer.in_force == (guide,)
    receipt = desk.steer.note("x")
    assert desk.steer.pending == (receipt,)
