"""The admission pipeline, the commit guard, idempotency, shielded writes and drain."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, cast

import pytest

from easyv2v.brains.protocol import Question, Reply
from easyv2v.bridge.approvals import Approvals
from easyv2v.bridge.gateway import Gateway
from easyv2v.bridge.ledger import TaskLedger
from easyv2v.errors import EasyV2VError
from easyv2v.events import Problem, ToolDenied, ToolFinished, ToolRequested, ToolWaiting
from easyv2v.profiles import BALANCED, BridgePolicy
from easyv2v.session.ports import ToolDone
from easyv2v.steering.receipts import ReceiptState
from easyv2v.steering.stages import Stage
from easyv2v.tools import Allow, AskCaller, Deny, Replayed, ToolCall, ToolRefused, ToolRule, tool, tool_spec
from easyv2v.types import Floor, TaskStatus
from easyv2v.view import current_call
from tests.support.build import make_clip, make_row, make_tool
from tests.support.runtime import FakeRuntime

pytestmark = pytest.mark.usefixtures("stand_ins")
TEXT = {"type": "string"}


class Stages:
    """What the gateway needs of the StageMachine: the current stage and its refusal sentence."""
    def __init__(self) -> None:
        self.current: Stage | None = None
        self.revision = 0
        self.closed: set[str] = set()

    def allows(self, tool: str, any_stage: bool = False) -> str | None:
        return f"{tool} is not available in this stage." if tool in self.closed and not any_stage else None


class Caller:
    """Stands for Approvals: records each question and answers it, after `during` has run."""
    def __init__(self) -> None:
        self.replies: list[Reply] = []
        self.asked: list[tuple[Question, tuple[str, ...]]] = []
        self.during: Callable[[], object] = lambda: None

    async def ask(self, task_id: str, question: Question, *, values: Sequence[str] = ()) -> Reply:
        self.asked.append((question, tuple(values)))
        await asyncio.sleep(0)
        self.during()
        return self.replies.pop(0) if self.replies else Reply("timeout")


class Setup:
    """A gateway with the tools `book` (write), `look_up` (read) and `refund` (irreversible)."""
    def __init__(self, *, rules: dict[str, ToolRule] | None = None, approver: Any = None, allow_writes: bool = True,
                 confirm_writes: Any = "irreversible", **rule: Any) -> None:
        self.ran: list[tuple[str, dict[str, Any]]] = []
        self.release = asyncio.Event()
        self.release.set()
        self.failure: Exception | None = None
        self.runtime = FakeRuntime()
        self.ledger = TaskLedger("c1")
        self.stages, self.caller = Stages(), Caller()
        self.specs = {
            "book": make_tool("book", self._body("book"), properties={"day": TEXT}, **rule),
            "look_up": make_tool("look_up", self._body("look_up"), properties={"day": TEXT}, effect="read"),
            "refund": make_tool("refund", self._body("refund"), properties={"amount": {"type": "integer"}},
                                effect="irreversible", status_label="refunding"),
        }
        self.policy = BridgePolicy()
        self.gateway = Gateway(self.ledger, cast(Any, self.stages), rules or {}, self.specs,
                               make_row(allow_writes=allow_writes), replace(BALANCED, confirm_writes=confirm_writes), self.policy,
                               cast(Any, self.caller), approver, self.runtime)
        self.task()

    def task(self, parent: str | None = None) -> Any:
        """Open a task and return the gateway of its run."""
        record = self.ledger.open("book Friday", origin="handoff", provider_id=None, stage_rev=0, parent=parent)
        self.ledger.set_status(record.id, TaskStatus.RUNNING)
        self.tools: Any = self.gateway.for_task(record.id, 1)
        return self.tools

    def _body(self, name: str) -> Any:
        async def body(**arguments: Any) -> str:
            self.ran.append((name, arguments))
            await self.release.wait()
            if self.failure is not None:
                raise self.failure
            return f"{name} done"
        return body

    @property
    def denials(self) -> list[str]:
        return [event.rule for event in self.runtime.emitted(ToolDenied)]

    def statuses(self, task_id: str = "t1") -> list[str]:
        return [str(action.status) for action in self.ledger.get(task_id).actions]

    def floor(self, floor: Floor, advance: float = 0.0, **changes: Any) -> None:
        self.runtime.advance(advance)
        self.gateway.on_floor(self.runtime.set_floor(floor, **changes), self.runtime.now)


async def turns(count: int = 5) -> None:
    for _ in range(count):
        await asyncio.sleep(0)


def later(coro: Any) -> asyncio.Task[Any]:
    return asyncio.create_task(coro)


# ---- admission -------------------------------------------------------------------------------------------
async def test_admission_pipeline_order_and_each_denial() -> None:
    """Every step is broken at once, then repaired from the first to the last: each time the next step refuses."""
    def refuse(call: ToolCall, view: Any) -> Deny:
        return Deny("over the limit")
    gate: list[Any] = [refuse]
    s = Setup(allow_writes=False, gate=lambda call, view: gate[0](call, view))
    s.stages.closed.add("book")
    s.gateway.block_writes("monitor", s.runtime.now + 5)
    s.ledger.revise("t1", "make it Thursday")
    s.floor(Floor.CALLER)

    async def denied(rule: str, day: Any = "Friday") -> str:
        ruling = await s.tools.admit("book", {"day": day}, "call1")
        assert isinstance(ruling, Deny)
        assert s.denials[-1] == rule
        return ruling.reason
    assert "blocked" in await denied("closing", 7)
    s.gateway.unblock_writes("monitor")
    await denied("stale", 7)
    s.tools.revision = 2                                   # what an accepted steer() does
    assert "E411" in await denied("model", 7)
    s.gateway._row = make_row()
    assert "not available in this stage" in await denied("stage", 7)
    s.stages.closed.clear()
    assert "day must be of type string" in await denied("arguments", 7)
    waiting = later(denied("gate"))                        # step 7 holds a write back while the caller talks
    await turns()
    assert not waiting.done()
    s.floor(Floor.QUIET)
    assert "over the limit" in await waiting
    gate[0] = lambda call, view: AskCaller("Shall I book Friday?")
    s.caller.replies = [Reply("no", "make it Thursday")]
    assert 'They said: "make it Thursday"' in await denied("confirm")
    await denied("timeout")
    assert s.ran == [] and s.runtime.emitted(ToolFinished) == []
    assert len(s.runtime.emitted(ToolRequested)) == len(s.denials) == 8
    s.caller.replies = [Reply("yes", "yes")]
    assert await s.tools.admit("book", {"day": "Friday"}, "call1") == Allow()
    assert s.statuses()[-1] == "running"


async def test_closing_has_three_causes_and_reads_ignore_a_block() -> None:
    s = Setup()
    s.gateway.block_writes("stop_phrase", s.runtime.now + 60)
    assert await s.tools.call("look_up", day="Friday") == "look_up done"
    assert isinstance(await s.tools.admit("book", {"day": "Friday"}, "a"), Deny)
    s.runtime.advance(10.1)                                # a block lasts ten seconds at most
    assert isinstance(await s.tools.admit("book", {"day": "Friday"}, "b"), Allow)
    s.ledger.set_status("t1", TaskStatus.STOPPING)
    assert "asked to stop" in (await s.tools.admit("look_up", {"day": "Monday"}, "c")).reason
    s.task()
    s.gateway.close("the caller hung up")
    assert "hung up" in (await s.tools.admit("look_up", {"day": "Monday"}, "d")).reason


async def test_after_heard_clip_locks_every_tool() -> None:
    s = Setup()
    notice = make_clip("This call is recorded.", id="notice")
    s.stages.current = Stage("open", tools="all", after_heard=[notice])
    assert (await s.tools.admit("look_up", {"day": "Friday"}, "a")).reason.startswith("DENIED")
    assert s.denials == ["stage"]                          # by this rule the call replays the clip
    s.runtime.set_view(clips_heard=("notice",))
    assert await s.tools.call("look_up", day="Friday") == "look_up done"


async def test_undeclared_tool_is_a_write() -> None:
    s = Setup(rules={"known": ToolRule(effect="read")})
    assert (s.gateway.effect_of("mystery"), s.gateway.effect_of("known")) == ("write", "read")
    s.floor(Floor.CALLER)
    assert await s.tools.admit("known", {}, "a") == Allow()
    waiting = later(s.tools.admit("mystery", {}, "b"))
    await turns()
    assert not waiting.done()                              # the commit guard applies to it
    s.floor(Floor.QUIET)
    assert await waiting == Allow()
    assert s.ledger.write_admitted("t1")

    off = Setup(allow_writes=False)
    assert isinstance(await off.tools.admit("mystery", {}, "a"), Deny)
    assert await off.tools.call("look_up", day="Friday") == "look_up done"


async def test_allowed_now_never_waits() -> None:
    s = Setup(confirm="Shall I book {day}?")
    s.floor(Floor.CALLER)
    assert s.tools.allowed_now("book") is None             # neither the guard nor the question is reached
    assert s.caller.asked == [] and s.runtime.events == []
    s.stages.closed.add("book")
    refusal = s.tools.allowed_now("book")
    assert isinstance(refusal, Deny) and "not available" in refusal.reason
    assert s.denials == ["stage"]


async def test_arguments_are_checked_against_the_schema() -> None:
    s = Setup()
    s.specs["order"] = order = make_tool("order", s._body("order"), required=["items"], properties={
        "items": {"type": "array", "items": {"$ref": "#/$defs/item"}}, "note": {"anyOf": [TEXT, {"type": "null"}]},
        "size": {"enum": ["s", "m"]}})
    cast(dict[str, Any], order.parameters).update({"additionalProperties": False, "$defs": {"item": {
        "type": "object", "required": ["id"], "properties": {"id": {"type": "integer", "minimum": 1}}}}})
    for wrong, why in (({}, "items"), ({"items": [{}]}, "id"), ({"items": [{"id": 0}]}, "range"), ({"items": 3}, "array"),
                       ({"items": [], "note": 5}, "note"), ({"items": [], "size": "xl"}, "size"),
                       ({"items": [], "extra": 1}, "extra"), ({"items": [{"id": True}]}, "integer")):
        with pytest.raises(ToolRefused, match=why):
            await s.tools.call(order, **wrong)
    assert set(s.denials) == {"arguments"}
    assert await s.tools.call(order, items=[{"id": 1}], note=None, size="m") == "order done"


# ---- step 7: the commit guard ----------------------------------------------------------------------------
async def test_commit_guard_waits_for_caller_quiet_then_rechecks_revision() -> None:
    s = Setup()
    s.floor(Floor.CALLER)
    corrected = later(s.tools.admit("book", {"day": "Friday"}, "call1"))
    await turns()
    assert [event.name for event in s.runtime.emitted(ToolWaiting)] == ["book"]
    s.ledger.revise("t1", "no, Thursday")
    s.floor(Floor.QUIET, 0.5, caller_quiet_s=0.8)
    ruling = await corrected
    assert isinstance(ruling, Deny) and s.denials == ["stale"]
    assert s.ran == []

    again: Any = s.gateway.for_task("t1", 2)
    s.floor(Floor.CALLER)
    admitted = later(again.call("book", day="Thursday"))
    s.floor(Floor.QUIET, 0.5, caller_quiet_s=0.69)         # not yet quiet for 700 ms
    await turns()
    assert not admitted.done()
    s.floor(Floor.QUIET, 0.05, caller_quiet_s=0.74)
    assert await admitted == "book done"
    assert s.ran == [("book", {"day": "Thursday"})]


async def test_commit_guard_gives_a_plain_write_up_to_the_cap() -> None:
    s = Setup()
    s.floor(Floor.CALLER)
    admitted = later(s.tools.admit("book", {"day": "Friday"}, "call1"))
    await turns()
    s.floor(Floor.CALLER, 2.9)
    await turns()
    assert not admitted.done()
    s.floor(Floor.CALLER, 0.2)
    assert await admitted == Allow()


async def test_commit_guard_ignores_voice_speech() -> None:
    s = Setup()
    s.caller.replies = [Reply("yes", "yes")]
    s.floor(Floor.VOICE)
    assert await s.tools.call("book", day="Friday") == "book done"
    assert await s.tools.call("refund", amount=5) == "refund done"
    assert [event.for_ for event in s.runtime.emitted(ToolWaiting)] == ["the caller's answer"]


async def test_irreversible_denied_when_caller_never_stops() -> None:
    s = Setup()
    s.floor(Floor.CALLER)
    refund = later(s.tools.admit("refund", {"amount": 5}, "call1"))
    await turns()
    s.floor(Floor.CALLER, 3.1)
    assert "still talking" in (await refund).reason
    assert s.denials == ["timeout"] and s.ran == []


async def test_a_waiting_write_is_denied_at_once_when_the_call_closes() -> None:
    s = Setup()
    s.floor(Floor.CALLER)
    waiting = later(s.tools.admit("book", {"day": "Friday"}, "call1"))
    await turns()
    s.gateway.close("the caller hung up")
    assert isinstance(await waiting, Deny)
    assert s.denials == ["closing"]


# ---- step 6: idempotency ---------------------------------------------------------------------------------
async def test_idempotency_replay_and_repeatable() -> None:
    s = Setup()
    assert await s.tools.call("book", day="Friday") == "book done"
    assert await s.tools.admit("book", {"day": "Friday"}, "again") == Replayed("book done")
    assert await s.tools.call("book", day="Friday") == "book done"
    assert len(s.ran) == 1
    assert [event.replayed for event in s.runtime.emitted(ToolFinished)] == [False, True, True]
    assert await s.tools.call("book", day="Monday") == "book done"
    assert len(s.ran) == 2
    requested = s.runtime.emitted(ToolRequested)
    keys = [event.call.idempotency_key for event in requested]
    assert keys[0] == keys[1] == keys[2] != keys[3] and len(keys[0]) == 16

    # the same call twice at the same time: the second waits for the first
    s.release.clear()
    both = [later(s.tools.call("book", day="Sunday")) for _ in range(2)]
    await turns(10)
    s.release.set()
    assert await asyncio.gather(*both) == ["book done"] * 2
    assert len(s.ran) == 3

    s = Setup(repeatable=True)
    await s.tools.call("book", day="Friday")
    await s.tools.call("book", day="Friday")
    assert len(s.ran) == 2


async def test_two_equal_calls_ask_the_caller_once() -> None:
    s = Setup(confirm="Shall I book {day}?")
    s.caller.replies = [Reply("yes", "yes"), Reply("yes", "yes")]
    assert await asyncio.gather(*(s.tools.call("book", day="Friday") for _ in range(2))) == ["book done"] * 2
    assert (len(s.caller.asked), len(s.ran)) == (1, 1)


async def test_a_failed_write_is_not_tried_again_but_a_failed_read_is() -> None:
    s = Setup()
    s.failure = RuntimeError("line dropped")
    for name in ("book", "look_up"):
        with pytest.raises(RuntimeError, match="line dropped"):
            await s.tools.call(name, day="Friday")
    s.failure = None
    assert "not run again" in await s.tools.call("book", day="Friday")
    last = s.runtime.emitted(ToolFinished)[-1]
    assert (last.ok, last.replayed) == (False, True)
    assert await s.tools.call("look_up", day="Friday") == "look_up done"
    assert [name for name, _ in s.ran] == ["book", "look_up", "look_up"]


async def test_follow_up_shares_parent_key_namespace() -> None:
    s = Setup()
    await s.tools.call("book", day="Friday")
    child = s.task(parent="t1")
    assert await child.admit("book", {"day": "Friday"}, "b") == Replayed("book done")
    grandchild = s.task(parent="t2")
    assert await grandchild.admit("book", {"day": "Friday"}, "c") == Replayed("book done")
    assert await grandchild.admit("look_up", {"day": "Friday"}, "d") == Allow()       # a lookup may have changed
    unrelated = s.task()
    assert await unrelated.admit("book", {"day": "Friday"}, "e") == Allow()


# ---- step 8: gates and questions -------------------------------------------------------------------------
async def test_recheck_after_approval() -> None:
    s = Setup(confirm="Shall I book {day}?")
    s.caller.replies = [Reply("yes", "yes")]
    s.caller.during = lambda: s.stages.closed.add("book")
    assert isinstance(await s.tools.admit("book", {"day": "Friday"}, "a"), Deny)
    s.caller.replies = [Reply("yes", "yes")]
    s.stages.closed.clear()
    s.caller.during = lambda: s.ledger.revise("t1", "no, Thursday")
    assert isinstance(await s.tools.admit("book", {"day": "Friday"}, "b"), Deny)
    assert s.denials == ["stage", "stale"]
    assert s.ran == []


async def test_gate_exception_and_timeout_deny() -> None:
    def broken(call: ToolCall, view: Any) -> Any:
        raise ValueError("bad config")

    async def slow(call: ToolCall, view: Any) -> Allow:
        await asyncio.sleep(30)
        return Allow()
    for gate, rule in ((broken, "gate"), (slow, "timeout"), (lambda call, view: True, "gate")):
        s = Setup(gate=gate, gate_timeout_s=0.02 if gate is slow else 5.0)      # a plain gate runs in a real thread
        ruling = await s.tools.admit("book", {"day": "Friday"}, "a")
        assert isinstance(ruling, Deny) and "bad config" not in ruling.reason
        assert s.denials == [rule] and s.ran == []
        assert len(s.runtime.emitted(Problem)) == (1 if gate is broken else 0)


async def test_a_gate_may_rewrite_arguments_and_knows_its_call() -> None:
    seen: list[Any] = []

    def clamp(call: ToolCall, view: Any) -> Allow:
        seen.extend([current_call().tool_call, call, threading.current_thread() is threading.main_thread()])
        return Allow({"day": "Thursday"})
    s = Setup(gate=clamp)
    assert await s.tools.call("book", day="Friday") == "book done"
    assert s.ran == [("book", {"day": "Thursday"})]
    assert seen[0] is seen[1] and seen[2] is False         # a sync gate may block, so it leaves the loop
    s = Setup(gate=lambda call, view: Allow({"day": 5}))
    assert isinstance(await s.tools.admit("book", {"day": "Friday"}, "a"), Deny)
    assert s.denials == ["arguments"]


async def test_confirm_question_is_built_from_the_real_arguments() -> None:
    s = Setup(confirm="Shall I book {day} at 15:00?")
    s.caller.replies = [Reply("yes", "yes")]
    await s.tools.admit("book", {"day": "Friday"}, "a")
    assert s.caller.asked == [(Question("Shall I book Friday at 15:00?"), ("Friday",))]

    # an irreversible tool without a rule of its own gets a generated question
    s = Setup()
    assert isinstance(await s.tools.admit("refund", {"amount": 50}, "a"), Deny)
    assert s.caller.asked == [(Question("Shall I go ahead with refunding: amount 50?"), ("50",))]
    for setting, asked in (("irreversible", 0), ("all", 1)):
        s = Setup(confirm_writes=setting)
        await s.tools.admit("book", {"day": "Friday"}, "a")
        assert len(s.caller.asked) == asked

    s = Setup(confirm="Shall I book {date}?")              # a template that does not fit fails closed
    assert isinstance(await s.tools.admit("book", {"day": "Friday"}, "a"), Deny)
    assert s.denials == ["gate"] and s.caller.asked == []


async def test_a_question_names_the_defaults_of_the_arguments_that_were_left_out() -> None:
    @tool(effect="write", confirm="Shall I book {day} at {time}?")
    def reserve(day: str, time: str = "noon") -> str:
        """Book a day."""
        return f"{day} at {time}"
    spec = tool_spec(reserve)
    by_function = replace(spec, rule=replace(spec.rule, confirm=lambda call: f"Shall I book {call.arguments['time']}?"))
    for spec in (spec, by_function):
        s = Setup()
        s.caller.replies = [Reply("yes", "yes")]
        assert await s.tools.call(spec, day="Friday") == "Friday at noon"
        (_, values), = s.caller.asked
        assert values[-1].rstrip(".?!") == "noon" and s.runtime.emitted(Problem) == []

    # nobody knows the default of a tool that was not declared here: the agent is told what to add
    s = Setup(rules={"reserve": ToolRule(confirm="Shall I book {day} at {time}?")})
    ruling = await s.tools.admit("reserve", {"day": "Friday"}, "a")
    assert "'time'" in ruling.reason and s.denials == ["arguments"] and s.caller.asked == []


async def test_an_approval_keeps_what_your_code_changed_and_is_given_once() -> None:
    """The framework paused for an approval: ask() decides, and admission uses that ruling."""
    asked: list[Any] = []

    def supervisor(call: ToolCall, view: Any) -> Allow:
        asked.append(call.arguments)
        return Allow({"amount": 50})
    for s in (Setup(approver=supervisor), Setup(rules={"refund": ToolRule(effect="irreversible", gate=supervisor)})):
        asked.clear()
        question = Question("Refund 500?")
        assert (await s.tools._gateway.ask("t1", 1, question, tool="refund", arguments={"amount": 500})).approved
        assert await s.tools.call("refund", amount=500) == "refund done"
        assert s.ran == [("refund", {"amount": 50})] and asked == [{"amount": 500}] and s.caller.asked == []
        assert s.tools._gateway._approved == {}            # it was for this call only

    s = Setup(approver=lambda call, view: Allow({"amount": "all of it"}))      # what your code gives is checked like any other
    assert (await s.tools._gateway.ask("t1", 1, Question("Refund 500?"), tool="refund", arguments={"amount": 500})).approved
    assert isinstance(await s.tools.admit("refund", {"amount": 500}, "a"), Deny)
    assert s.denials == ["arguments"] and s.tools._gateway._approved == {}


def test_a_misspelled_effect_does_not_switch_the_question_off() -> None:
    with pytest.raises(EasyV2VError, match="E101.*did you mean 'irreversible'"):
        ToolRule(effect=cast(Any, "irreversable"))


async def test_the_idempotency_key_belongs_to_one_call() -> None:
    """Task ids start again in the next call, and one conversation id may serve all calls of a person."""
    keys = []
    for session_id in ("s_1", "s_1", "s_2"):
        s = Setup()
        s.runtime.set_view(session_id=session_id)
        await s.tools.call("book", day="Friday")
        keys.append(s.runtime.emitted(ToolRequested)[0].call.idempotency_key)
    assert keys[0] == keys[1] != keys[2]


async def test_a_tool_argument_may_have_any_name() -> None:
    def cut(path: str, inline: bool = False, fn: str = "", args: str = "") -> tuple[Any, ...]:
        return path, inline, fn, args
    s = Setup()
    assert await s.tools.call(cut, path="x", inline=True, fn="f", args="a") == ("x", True, "f", "a")


async def test_confirm_function_and_clip_question() -> None:
    s = Setup(confirm=lambda call: f"Shall I book {call.arguments['day']} for 30 dollars?")
    s.caller.replies = [Reply("yes", "yes")]
    assert await s.tools.admit("book", {"day": "Friday"}, "a") == Allow()
    (question, values), = s.caller.asked
    assert question.text == "Shall I book Friday for 30 dollars?"
    assert len(values) == 2 and "Friday" in values[0] and "30" in values[1]

    clip = make_clip("Do you accept the terms?")
    s = Setup(confirm=lambda call: clip)
    s.caller.replies = [Reply("yes", "yes")]
    assert await s.tools.admit("book", {"day": "Friday"}, "a") == Allow()
    assert s.caller.asked == [(Question(clip), ())]


async def test_a_spoken_approval_with_the_real_question_flow() -> None:
    """Gateway and Approvals together: a revision or a stage that moved while the caller was asked denies."""
    for case in ("yes", "stage", "revision"):
        s = Setup(confirm="Shall I book {day}?")
        approvals = Approvals(s.ledger, make_row(), s.policy, "en", s.runtime)
        s.gateway._approvals = approvals
        admitted = later(s.tools.admit("book", {"day": "Friday"}, "a"))
        await turns()
        assert s.ledger.get("t1").status is TaskStatus.ASKING
        receipt = s.runtime.issued[-1].move(ReceiptState.OBSERVED)
        approvals.on_receipt(receipt, s.runtime.now, s.runtime.now)
        if case == "revision":
            s.ledger.revise("t1", "no, Thursday")
            approvals.close_all("superseded", s.runtime.now)
        else:
            if case == "stage":
                s.stages.closed.add("book")
            s.runtime.advance(2.0)
            s.runtime.set_floor(Floor.QUIET, caller_quiet_s=0.8)       # long enough for a yes to count
            assert approvals.on_utterance_end("yes", s.runtime.now - 1.2, s.runtime.now)
        ruling = await admitted
        assert isinstance(ruling, Allow) is (case == "yes")
        assert s.denials == {"yes": [], "stage": ["stage"], "revision": ["stale"]}[case]


async def test_who_answers_an_approval() -> None:
    question, arguments = Question("Allow refund?"), {"amount": 5}

    async def ask(s: Setup) -> Reply:
        return await s.gateway.ask("t1", 1, question, tool="refund", arguments=arguments)
    # the tool's own gate, before anybody else
    s = Setup(rules={"refund": ToolRule(effect="irreversible", gate=lambda call, view: Deny("too much"))},
              approver=lambda call, view: Allow())
    assert await ask(s) == Reply("no", "too much")
    # then Session(approvals=)
    s = Setup(approver=lambda call, view: Allow())
    assert (await ask(s)).approved and s.caller.asked == []
    assert await s.tools.admit("refund", arguments, "a") == Allow()    # decided already: the caller is not asked
    assert s.caller.asked == []
    # else the caller, once
    s = Setup()
    s.caller.replies = [Reply("yes", "yes")]
    assert (await ask(s)).approved
    assert await s.tools.admit("refund", arguments, "a") == Allow()
    assert len(s.caller.asked) == 1
    assert isinstance(await s.tools.admit("refund", {"amount": 500}, "b"), Deny)      # another amount is another question
    assert len(s.caller.asked) == 2
    # nobody is asked about a tool that the stage has closed
    s.stages.closed.add("refund")
    assert (await ask(s)).kind == "no" and len(s.caller.asked) == 2


# ---- running ---------------------------------------------------------------------------------------------
async def test_gateway_run_shields_writes_and_cancels_reads() -> None:
    s = Setup()
    s.release.clear()
    read, write = later(s.tools.call("look_up", day="Friday")), later(s.tools.call("book", day="Friday"))
    await turns()
    assert len(s.ran) == 2 and s.gateway.writes_in_flight() == 1
    for run in (read, write):
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
    assert s.statuses() == ["failed", "running"]
    s.release.set()
    await s.runtime.settle()
    assert s.statuses() == ["failed", "ok"]
    assert [(done.task_id, done.ok) for done in s.runtime.posted if isinstance(done, ToolDone)] == [("t1", True)]


async def test_write_survives_cancel_of_its_run() -> None:
    s = Setup()
    s.release.clear()
    run = later(s.tools.call("book", day="Friday"))
    await turns()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert s.ledger.write_in_flight("t1")                  # "stopped" may not be said yet
    draining = later(s.gateway.drain(budget_s=5.0))
    await turns()
    s.release.set()
    await draining
    assert s.ran == [("book", {"day": "Friday"})]
    action, = s.ledger.get("t1").actions
    assert (action.status, action.result) == ("ok", "book done")
    assert not s.ledger.write_in_flight("t1") and s.gateway.writes_in_flight() == 0


@pytest.mark.virtual_time
async def test_drain_marks_unknown_at_budget() -> None:
    s = Setup()
    s.release.clear()
    run = later(s.tools.call("book", day="Friday"))
    await asyncio.sleep(0.1)
    began = asyncio.get_running_loop().time()
    await s.gateway.drain(budget_s=1.5)
    assert asyncio.get_running_loop().time() - began == pytest.approx(1.5)
    assert s.statuses() == ["unknown"] and s.gateway.writes_in_flight() == 0
    assert [item.ok for item in s.runtime.posted if isinstance(item, ToolDone)] == [False]
    s.release.set()                                        # it was not cancelled, and what it reports late changes nothing
    assert await run == "book done"
    assert s.statuses() == ["unknown"]


async def test_run_timeout_and_unfinished_calls() -> None:
    s = Setup(run_timeout_s=0.02)
    s.release.clear()
    with pytest.raises(TimeoutError):
        await s.tools.call("book", day="Friday")
    assert s.statuses() == ["unknown"]

    # admitted by an adapter whose run died before it could report
    s = Setup()
    await later(s.tools.admit("book", {"day": "Friday"}, "a"))
    await turns()
    assert s.statuses() == ["unknown"] and s.gateway.writes_in_flight() == 0
    # admitted in a hook that had a task of its own; the tool itself comes later
    s.tools.finished("a", ok=True, result="booked")
    assert s.statuses() == ["ok"]
    await later(s.tools.admit("book", {"day": "Monday"}, "b"))
    await turns()

    async def body() -> str:
        return "booked"
    assert await s.tools.run("b", body) == "booked"
    with pytest.raises(RuntimeError):                      # once per admission
        await s.tools.run("b", body)
    with pytest.raises(RuntimeError):
        await s.tools.run("never admitted", body)


async def test_a_parked_call_stays_open_and_is_gated_again() -> None:
    s = Setup()
    assert await s.tools.admit("book", {"day": "Friday"}, "a") == Allow()

    async def pauses() -> None:
        s.tools.parked("a")
        raise InterruptedError
    with pytest.raises(InterruptedError):
        await s.tools.run("a", pauses)
    assert s.statuses() == ["asking"] and s.runtime.emitted(ToolFinished) == []
    s.stages.closed.add("book")
    assert isinstance(await s.tools.admit("book", {"day": "Friday"}, "a"), Deny)
    s.stages.closed.clear()
    assert await s.tools.admit("book", {"day": "Friday"}, "a") == Allow()
    s.tools.finished("a", ok=True, result="booked")
    assert s.statuses() == ["ok"]


async def test_call_takes_functions_and_names() -> None:
    s = Setup()

    def plain(day: str) -> str:
        return f"{day} {current_call().tool_call.name}"    # type: ignore[union-attr]
    assert await s.tools.call(plain, day="Friday") == "Friday plain"
    assert s.gateway.effect_of("plain") == "write"
    with pytest.raises(EasyV2VError, match="E107") as caught:
        await s.tools.call("bok", day="Friday")
    assert "book" in caught.value.fix
    refused = Setup()
    refused.stages.closed.add("book")
    with pytest.raises(ToolRefused) as refusal:
        await refused.tools.call("book", day="Friday")
    assert refusal.value.reason.startswith(("DENIED", "<denied>"))


async def test_a_tool_that_ends_the_call() -> None:
    s = Setup(ends_call=True)
    s.failure = RuntimeError("no")
    with pytest.raises(RuntimeError):
        await s.tools.call("book", day="Friday")
    assert s.runtime.ended_calls == []
    s.failure = None
    await s.tools.call("book", day="Monday")
    assert [reason for _, reason in s.runtime.ended_calls] == ["book"]


async def test_the_record_carries_the_arguments() -> None:
    s = Setup()
    await s.tools.call("book", day="Friday")
    assert s.ledger.get("t1").actions[0].arguments == {"day": "Friday"}
    s = Setup(gate=lambda call, view: Allow({"day": "Thursday"}))
    assert isinstance(await s.tools.admit("book", {"day": "Friday"}, "a"), Allow)
    assert s.ledger.get("t1").actions[0].arguments == {"day": "Thursday"}


async def test_call_takes_a_bound_method() -> None:
    class Clinic:
        def __init__(self, city: str) -> None:
            self.city = city

        @tool(effect="read")
        async def look(self, name: str) -> str:
            return f"{name} in {self.city}"
    s = Setup()
    assert await s.tools.call(Clinic("Bern").look, name="Ada") == "Ada in Bern"
    assert s.gateway.effect_of("look") == "read"


async def test_a_gate_asked_from_a_synchronous_hook() -> None:
    """An agent that can only be stopped drives admit() one step, outside any task."""
    loop, seen = asyncio.get_running_loop(), []

    def step(gate: Any = None, **rule: Any) -> tuple[Setup, Any]:
        s, done = Setup(gate=gate, **rule), loop.create_future()

        def hook() -> None:
            assert asyncio.current_task() is None
            admission = s.tools.admit("book", {"day": "Friday"}, "a")
            try:
                admission.send(None)
            except StopIteration as end:
                done.set_result(end.value)
            else:
                admission.close()
                done.set_result("it waits")
        loop.call_soon(hook)
        return s, done

    def allow(call: ToolCall, view: Any) -> Allow:
        seen.append(threading.current_thread() is threading.main_thread())
        return Allow()

    async def quick(call: ToolCall, view: Any) -> Allow:
        return Allow()

    async def waits(call: ToolCall, view: Any) -> Allow:
        await asyncio.sleep(0)
        return Allow()
    s, done = step(allow)
    assert await done == Allow() and seen == [True] and s.statuses() == ["running"]
    assert await step(quick)[1] == Allow()
    s, done = step(lambda call, view: Deny("over the limit"))
    assert "over the limit" in (await done).reason and s.runtime.emitted(Problem) == []
    s, done = step(waits)
    assert await done == "it waits" and s.statuses() == ["denied"] and s.runtime.emitted(Problem) == []
    s, done = step(confirm=lambda call: "Shall I?")        # the question is built inline; its answer takes a while
    assert await done == "it waits" and len(s.caller.asked) == 1 and s.runtime.emitted(Problem) == []


@pytest.mark.parametrize("name", ["book", "look_up"])
@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
async def test_equal_calls_admitted_before_either_ran(name: str, order: tuple[str, str]) -> None:
    """The tool runs once, under the newest id."""
    s = Setup()
    for id in ("a", "b"):
        assert await s.tools.admit(name, {"day": "Friday"}, id) == Allow()
    for id in order:
        if id == "a":
            with pytest.raises(ToolRefused, match="made twice"):
                await s.tools.run("a", lambda: s.specs[name].run(day="Friday"))
        else:
            assert await s.tools.run("b", lambda: s.specs[name].run(day="Friday")) == f"{name} done"
    assert len(s.ran) == 1 and s.gateway.writes_in_flight() == 0 and s.statuses() == ["denied", "ok"]


# ---- an agent whose tools cannot wait (tool control ABORT) -----------------------------------------------
async def test_admission_at_once_runs_a_plain_gate_and_refuses_what_waits() -> None:
    """A tool node calls the hook inside a task, where admit() would send the gate to a thread and wait for it."""
    async def waits(call: ToolCall, view: Any) -> Allow:
        await asyncio.sleep(0)
        return Allow()

    def now(gate: Any = None, *, before: Callable[[Setup], object] = lambda s: None, **rule: Any) -> tuple[Setup, Any]:
        s = Setup(gate=gate, **rule)
        before(s)
        return s, s.tools._admit_now("book", {"day": "Friday"}, "a")
    assert asyncio.current_task() is not None
    s, ruling = now(lambda call, view: Allow())
    assert ruling == Allow() and s.statuses() == ["running"]
    s.tools.finished("a", ok=True, result="booked")
    assert s.tools._admit_now("book", {"day": "Friday"}, "b") == Replayed("booked")
    s, ruling = now(lambda call, view: Deny("over the limit"))
    assert "over the limit" in ruling.reason and s.denials == ["gate"]
    for s, ruling in (now(waits), now(lambda call, view: AskCaller("Shall I?")), now(confirm=lambda call: "Shall I?"),
                      now(before=lambda s: s.floor(Floor.CALLER))):
        assert "cannot wait" in ruling.reason and s.denials == ["timeout"]     # and the developer sees why
        assert s.statuses() == ["denied"] and s.gateway.writes_in_flight() == 0
        assert s.caller.asked == [] and s.runtime.emitted(Problem) == []       # the caller is not asked for nothing


async def test_a_call_admitted_at_once_is_unknown_when_its_run_is_cancelled() -> None:
    s = Setup(gate=lambda call, view: Allow())

    async def run() -> None:
        assert s.tools._admit_now("book", {"day": "Friday"}, "a") == Allow()
        await asyncio.sleep(3600)
    running = later(run())
    await turns()
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    await turns()
    assert s.statuses() == ["unknown"]


async def test_two_equal_calls_admitted_at_once_do_not_both_run() -> None:
    """Such an agent never calls run(), so the first call may be running although it does not look started."""
    s = Setup()
    assert s.tools._admit_now("book", {"day": "Friday"}, "a") == Allow()
    assert isinstance(s.tools._admit_now("book", {"day": "Friday"}, "b"), Deny) and s.denials == ["timeout"]
    assert s.statuses() == ["running", "denied"]
    assert s.tools._admit_now("book", {"day": "Monday"}, "c") == Allow()
