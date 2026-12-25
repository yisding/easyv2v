"""Edges found in review: leases on questions, ids that were never closed, what a stop and a teardown leave behind."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest

from easyv2v.brains.protocol import Question
from easyv2v.bridge.ledger import TaskLedger
from easyv2v.events import Problem, ToolDenied
from easyv2v.prompts import text as wrap
from easyv2v.steering.directives import QuestionLine
from easyv2v.steering.receipts import ReceiptState
from easyv2v.testing.brain import Call, ScriptedBrain
from easyv2v.tools import AskCaller, ToolCall, ToolRefused
from easyv2v.types import TaskStatus, Told
from tests.bridge.rig import BIDI, Rig
from tests.bridge.test_gateway import Setup, turns
from tests.support import make_tool

TEXT = {"type": "string"}
GPT = "openai/gpt-live-1.2"


# ---- questions need the lease too ----
async def test_a_run_without_its_lease_puts_no_question_to_the_caller() -> None:
    s = Setup()
    s.caller.replies = []
    s.ledger.revise("t1", "book Monday instead")
    late = await s.gateway.ask("t1", 1, Question("Which office?", kind="open"))
    assert late.kind == "superseded" and not s.caller.asked          # the run of revision 1 is not the newest

    s.ledger.set_status("t1", TaskStatus.STOPPING)
    assert (await s.gateway.ask("t1", 2, Question("Which office?"))).kind == "closed"
    assert not s.caller.asked                                        # the caller asked to stop: nothing more is asked

    other = Setup()
    other.gateway.close("the caller hung up")
    assert (await other.gateway.ask("t1", 1, Question("Which office?"))).kind == "closed"
    assert not other.caller.asked


async def test_slow_gate_puts_no_question_for_a_superseded_call() -> None:
    """Your gate may take seconds. What it asks for is put to the caller only if the call may still run."""
    checked = asyncio.Event()

    async def gate(call: ToolCall, view: Any) -> AskCaller:
        await checked.wait()
        return AskCaller("Shall I book it?")

    s = Setup(gate=gate)
    calling = asyncio.ensure_future(s.tools.call("book", day="Friday"))
    await turns()
    s.ledger.revise("t1", "book Monday instead")                     # the caller changed the request meanwhile
    checked.set()
    with pytest.raises(ToolRefused):
        await calling
    assert not s.caller.asked and not s.ran
    assert [event.rule for event in s.runtime.emitted(ToolDenied)] == ["stale"]

    # the same for a framework's approval pause that names the tool
    checked.clear()
    paused = Setup(gate=gate)
    asking = asyncio.ensure_future(paused.gateway.ask("t1", 1, Question("Book?"), tool="book", arguments={"day": "Friday"}))
    await turns()
    paused.gateway.close("the caller hung up")
    checked.set()
    assert (await asking).kind == "closed" and not paused.caller.asked


async def test_callable_confirm_puts_no_question_after_a_stop() -> None:
    built = asyncio.Event()

    async def confirm(call: ToolCall) -> str:
        await built.wait()
        return f"Shall I book {call.arguments['day']}?"

    s = Setup(confirm=confirm)
    calling = asyncio.ensure_future(s.tools.call("book", day="Friday"))
    await turns()
    s.ledger.set_status("t1", TaskStatus.STOPPING)
    built.set()
    with pytest.raises(ToolRefused):
        await calling
    assert not s.caller.asked and not s.ran


# ---- every provider id is closed once (I9) ----
async def test_given_up_answer_still_closes_its_provider_id() -> None:
    """A bound answer that never left, given up after expire_after_turns caller turns: its id is closed as context."""
    rig = Rig(GPT)
    run = await rig.running("Is Thursday free?")
    run.answer("Thursday is free.")
    await rig.turn()
    (line,) = rig.answers
    assert line.directive.work_id == "w1" and line.state is ReceiptState.HELD
    for _ in range(rig.policy.expire_after_turns):
        assert rig.ledger.unanswered() == ("w1",)
        rig.results.on_caller_turn(rig.now)
    assert rig.task().told is Told.GAVE_UP and rig.answers[0].state is ReceiptState.CANCELLED
    assert rig.ledger.unanswered() == ()
    (closed,) = rig.works
    assert (closed.work_id, closed.form) == ("w1", "silent") and "Thursday is free." in closed.text

    # an answer that had left closed its id itself: nothing is sent to it again
    sent = Rig(GPT)
    run = await sent.running("Is Thursday free?")
    run.answer("Thursday is free.")
    await sent.turn()
    sent.move(sent.answers[0], ReceiptState.SENT, ReceiptState.INCONCLUSIVE)
    for _ in range(sent.policy.expire_after_turns):
        sent.results.on_caller_turn(sent.now)
    assert sent.task().told is Told.GAVE_UP and not sent.works


async def test_older_id_outside_the_group_is_closed_with_the_answer() -> None:
    """Bidi: the first call's answer was held when the caller changed the request and the voice called twice more. The
    two new calls share one message; the first id is not one of them and is closed as well."""
    rig = Rig(BIDI)
    rig.say("Is Thursday free?")
    rig.call(tool="ask_agent")
    await rig.advance(0.3)
    rig.agent.runs[0].answer("Thursday is free.")
    await rig.turn()
    assert [line.directive.work_id for line in rig.answers] == ["w1"]
    rig.say("No wait, please check Friday instead.")
    rig.call(tool="ask_agent")
    rig.call(tool="ask_agent")
    await rig.advance(0.6)
    assert rig.task().revision == 2 and rig.ledger.unanswered() == ("w1", "w2", "w3")
    rig.agent.runs[-1].answer("Friday is free.")
    await rig.advance(0.2)
    assert rig.ledger.unanswered() == ()
    closed = {work.work_id: work for work in rig.works}
    assert [work.work_id for work in rig.works] == ["w1", "w2", "w3"]            # each id once, "revised" before the answer
    assert [(closed[id].form, closed[id].text) for id in ("w1", "w2")] == [("silent", wrap.REVISED)] * 2
    assert closed["w3"].form == "spoken" and "Friday is free." in closed["w3"].text
    assert len(rig.runtime.ops) == 1                                             # ... in one message


def test_a_revision_starts_with_no_offers() -> None:
    """Two offers per answer. The answer of a new revision is a new answer."""
    ledger = TaskLedger("c1")
    task = ledger.open("book Friday", origin="handoff", provider_id="w1", stage_rev=0)
    ledger.set_told(task.id, Told.SENT, offered=True)
    ledger.set_told(task.id, Told.CUT_OFF, offered=True)
    assert ledger.get(task.id).offers == 2
    assert ledger.revise(task.id, "book Monday").offers == 0


async def test_revised_answer_gets_its_own_two_offers() -> None:
    """The first answer was lost and is held for its second offer when the caller changes the request. The count that
    the link reads before it requeues an answer (offers < 2) starts again with the new answer."""
    rig = Rig(GPT)
    run = await rig.running("Is Thursday free?")
    run.answer("Thursday is free.")
    await rig.turn()
    rig.move(rig.answers[0], ReceiptState.SENT, ReceiptState.LOST)
    await rig.turn()
    assert (rig.task().offers, rig.task().told) == (1, Told.READY)
    rig.say("No wait, please check Friday instead.")
    rig.caller_settled()
    await rig.advance(1.0)
    assert (rig.task().revision, rig.task().offers) == (2, 0)
    rig.agent.runs[-1].answer("Friday is free.")
    await rig.turn()
    first = next(line for line in rig.answers if line.state is ReceiptState.HELD and line.directive.task_rev == 2)
    rig.move(first, ReceiptState.SENT, ReceiptState.CUT_OFF)
    await rig.turn()
    assert (rig.task().offers, rig.task().told) == (1, Told.CUT_OFF)             # one offer is left, and it is made
    again = [receipt for receipt in rig.runtime.issued if receipt.state is ReceiptState.HELD and
             receipt.directive.task_id == "t1" and receipt.directive.task_rev == 2]
    assert len(again) == 1
    rig.move(again[0], ReceiptState.SENT, ReceiptState.CUT_OFF)
    await rig.turn()
    assert (rig.task().offers, rig.task().told) == (2, Told.GAVE_UP)


# ---- stop and teardown ----
async def test_teardown_tells_the_truth_about_a_finished_write() -> None:
    """The id of an open task is closed at teardown with what the gateway recorded, never with "nothing was changed"
    after a write."""
    ran: list[str] = []

    async def book(day: str) -> str:
        ran.append(day)
        return "booked"

    rig = Rig(GPT, real_gateway=True, tools=[make_tool("book", book, properties={"day": TEXT}, status_label="booking")])
    run = await rig.running()
    doing = asyncio.ensure_future(run.ctx.tools.call("book", day="Friday"))
    await rig.silence(1.5)
    assert await doing == "booked" and ran == ["Friday"]
    rig.gateway.close("the call is ending")
    await rig.bridge.shutdown(budget_s=0.1)
    (closed,) = rig.works
    assert (closed.work_id, closed.form) == ("w1", "silent")
    assert closed.text == wrap.truth("t1", "stopped", "done", "booking")
    assert "Nothing was changed" not in closed.text

    idle = Rig(GPT, real_gateway=True)
    await idle.running()
    idle.gateway.close("the call is ending")
    await idle.bridge.shutdown(budget_s=0.1)
    assert [work.text for work in idle.works] == [wrap.truth("t1", "stopped", "none")]


async def test_stop_ends_a_tool_the_voice_called_beside_the_agent() -> None:
    began: list[str] = []
    cancelled: list[str] = []

    async def look_up(day: str) -> str:
        began.append(day)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(day)
            raise
        return "free"

    rig = Rig(BIDI, real_gateway=True, tools=[make_tool("look_up", look_up, properties={"day": TEXT}, effect="read")])
    rig.say("Is Thursday free?")
    rig.call(tool="ask_agent")
    await rig.advance(0.4)
    rig.call("w2", kind="tool", tool="look_up", arguments={"day": "Friday"})
    await rig.advance(0.1)
    assert began == ["Friday"] and [task.id for task in rig.ledger.queued] == ["t2"]
    rig.bridge.stop("the caller asked to stop", rig.now)
    await rig.advance(0.5)
    assert cancelled == ["Friday"] and "tool:w2" not in rig.runtime.tasks
    assert rig.task("t2").status is TaskStatus.STOPPED and rig.task("t1").status is TaskStatus.STOPPED
    assert [work.work_id for work in rig.works].count("w2") == 1
    assert [line.directive.task_id for line in rig.answers] == ["t1"]            # one "stopped" for the caller, not two


async def test_stop_tells_the_truth_about_a_write_of_a_voice_tool_beside_the_agent() -> None:
    release = asyncio.Event()

    async def book(day: str) -> str:
        await release.wait()
        return "booked"

    rig = Rig(BIDI, real_gateway=True, tools=[make_tool("book", book, properties={"day": TEXT}, status_label="booking")])
    rig.say("Is Thursday free?")
    rig.call(tool="ask_agent")
    await rig.advance(0.4)
    rig.call("w2", kind="tool", tool="book", arguments={"day": "Friday"})
    await rig.silence(1.0)
    assert rig.ledger.write_in_flight("t2")
    rig.bridge.stop("the caller asked to stop", rig.now)
    await rig.advance(0.2)
    assert rig.task("t2").status is TaskStatus.STOPPING                          # the write is shielded and goes on
    release.set()
    await rig.advance(0.2)
    assert rig.task("t2").status is TaskStatus.STOPPED
    assert [action.status for action in rig.task("t2").actions] == ["ok"]
    said = [line.directive.text for line in rig.answers if line.directive.task_id == "t2"]
    silent = [work.text for work in rig.works if work.work_id == "w2" and work.form != "receipt"]
    assert said + silent == [wrap.truth("t2", "stopped", "done", "booking")]


async def test_unknown_voice_tool_answer_has_no_developer_advice() -> None:
    async def look_up(day: str) -> str:
        return "free"

    rig = Rig(BIDI, real_gateway=True, tools=[make_tool("look_up", look_up, properties={"day": TEXT}, effect="read")])
    rig.say("Is Thursday free?")
    rig.call("w1", kind="tool", tool="lookup", arguments={"day": "Friday"})
    await rig.advance(0.5)
    (answer,) = rig.works
    assert answer.work_id == "w1" and answer.is_error
    assert answer.text == wrap.denied("there is no tool named lookup")
    assert "E107" not in answer.text and "explain" not in answer.text
    assert [problem.code for problem in rig.runtime.emitted(Problem)] == ["tool_failed"]     # the developer still sees it
    assert rig.task().status is TaskStatus.FAILED and rig.ledger.unanswered() == ()


# ---- ScriptedBrain through the real gateway ----
async def test_scripted_brain_calls_through_the_real_gateway() -> None:
    """Call() of a tool with a body runs it once through admission; a tool nobody gave a body is admitted as a write and
    recorded; a refusal ends the script with the reason."""
    ran: list[str] = []

    async def book(day: str) -> str:
        ran.append(day)
        return "booked"

    brain = ScriptedBrain(Call("book", day="Friday"), Call("book", day="Friday"), Call("notify_owner", who="Sam"),
                          "It is booked.")
    rig = Rig(GPT, agent=cast(Any, brain), real_gateway=True, tools=[make_tool("book", book, properties={"day": TEXT})])
    rig.say("Book me in on Friday.")
    rig.call()
    await rig.silence(3.0)
    assert ran == ["Friday"]                                                     # the second call was replayed
    actions = [(action.tool, action.effect, action.status) for action in rig.task().actions]
    assert actions == [("book", "write", "ok"), ("notify_owner", "write", "ok")]
    assert rig.task().status is TaskStatus.DONE and rig.task().answer == "It is booked."
    assert not rig.issued(QuestionLine)

    refused = ScriptedBrain(Call("book", day=5))                                 # the script ends on the refusal
    rig = Rig(GPT, agent=cast(Any, refused), real_gateway=True, tools=[make_tool("book", book, properties={"day": TEXT})])
    rig.say("Book me in on Friday.")
    rig.call()
    await rig.silence(2.0)
    assert ran == ["Friday"] and rig.task().status is TaskStatus.FAILED
    assert "day must be of type string" in (rig.task().answer or "")
