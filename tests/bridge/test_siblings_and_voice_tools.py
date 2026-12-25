"""Function calls: answered inline or with a receipt, siblings in one message, withdrawn ids, tools the voice calls."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from easyv2v.models.protocol import AnswerWork, AnswerWorkBatch
from easyv2v.prompts import text as wrap
from easyv2v.steering.receipts import ReceiptState
from easyv2v.types import TaskStatus, Told
from tests.bridge.rig import BIDI, DUPLEX, Rig
from tests.support import make_tool


def _receipt(status: Any, question: str = "") -> dict[str, str]:
    return dict(wrap.receipt_object(status, question))


def _tool(rig: Rig, id: str, name: str, *siblings: str, **arguments: Any) -> None:
    rig.call(id, kind="tool", tool=name, arguments=arguments, siblings=siblings)


async def _quick(day: str = "Thursday") -> dict[str, str]:
    return {"free": day}


async def test_bidi_inline_answer_or_receipt() -> None:
    fast = Rig(BIDI)
    fast.say("Is Thursday free?")
    fast.call(tool="ask_agent")
    await fast.advance(0.3)
    fast.agent.runs[0].answer("It is free.")
    await fast.turn()
    assert not fast.works and [line.directive.work_id for line in fast.answers] == ["w1"]
    fast.move(fast.answers[0], ReceiptState.SENT)
    await fast.advance(5.0)
    assert not fast.works                                  # no receipt after the real answer

    slow = Rig(BIDI)
    slow.say("Is Thursday free?")
    slow.call(tool="ask_agent")
    await slow.advance(1.45)
    assert not slow.works
    await slow.advance(0.1)
    (sent,) = slow.works
    assert (sent.work_id, sent.form, sent.name) == ("w1", "receipt", "ask_agent")
    assert json.loads(sent.text) == _receipt("working")
    slow.agent.runs[0].answer("It is free.")
    await slow.turn()
    assert [line.directive.work_id for line in slow.answers] == [None] and len(slow.works) == 1


async def test_no_receipt_where_an_answer_could_not_follow() -> None:
    for name in ("openai/gpt-live-1.2", DUPLEX):
        rig = Rig(name)
        rig.say("Is Thursday free?")
        rig.call()
        await rig.advance(5.0)
        assert not rig.works, name
        rig.agent.runs[0].answer("It is free.")
        await rig.turn()
        assert [line.directive.work_id for line in rig.answers] == ["w1"], name


async def test_bidi_withdrawn_call_task_still_told() -> None:
    rig = Rig(BIDI)
    run = await rig.running()
    rig.withdraw("w1")
    await rig.advance(3.0)
    assert not run.cancelled and not rig.works
    run.answer("Thursday is free.")
    await rig.turn()
    (line,) = rig.answers
    assert line.directive.work_id is None
    rig.move(line, ReceiptState.SENT, ReceiptState.OBSERVED, effect=rig.now)
    assert rig.task().told is Told.HEARD and not rig.works


async def test_withdrawn_id_closed_locally_nothing_sent() -> None:
    rig = Rig(BIDI)
    run = await rig.running()
    run.answer("Thursday is free.")
    await rig.turn()
    held = rig.answers[0]
    assert held.directive.work_id == "w1"
    rig.withdraw("w1", "never-seen")
    assert held.settled and rig.answers[1].directive.work_id is None
    assert not rig.ledger.unanswered() and not rig.runtime.ops
    rig.call("never-seen")                                 # the call arrives after its cancellation
    assert not rig.runtime.ops and len(rig.ledger.all) == 1


async def test_sibling_group_one_batch_or_receipts() -> None:
    gate = asyncio.Event()

    async def waits(day: str = "") -> str:
        await gate.wait()
        return "found"
    tools = [make_tool("look_up", _quick, effect="read"), make_tool("search", waits, effect="read")]

    both = Rig(BIDI, real_gateway=True, tools=[tools[0], make_tool("other", _quick, effect="read")])
    _tool(both, "a", "look_up", "b", day="Monday")
    await both.turn()
    assert not both.runtime.ops                            # one frame, one message
    _tool(both, "b", "other", "a")
    await both.advance(0.2)
    (batch,) = both.runtime.ops
    assert isinstance(batch, AnswerWorkBatch)
    assert [(item.work_id, item.form, json.loads(item.text)) for item in batch.answers] == [
        ("a", "spoken", {"free": "Monday"}), ("b", "spoken", {"free": "Thursday"})]
    assert not both.ledger.unanswered()

    late = Rig(BIDI, real_gateway=True, tools=tools)
    _tool(late, "a", "look_up", "b")
    _tool(late, "b", "search", "a")
    await late.advance(1.4)
    assert not late.runtime.ops
    await late.advance(0.2)
    (batch,) = late.runtime.ops
    assert isinstance(batch, AnswerWorkBatch)
    assert [(item.work_id, item.form) for item in batch.answers] == [("a", "spoken"), ("b", "receipt")]
    assert json.loads(batch.answers[1].text) == _receipt("working")
    gate.set()
    await late.turn()
    assert len(late.runtime.ops) == 1 and [line.directive.work_id for line in late.answers] == [None]


async def test_join_window_measured_from_arrival() -> None:
    tools = [make_tool("look_up", _quick, effect="read")]
    joined = Rig(BIDI, real_gateway=True, tools=tools)
    _tool(joined, "a", "look_up")
    await joined.advance(0.1)
    assert not joined.runtime.ops                          # ready, and 150 ms have not passed since it arrived
    _tool(joined, "b", "look_up", day="Friday")
    await joined.advance(0.2)
    assert [type(op) for op in joined.runtime.ops] == [AnswerWorkBatch]

    apart = Rig(BIDI, real_gateway=True, tools=tools)
    _tool(apart, "a", "look_up")
    await apart.advance(0.16)
    assert [type(op) for op in apart.runtime.ops] == [AnswerWork]
    _tool(apart, "b", "look_up", day="Friday")
    await apart.advance(0.2)
    assert [type(op) for op in apart.runtime.ops] == [AnswerWork, AnswerWork]

    hold = asyncio.Event()

    async def slow() -> str:
        await hold.wait()
        return "x"
    waited = Rig(BIDI, real_gateway=True, tools=[make_tool("slow", slow, effect="read")])
    _tool(waited, "a", "slow")
    await waited.advance(0.5)
    hold.set()
    await waited.turn()
    assert len(waited.runtime.ops) == 1                    # it waited long enough while it ran


async def test_voice_tool_inline_or_receipt_and_needs_confirmation() -> None:
    fast = Rig(BIDI, real_gateway=True, tools=[make_tool("look_up", _quick, effect="read")])
    _tool(fast, "a", "look_up")
    await fast.advance(0.2)
    (work,) = fast.works
    assert (work.work_id, work.form, work.is_error, json.loads(work.text)) == ("a", "spoken", False, {"free": "Thursday"})
    assert fast.task().status is TaskStatus.DONE and fast.task().origin == "tool_call"

    broken = Rig(BIDI, real_gateway=True, tools=[])
    _tool(broken, "a", "no_such_tool")
    await broken.advance(0.2)
    assert broken.works[0].is_error and broken.task().status is TaskStatus.FAILED

    async def book() -> str:
        return "booked"
    asks = Rig(BIDI, real_gateway=True, tools=[make_tool("book_slot", book, confirm="Shall I book it?")])
    await asks.silence(3.0)
    _tool(asks, "a", "book_slot")
    await asks.silence(1.0, step=0.1)
    assert asks.task().status is TaskStatus.ASKING
    (work,) = asks.works
    assert (work.work_id, work.form) == ("a", "receipt")
    assert json.loads(work.text) == _receipt("needs_confirmation", asks.task().asking or "")


async def test_a_handoff_whose_agent_asks_gets_a_receipt_at_once() -> None:
    from easyv2v.brains.protocol import Question
    rig = Rig(BIDI, real_gateway=True)
    run = await rig.running()
    asking = asyncio.ensure_future(run.ctx.ask(Question("Which office?")))
    await rig.turn()
    assert [json.loads(work.text) for work in rig.works] == [_receipt("working")]
    asking.cancel()


async def test_batch_answers_are_judged_by_ear() -> None:
    rig = Rig(BIDI, real_gateway=True, tools=[make_tool("look_up", _quick, effect="read")])
    _tool(rig, "a", "look_up", "b")
    _tool(rig, "b", "look_up", "a", day="Friday")
    await rig.advance(0.2)
    assert rig.task().told is Told.SENT
    await rig.silence(4.5)                                 # nobody spoke
    assert rig.answers and rig.answers[0].directive.work_id is None


async def test_link_replaced_sends_answers_unbound() -> None:
    rig = Rig(BIDI)
    run = await rig.running()
    rig.bridge.on_link_replaced(rig.now)
    assert not rig.ledger.unanswered() and not run.cancelled
    run.answer("Thursday is free.")
    await rig.turn()
    assert [line.directive.work_id for line in rig.answers] == [None] and not rig.works


async def test_an_id_that_moves_to_the_follow_up_takes_no_answer_with_it() -> None:
    rig = Rig()
    run = await rig.running("Book me in on Thursday.")
    rig.write()
    rig.call()                                             # nothing new yet, so it may be the same request again
    run.answer("Thursday is booked.")
    await rig.turn()
    assert rig.answers[0].directive.work_id == "w2"
    rig.say("And a taxi.")
    await rig.advance(0.4)
    assert rig.task("t2").provider_ids == ("w2",) and rig.answers[0].settled
    assert rig.answers[1].directive.work_id is None and "Thursday" in rig.answers[1].directive.text


@pytest.mark.parametrize("seed", [*range(12), 186, 603, 775, 928, 1489, 2035])
async def test_every_provider_id_is_closed_exactly_once(seed: int) -> None:
    """Whatever the order of calls, words, answers and withdrawals: one close per id, and none for a withdrawn one."""
    import random
    chance = random.Random(seed)
    rig = Rig(chance.choice([BIDI, "openai/gpt-live-1.2", DUPLEX]))
    withdrawn: set[str] = set()
    sent: list[str] = []
    for step in range(60):
        what = chance.choice(["say", "call", "answer", "wait", "wait", "withdraw", "send", "write", "status", "stop"])
        if what == "say":
            rig.say(f"Please book number {step}.")
        elif what == "status":
            rig.say("How is it going?")
        elif what == "call":
            rig.call(request=f"r{step}")
        elif what == "answer" and rig.agent.runs and not rig.agent.runs[-1].closed:
            rig.agent.runs[-1].answer(f"Result {step} is ready.")
        elif what == "write" and rig.ledger.active is not None:
            rig.write(rig.ledger.active.id, key=f"k{step}")
        elif what == "withdraw" and rig.ledger.unanswered() and chance.random() < 0.4:
            withdrawn.add(rig.ledger.unanswered()[0])
            rig.withdraw(rig.ledger.unanswered()[0])
        elif what == "stop" and chance.random() < 0.2:
            rig.bridge.stop("test", rig.now)
        elif what == "send":
            _send_all(rig, sent)
        await rig.advance(chance.choice([0.0, 0.05, 0.3, 1.2]))
    await rig.advance(2.0)
    for _ in range(12):
        _send_all(rig, sent)
        if rig.agent.runs and not rig.agent.runs[-1].closed:
            rig.agent.runs[-1].answer("The last one.")
        await rig.advance(2.0)
    _send_all(rig, sent)
    closed = [work.work_id for work in rig.works] + sent
    assert len(closed) == len(set(closed)), closed
    assert not rig.ledger.unanswered()
    assert set(closed) | withdrawn == {f"w{index + 1}" for index in range(rig._calls)}
    assert not set(closed) & withdrawn and not rig.agent.overlapped


@pytest.mark.parametrize("seed", range(12))
async def test_every_voice_call_is_closed_exactly_once(seed: int) -> None:
    import random
    chance = random.Random(100 + seed)
    gates: list[asyncio.Event] = []
    rig = Rig(BIDI, real_gateway=True, tools=[make_tool("look_up", _quick, effect="read"),
                                              make_tool("search", _pause(gates), effect="read")])
    withdrawn: set[str] = set()
    sent: list[str] = []
    ids: list[str] = []
    for step in range(30):
        frame = [f"c{step}-{index}" for index in range(chance.choice([0, 1, 1, 2, 3]))]
        for id in frame:
            _tool(rig, id, chance.choice(["look_up", "search"]), *[other for other in frame if other != id], day=id)
        ids += frame
        if rig.ledger.unanswered() and chance.random() < 0.2:
            withdrawn.add(rig.ledger.unanswered()[-1])
            rig.withdraw(rig.ledger.unanswered()[-1])
        if chance.random() < 0.4:
            while gates:
                gates.pop().set()
        if chance.random() < 0.1:
            rig.bridge.stop("test", rig.now)
        if chance.random() < 0.5:
            _send_all(rig, sent)
        await rig.advance(chance.choice([0.0, 0.1, 0.2, 1.6]))
    for _ in range(6):
        while gates:
            gates.pop().set()
        await rig.advance(2.0)
        _send_all(rig, sent)
    closed = [work.work_id for work in rig.works] + sent
    assert len(closed) == len(set(closed)), closed
    assert set(closed) | withdrawn == set(ids) and not set(closed) & withdrawn
    assert rig.ledger.active is None


def _pause(gates: list[asyncio.Event]) -> Any:
    async def search(day: str = "") -> str:
        gates.append(asyncio.Event())
        await gates[-1].wait()
        return f"found {day}"
    return search


def _send_all(rig: Rig, sent: list[str]) -> None:
    from easyv2v.steering.directives import ProgressNote
    for receipt in list(rig.runtime.issued):
        if receipt.state is ReceiptState.HELD and not isinstance(receipt.directive, ProgressNote):
            if receipt.directive.work_id is not None:
                sent.append(receipt.directive.work_id)
            rig.move(receipt, ReceiptState.SENT)
            if not receipt.settled:
                rig.move(receipt, ReceiptState.OBSERVED, effect=rig.now)
