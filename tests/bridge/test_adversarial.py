"""Adversarial runs: random orders of everything the Core can call, with the invariants of 6.12 checked at the end."""

from __future__ import annotations

import asyncio
import random
from typing import Any

import pytest

from easyv2v.brains.protocol import Question
from easyv2v.steering.directives import AnswerLine, ProgressNote, QuestionLine, ReofferLine, Say
from easyv2v.steering.receipts import ReceiptState
from easyv2v.types import TaskStatus, Told
from easyv2v.view import current_call
from tests.bridge.rig import BIDI, DUPLEX, ManualAgent, Rig
from tests.support import make_tool

_ENDS = (ReceiptState.OBSERVED, ReceiptState.OBSERVED, ReceiptState.FAILED, ReceiptState.CUT_OFF, ReceiptState.LOST,
         ReceiptState.INCONCLUSIVE, ReceiptState.REFUSED)
_FINAL = {Told.HEARD, Told.GAVE_UP, Told.SILENT, Told.NOTHING}


class Wire:
    """Plays the delivery engine: moves held lines to the wire and ends them, and remembers which ids they closed."""
    def __init__(self, rig: Rig, chance: random.Random) -> None:
        self.rig = rig
        self.chance = chance
        self.bound: list[str] = []                         # provider ids that a spoken line left on
        self.dead: set[str] = set()                        # ids that were withdrawn or died with their link
        self.after_death: list[str] = []                   # ... and anything that left on one afterwards
        self.rejected: set[str] = set()                    # ids the provider refused a bound line for

    def send(self, *, end: ReceiptState | None = None) -> None:
        rig = self.rig
        for receipt in list(rig.runtime.issued):
            if receipt.state is not ReceiptState.HELD or isinstance(receipt.directive, ProgressNote | QuestionLine):
                continue
            how = end or self.chance.choice(_ENDS)
            id = receipt.directive.work_id
            owed = id in rig.ledger.unanswered()
            if how is ReceiptState.REFUSED:
                rig.move(receipt, ReceiptState.REFUSED)
                if id is not None and owed and id not in rig.ledger.unanswered():
                    self.rejected.add(id)                  # the provider no longer knows it: nothing more may go to it
                continue
            rig.move(receipt, ReceiptState.SENT)
            if id is not None and id in self.dead:
                self.after_death.append(id)
            elif id is not None and owed and id not in rig.ledger.unanswered():
                self.bound.append(id)                      # a bound update is commentary: it leaves its id open
            if not receipt.settled:
                rig.move(receipt, how, effect=rig.now)

    def kill(self, ids: tuple[str, ...]) -> None:
        self.dead.update(ids)


def _closed(rig: Rig, wire: Wire) -> list[str]:
    return [work.work_id for work in rig.works] + wire.bound


@pytest.mark.parametrize("seed", range(40))
async def test_random_calls_words_receipts_and_link_losses_hold_the_invariants(seed: int) -> None:
    """I7 (one run at a time), I8 (nothing leaves under an old revision), I9 (one close per id, nothing for a dead id,
    two offers at most), and every answer ends told, given up, silent or dropped."""
    chance = random.Random(7000 + seed)
    steer = chance.choice([None, None, True, False])
    rig = Rig(chance.choice([BIDI, "openai/gpt-live-1.2", "openai/gpt-live-1.2", DUPLEX]), agent=ManualAgent(steer=steer))
    wire = Wire(rig, chance)
    stale: list[tuple[str, int]] = []
    for step in range(70):
        what = chance.choice(["say", "say", "call", "call", "answer", "answer", "wait", "withdraw", "send", "send", "write",
                              "status", "stop", "link", "settled", "exchange", "correct", "turns", "app"])
        if what == "say":
            rig.say(f"Please book number {step}.", voiced=chance.random() < 0.8)
        elif what == "correct":
            rig.say(f"No wait, actually number {step}.")
            rig.caller_settled()
        elif what == "status":
            rig.say("How is it going?")
        elif what == "call":
            rig.call(request=chance.choice(["", f"r{step}", "the same"]))
        elif what == "answer" and rig.agent.runs and not rig.agent.runs[-1].closed:
            rig.agent.runs[-1].answer(f"Result {step} is ready.")
        elif what == "write" and rig.ledger.active is not None:
            rig.write(rig.ledger.active.id, key=f"k{step}")
        elif what == "withdraw" and rig.ledger.unanswered() and chance.random() < 0.4:
            gone = rig.ledger.unanswered()[:1]
            wire.kill(gone)
            rig.withdraw(*gone)
        elif what == "link" and chance.random() < 0.3:
            wire.kill(rig.ledger.unanswered())
            rig.runtime.conn += 1
            rig.bridge.on_link_replaced(rig.now)
        elif what == "stop" and chance.random() < 0.2:
            rig.bridge.stop("test", rig.now)
        elif what == "send":
            wire.send()
        elif what == "settled":
            rig.caller_settled()
        elif what == "exchange":
            rig.exchange_settled()
        elif what == "turns":
            rig.results.on_caller_turn(rig.now)
        elif what == "app" and chance.random() < 0.2:
            rig.bridge.start(f"app request {step}", origin="app", optional=False, now=rig.now)
        if chance.random() < 0.5:
            rig.floor()
        await rig.advance(chance.choice([0.0, 0.05, 0.3, 1.2]))
        for receipt in rig.runtime.issued:                 # I8: what is on the wire now belongs to the newest revision
            line = receipt.directive
            if receipt.state is ReceiptState.SENT and isinstance(line, AnswerLine | ReofferLine) and line.task_id:
                if not rig.ledger.is_current(line.task_id, line.task_rev or 0):
                    stale.append((line.task_id, line.task_rev or 0))
    for _ in range(14):
        wire.send(end=ReceiptState.OBSERVED)
        if rig.agent.runs and not rig.agent.runs[-1].closed:
            rig.agent.runs[-1].answer("The last one.")
        await rig.advance(2.0)
    wire.send(end=ReceiptState.OBSERVED)
    await rig.turn()

    closed = _closed(rig, wire)
    assert len(closed) == len(set(closed)), closed
    assert not wire.after_death and not set(closed) & (wire.dead | wire.rejected)
    assert not rig.ledger.unanswered()
    assert set(closed) | wire.dead | wire.rejected == {f"w{index + 1}" for index in range(rig._calls)}
    assert not rig.agent.overlapped
    assert not stale
    assert rig.ledger.active is None, rig.ledger.active
    for task in rig.ledger.all:
        assert task.offers <= 2, task
        assert task.told in _FINAL or (task.told is Told.SENT and task.status in (TaskStatus.DONE, TaskStatus.FAILED,
                                                                                TaskStatus.STOPPED)), task
    spoken = [receipt for receipt in rig.runtime.issued if isinstance(receipt.directive, AnswerLine | ReofferLine | Say)]
    for task in rig.ledger.all:                            # never three offers of one revision's outcome
        lines = [receipt for receipt in spoken if receipt.directive.task_id == task.id
                 and receipt.directive.task_rev == task.revision and receipt.state not in (
                     ReceiptState.CANCELLED, ReceiptState.REFUSED, ReceiptState.HELD)]
        assert len(lines) <= 2, (task, [receipt.directive for receipt in lines])


class Desk:
    """Tools whose every execution is counted. Writes take as long as the test lets them."""
    def __init__(self) -> None:
        self.began: list[tuple[str, str, str]] = []        # key namespace, tool, arguments
        self.ended = 0
        self.gate = asyncio.Event()
        self.rig: Rig | None = None

    def tool(self, name: str, **rule: Any) -> Any:
        async def body(**arguments: Any) -> str:
            call = current_call().tool_call
            assert call is not None and self.rig is not None
            self.began.append((self.rig.ledger.key_namespace(call.task_id), name, repr(sorted(arguments.items()))))
            if call.effect != "read":
                await self.gate.wait()
            self.ended += 1
            return f"{name} done"
        return make_tool(name, body, properties={"day": {"type": "string"}}, **rule)


@pytest.mark.parametrize("seed", range(40))
async def test_random_tool_calls_questions_stops_and_teardown(seed: int) -> None:
    """The real gateway and approvals under the bridge. I7: no write runs twice for one key, and a write that began ends
    or is recorded unknown. I9 and teardown: every id is closed and nothing stays open."""
    chance = random.Random(9000 + seed)
    desk = Desk()
    row = chance.choice([BIDI, "openai/gpt-live-1.2"])
    rig = desk.rig = Rig(row, real_gateway=True, tools=[
        desk.tool("book"), desk.tool("look_up", effect="read"), desk.tool("refund", effect="irreversible"),
        desk.tool("pay", confirm="Shall I pay for {day}?")])
    wire = Wire(rig, chance)
    asking: list[tuple[Any, asyncio.Task[Any]]] = []       # what the agent of a run is waiting for

    def agent_does(run: Any, coro: Any) -> None:
        asking.append((run, asyncio.ensure_future(coro)))

    for step in range(60):
        for run, waiting in asking:                        # a cancelled run takes its calls along
            if run.cancelled and not waiting.done():
                waiting.cancel()
        runs = [run for run in rig.agent.runs if not run.closed]
        what = chance.choice(["say", "call", "tool", "tool", "tool", "ask", "answer", "hear", "yes", "no", "quiet", "quiet",
                              "release", "stop", "stop_phrase", "withdraw", "send", "correct", "link", "voice_tool"])
        if what == "say":
            rig.say(f"Please book number {step}.")
        elif what == "correct":
            rig.say(f"No wait, actually number {step}.")
            rig.caller_settled()
        elif what == "call":
            rig.call(request=f"r{step}")
        elif what == "voice_tool" and row == BIDI:                   # the voice calls a tool itself, beside the agent
            name = chance.choice(["book", "look_up", "look_up", "pay", "no_such_tool"])
            rig.call(kind="tool", tool=name, arguments={"day": chance.choice(["Monday", "Friday"])})
        elif what == "tool" and runs:
            name = chance.choice(["book", "book", "look_up", "refund", "pay"])
            agent_does(runs[-1], runs[-1].ctx.tools.call(name, day=chance.choice(["Monday", "Friday"])))
        elif what == "ask" and runs and chance.random() < 0.5:
            agent_does(runs[-1], runs[-1].ctx.ask(Question("Which office?", kind="open")))
        elif what == "answer" and runs and chance.random() < 0.5:
            runs[-1].answer(f"Result {step} is ready.")
        elif what == "hear":
            for receipt in rig.issued(QuestionLine):
                if not receipt.settled:
                    receipt.move(chance.choice([ReceiptState.OBSERVED, ReceiptState.OBSERVED, ReceiptState.FAILED]))
                    rig.approvals.on_receipt(receipt, rig.now, rig.now)
        elif what in ("yes", "no"):
            await rig.advance(0.2)
            rig.say("Yes please." if what == "yes" else "No, the other one.")
        elif what == "quiet":
            await rig.silence(1.0)
        elif what == "release":
            desk.gate.set()
            await rig.turn()
            desk.gate.clear()
        elif what == "stop" and chance.random() < 0.3:
            rig.bridge.stop("test", rig.now)
        elif what == "stop_phrase" and chance.random() < 0.3:
            rig.bridge.on_stop_phrase("stop", rig.now)
            rig.say("stop")
        elif what == "withdraw" and rig.ledger.unanswered() and chance.random() < 0.3:
            gone = rig.ledger.unanswered()[:1]
            wire.kill(gone)
            rig.withdraw(*gone)
        elif what == "link" and chance.random() < 0.2:
            wire.kill(rig.ledger.unanswered())
            rig.runtime.conn += 1
            rig.bridge.on_link_replaced(rig.now)
        elif what == "send":
            wire.send()
        await rig.advance(chance.choice([0.0, 0.05, 0.3, 1.2]))
        assert not rig.agent.overlapped

    # teardown, as the session does it: no admission, the runs end, the writes get their budget
    rig.gateway.close("the call is ending")
    rig.approvals.close_all("closed", rig.now)
    if chance.random() < 0.5:
        desk.gate.set()
    await rig.bridge.shutdown(budget_s=0.05)
    for _, waiting in asking:
        if not waiting.done():
            waiting.cancel()
    await rig.gateway.drain(budget_s=0.05)
    await rig.turn()
    late = len(desk.began)
    desk.gate.set()
    await asyncio.gather(*(waiting for _, waiting in asking), return_exceptions=True)
    await rig.turn()

    writes = [key for key in desk.began if key[1] != "look_up"]
    assert len(writes) == len(set(writes)), writes         # I7: one execution per key and namespace
    assert len(desk.began) == late                         # nothing was admitted after the close
    assert not rig.ledger.unanswered()
    closed = _closed(rig, wire)
    assert len(closed) == len(set(closed)) and not set(closed) & (wire.dead | wire.rejected) and not wire.after_death
    assert rig.gateway.writes_in_flight() == 0
    assert rig.approvals.open_question is None
    for task in rig.ledger.all:
        assert task.status in (TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.STOPPED, TaskStatus.NOISE), task
        assert all(action.status in ("denied", "ok", "failed", "unknown") for action in task.actions), task
