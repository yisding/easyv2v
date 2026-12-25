"""Stop, deadline, shielded writes, teardown."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from easyv2v.brains.protocol import Answer, Question, Reply
from easyv2v.events import Problem, StaleResultDropped
from easyv2v.profiles import BridgePolicy
from easyv2v.prompts import text as wrap
from easyv2v.steering.receipts import ReceiptState
from easyv2v.tools import ToolRefused
from easyv2v.types import Floor, TaskStatus
from tests.bridge.rig import Rig
from tests.support import calls_to, make_tool


class SlowWrite:
    """A write that ends when the test says so."""
    def __init__(self) -> None:
        self.log: list[str] = []
        self.release = asyncio.Event()

    async def __call__(self, **arguments: Any) -> str:
        self.log.append("start")
        await self.release.wait()
        self.log.append("end")
        return "booked"


def _writing() -> tuple[Rig, SlowWrite]:
    slow = SlowWrite()
    return Rig(real_gateway=True, tools=[make_tool("book_slot", slow, status_label="booking the slot")]), slow


async def _start_write(rig: Rig, slow: SlowWrite) -> tuple[Any, asyncio.Task[Any]]:
    run = await rig.running()
    calling = asyncio.ensure_future(run.ctx.tools.call("book_slot"))
    for _ in range(40):                                    # a write may first wait for the caller to be quiet
        if slow.log:
            break
        await rig.silence(0.2, step=0.2)
    assert slow.log == ["start"]
    return run, calling


async def test_write_survives_cancel_of_its_run() -> None:
    rig, slow = _writing()
    run, calling = await _start_write(rig, slow)
    rig.bridge.stop("test", rig.now)
    calling.cancel()
    await rig.turn()
    assert run.cancelled and "end" not in slow.log
    assert rig.task().status is TaskStatus.STOPPING
    slow.release.set()
    await rig.turn()
    assert slow.log == ["start", "end"]
    assert [action.status for action in rig.task().actions] == ["ok"]


async def test_stopped_only_after_shielded_write_ends() -> None:
    rig, slow = _writing()
    run, calling = await _start_write(rig, slow)
    rig.bridge.stop("test", rig.now)
    calling.cancel()
    await rig.advance(5.0)
    assert run.closed and rig.task().status is TaskStatus.STOPPING
    assert [line.directive.text for line in rig.updates] == [wrap.stopping("t1")]
    assert not rig.answers
    slow.release.set()
    await rig.turn()
    assert rig.task().status is TaskStatus.STOPPED
    assert [line.directive.text for line in rig.answers] == [wrap.truth("t1", "stopped", "done", "booking the slot")]


async def test_stop_phrase_blocks_writes_on_partial_and_stops_after_stop_settle() -> None:
    rig, slow = _writing()
    run = await rig.running()
    await rig.silence(2.0)
    at = rig.now
    rig.bridge.on_stop_phrase("stop", rig.now)             # on the partial, as the Core calls it
    rig.say("stop", end=False)
    calling = asyncio.ensure_future(run.ctx.tools.call("book_slot"))
    await rig.turn()
    assert not slow.log and rig.task().status is TaskStatus.RUNNING
    rig.end_utterance("stop", at)
    await rig.advance(0.35)
    assert rig.task().status is TaskStatus.RUNNING
    await rig.advance(0.1)
    assert run.cancelled and rig.task().status is TaskStatus.STOPPED
    await rig.silence(5.0)
    assert not slow.log                                # nor after the block has ended
    with pytest.raises((ToolRefused, asyncio.CancelledError)):
        await calling
    assert [line.directive.text for line in rig.answers] == [wrap.truth("t1", "stopped", "none", "")]


@pytest.mark.parametrize("text", ["stop", "No, stop please.", "please stop"])
async def test_only_a_stop_phrase_stops(text: str) -> None:
    rig = Rig()
    run = await rig.running()
    rig.bridge.on_stop_phrase(text, rig.now)
    rig.say(text)
    await rig.advance(0.5)
    assert run.cancelled and rig.task().status is TaskStatus.STOPPED


async def test_more_words_after_the_stop_phrase_are_no_stop() -> None:
    rig = Rig()
    run = await rig.running()
    rig.bridge.on_stop_phrase("stop", rig.now)
    blocked = calls_to(rig.gateway, "block_writes")
    rig.say("stop by the shop on Friday as well")
    await rig.advance(1.0)
    assert len(blocked) == 1 and calls_to(rig.gateway, "unblock_writes")
    assert not run.cancelled and rig.task().status is TaskStatus.RUNNING


async def test_stop_with_nothing_running() -> None:
    assert Rig().bridge.stop("test", 0.0) is False


async def test_stop_drops_the_follow_up_too() -> None:
    rig = Rig()
    run = await rig.running()
    rig.write()
    rig.say("And order a taxi.")
    rig.call()
    await rig.advance(0.4)
    assert rig.bridge.stop("test", rig.now)
    await rig.advance(1.0)
    assert run.cancelled and len(rig.agent.runs) == 1
    assert [task.status for task in rig.ledger.all] == [TaskStatus.STOPPED, TaskStatus.STOPPED]
    rig.say("Book me in on Monday.")                       # and the stopped words are in no later request
    rig.call()
    await rig.advance(0.4)
    assert rig.agent.runs[1].task.request == "Book me in on Monday."


async def test_a_run_cancelled_before_its_first_step_still_ends() -> None:
    rig = Rig()
    rig.say("Book Thursday.")
    rig.call()
    rig.runtime.advance(0.4)                               # spawned, and the loop has not run since
    assert rig.runtime.tasks
    rig.bridge.stop("test", rig.now)
    await rig.turn()
    assert rig.task().status is TaskStatus.STOPPED and not rig.agent.runs


@pytest.mark.parametrize(("write", "record", "label"), [
    (None, "none", ""), ("denied", "none", ""), ("failed", "none", ""),
    ("ok", "done", "booking the slot"), ("running", "unknown", "booking the slot"), ("unknown", "unknown", "booking the slot")])
async def test_deadline_truth_table_unknown_write(write: str | None, record: Any, label: str) -> None:
    rig = Rig()
    run = await rig.running()
    if write is not None:
        rig.write(status=write)
    await rig.advance(59.0)
    assert rig.task().status is TaskStatus.RUNNING
    await rig.advance(1.0)
    assert run.cancelled and rig.task().status is TaskStatus.FAILED
    line = rig.answers[0].directive
    assert line.text == wrap.truth("t1", "deadline", record, label)
    assert not line.trusted and line.work_id == "w1"
    rig.bridge.on_brain_update("t1", 1, Answer("Booked!"), rig.now)
    assert len(rig.answers) == 1 and rig.runtime.emitted(StaleResultDropped)


async def test_an_unknown_write_is_the_first_thing_told() -> None:
    rig = Rig()
    await rig.running()
    rig.write(status="ok", tool="send_mail", label="sending a mail")
    rig.write(status="unknown")
    await rig.advance(60.0)
    assert rig.answers[0].directive.text == wrap.truth("t1", "deadline", "unknown", "booking the slot")


async def test_deadline_paused_while_asking() -> None:
    rig = Rig(real_gateway=True, policy=BridgePolicy(deadline_s=10, question_timeout_s=100))
    run = await rig.running()
    await rig.advance(6.0)
    asking = asyncio.ensure_future(run.ctx.ask(Question("Which of the two offices?")))
    await rig.turn()
    assert rig.task().status is TaskStatus.ASKING
    await rig.advance(60.0)
    assert not run.cancelled and rig.task().status is TaskStatus.ASKING
    rig.approvals.close_all("superseded", rig.now)
    await rig.turn()
    assert isinstance(await asking, Reply)
    assert rig.task().status is TaskStatus.RUNNING
    await rig.advance(3.0)
    assert rig.task().status is TaskStatus.RUNNING         # 9 to 10 seconds of running so far
    await rig.advance(1.5)
    assert rig.task().status is TaskStatus.FAILED


async def test_failures_of_the_agent_are_told_and_reported() -> None:
    rig = Rig()
    run = await rig.running()
    run.fail(ConnectionError("no backend"))
    await rig.turn()
    assert rig.task().status is TaskStatus.FAILED
    assert [line.directive.text for line in rig.answers] == [wrap.truth("t1", "failed", "none", "")]
    assert [event.code for event in rig.runtime.emitted(Problem)] == ["agent_failed"]
    rig.move(rig.answers[0], ReceiptState.SENT)
    assert not rig.ledger.unanswered()


async def test_shutdown_closes_every_id_and_the_thread() -> None:
    rig = Rig()
    await rig.bridge.warm("c1")
    run = await rig.running()
    rig.floor(Floor.WORKING)
    await rig.bridge.shutdown(budget_s=1.0)
    assert run.closed and rig.agent.closed and not rig.ledger.unanswered()
    assert [(work.work_id, work.form) for work in rig.works] == [("w1", "silent")]
    assert rig.task().status is TaskStatus.STOPPED and not rig.answers
    rig.call("late")
    assert rig.works[-1].work_id == "late" and rig.works[-1].form == "silent"
    assert len(rig.ledger.all) == 1


@pytest.mark.virtual_time
async def test_shutdown_does_not_wait_longer_than_its_budget() -> None:
    rig = Rig()
    run = await rig.running()
    stuck = asyncio.Event()

    async def hang() -> None:
        await stuck.wait()
    rig.agent.aclose = hang                                # type: ignore[method-assign]
    started = asyncio.get_running_loop().time()
    await rig.bridge.shutdown(budget_s=1.0)
    assert asyncio.get_running_loop().time() - started <= 1.01
    assert run.closed and [event.code for event in rig.runtime.emitted(Problem)] == ["agent_slow_to_stop"]


@pytest.mark.parametrize(("said", "stops"), [("no no no stop it please", True), ("stop stop stop stop stop", True),
                                             ("stop by the shop on Friday", False)])
async def test_fillers_and_repeats_do_not_hide_a_stop(said: str, stops: bool) -> None:
    rig = Rig()
    await rig.running()
    await rig.advance(1.0)
    rig.bridge.on_stop_phrase(said, rig.now)
    rig.say(said)
    await rig.advance(0.5)
    assert (rig.task().status is TaskStatus.STOPPED) is stops


async def test_the_wait_after_a_stop_counts_from_the_end_of_the_sound() -> None:
    """The transcript of "stop" comes 300 ms after the caller fell silent; the turn settles later still."""
    for ended in (True, False):
        rig = Rig()
        await rig.running()
        await rig.advance(1.0)
        rig.say("stop", end=False)
        rig.floor(Floor.UNDECIDED, caller_quiet_s=0.3)
        rig.bridge.on_stop_phrase("stop", rig.now)
        if ended:
            rig.end_utterance("stop", rig.now)
        await rig.advance(0.08)
        assert rig.task().status is TaskStatus.RUNNING
        await rig.advance(0.04)
        assert rig.task().status is TaskStatus.STOPPED


async def test_a_late_piece_belongs_to_the_utterance_that_began_with_stop() -> None:
    for tail, stops in ((" please", True), (" by the shop", False)):
        rig = Rig()
        await rig.running()
        at = rig.now
        rig.bridge.on_stop_phrase("stop", at)
        rig.say("stop", started_at=at)
        await rig.advance(0.2)
        rig.say(tail, started_at=at, grow=True, end=False)
        rig.end_utterance("stop" + tail, at)
        await rig.advance(0.5)
        assert (rig.task().status is TaskStatus.STOPPED) is stops
