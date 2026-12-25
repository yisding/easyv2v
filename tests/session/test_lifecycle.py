"""Start order and the eight-step stop (6.11)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from easyv2v.audio.formats import AudioFormat
from easyv2v.errors import EasyV2VError, error
from easyv2v.events import CallerSaid, SessionEnded
from easyv2v.models import protocol as p
from easyv2v.session import lifecycle
from easyv2v.session.lifecycle import Budget, Host
from easyv2v.session.ports import Input, TimerFired
from easyv2v.session.session import Session
from easyv2v.steering.directives import AnswerLine, Tell
from easyv2v.steering.receipts import ReceiptState
from easyv2v.steering.stages import Stage
from easyv2v.tools import Allow
from easyv2v.transports.memory import MemoryTransport
from easyv2v.transports.twilio import TwilioTransport
from easyv2v.types import TaskStatus
from tests.session.kit import EPOCH_S, Call, calling, codes, make_call
from tests.session.test_session import Agent
from tests.support import StubModel, make_clip
from tests.transports.rig import FakePhone

pytestmark = pytest.mark.virtual_time


def traced(call: Call) -> list[str]:
    """The order in which the session opens and closes what is outside of it."""
    order: list[str] = []

    def note(owner: Any, name: str, label: str) -> None:
        real = getattr(owner, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            order.append(label)
            return real(*args, **kwargs)
        setattr(owner, name, wrapped)
    parts = call.core.parts
    for owner, name, label in (
            (call.model, "connect", "connect"), (parts.bridge, "warm", "warm"), (call.transport, "open", "open"),
            (call.transport, "events", "microphone"), (call.core, "begin_call", "greeting"),
            (call.session._uplink, "run", "uplink"),
            (call.core, "close_admission", "1 admission"), (parts.bridge, "shutdown", "3 signal"),
            (parts.gateway, "drain", "4 writes"), (call.transport, "close", "5 transport"),
            (call.session._link, "close", "6 link"), (call.core, "settle", "7 settle"),
            (call.session._journal, "close", "8 journal")):
        note(owner, name, label)
    return order


async def test_start_order_mic_last() -> None:
    call = make_call(greeting="Hello.", agent=Agent())
    order = traced(call)
    real = call.model.connect

    async def slow(*args: Any, **kwargs: Any) -> Any:
        link = await real(*args, **kwargs)
        await asyncio.sleep(2.0)                                         # until the start ack
        assert "open" not in order and "microphone" not in order
        return link
    call.model.connect = slow                                            # type: ignore[method-assign]
    await call.session.start()
    assert sorted(order[:2]) == ["connect", "warm"] and order[2] == "open"
    await asyncio.sleep(0.1)
    assert sorted(order[3:]) == ["greeting", "microphone", "uplink"]
    assert call.records("header") and len(call.link.audio) > 3            # paced silence flows
    await call.session.stop()


async def test_failed_start_unwinds() -> None:
    call = make_call()
    call.model.fail_connect = [error("E201")]
    with pytest.raises(EasyV2VError) as failed:
        await call.session.start()
    assert failed.value.code == "EASYV2V_E201"
    assert not call.transport.opened.is_set()
    report = await call.session.wait_closed()
    assert report.reason == "start_failed"
    with pytest.raises(EasyV2VError):
        await call.session.start()


async def test_on_session_head_start() -> None:
    call = make_call(greeting="Hello.")
    order = traced(call)
    done: list[float] = []

    async def handler(session: Any) -> None:
        await asyncio.sleep(5.0)
        done.append(call.now)
    call.session._hooks.append(handler)
    started = call.now
    await call.session.start()
    assert call.now - started == pytest.approx(1.5, abs=0.05) and "greeting" in order
    await asyncio.sleep(4.0)
    assert done                                                          # it goes on running
    await call.session.stop(force=True)

    call = make_call(briefing=_loaded)
    started = call.now
    await call.session.start()                                            # a quick loader costs only its own time
    assert call.now - started == pytest.approx(0.5, abs=0.05)
    assert "Parking is free." in call.link.setup.instructions
    await call.session.stop(force=True)


async def _loaded() -> str:
    await asyncio.sleep(0.5)
    return "Parking is free."


async def test_stop_eight_steps_and_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    async with calling(agent=Agent(), stop=False) as call:
        order = traced(call)
        call.voice.say("one two three four")
        await asyncio.sleep(0.5)
        report = await call.session.stop()
        assert order == ["1 admission", "3 signal", "4 writes", "5 transport", "6 link", "7 settle", "8 journal"]
        assert call.played == "one two three four"                        # 2: the sentence was heard to its end
        assert report.reason == "stopped" and report.usage_confirmed
        assert isinstance(call.events[-1], SessionEnded)
        assert call.records("played_words") == [{"words": "one two three four"}]
        assert call.session.steer.tell("too late").state is ReceiptState.REFUSED
    budgets = {name: getattr(lifecycle, name) for name in ("SPEAK", "SIGNAL", "WRITES", "FREE", "LINK", "SETTLE", "FLUSH")}
    assert budgets == {"SPEAK": Budget(10.0, 0.0), "SIGNAL": Budget(1.0, 0.2), "WRITES": Budget(5.0, 1.0),
                       "FREE": Budget(2.0, 0.5), "LINK": Budget(15.0, 1.0), "SETTLE": Budget(1.0, 0.2), "FLUSH": Budget(1.0, 0.2)}
    # every step gets its budget and no more, and every one runs although the ones before it hang or fail
    for force, expected in ((False, 1.0 + 5.0 + 2.0 + 15.0), (True, 0.2 + 1.0 + 0.5 + 1.0)):
        async with calling(agent=Agent(), stop=False) as call:
            async def hang(*args: Any, **kwargs: Any) -> None:
                await asyncio.sleep(1000)

            def fail(*args: Any, **kwargs: Any) -> None:
                raise OSError("broken")
            parts = call.core.parts
            for owner, name in ((parts.bridge, "shutdown"), (parts.gateway, "drain"), (call.transport, "close"),
                                (call.session._link, "close")):
                monkeypatch.setattr(owner, name, hang)
            monkeypatch.setattr(call.core, "settle", fail)
            started = call.now
            await call.session.stop(force=force)
            assert call.now - started == pytest.approx(expected, abs=0.4)
            assert "played_words" in [record["name"] for record in call.session._journal.records()]
            assert any("settle" in text for text in call.session._lifecycle.errors)


async def test_long_speech_is_cut_after_ten_seconds_and_when_the_caller_left() -> None:
    async with calling(stop=False) as call:
        call.voice.say("word " * 100)
        await asyncio.sleep(1.0)
        started = call.now
        await call.session.stop()
        assert call.now - started == pytest.approx(10.0, abs=0.5)
    async with calling(stop=False) as call:
        call.voice.say("word " * 100)
        await asyncio.sleep(1.0)
        started = call.now
        call.transport._events.close("caller_left")
        report = await call.session.wait_closed()
        assert call.now - started < 0.5 and report.reason == "caller_left"


async def test_stop_does_not_cancel_shielded_writes() -> None:
    async def run_write(seconds: float) -> tuple[Call, list[str], str]:
        agent, log = Agent(), []
        async with calling(agent=agent, stop=False) as call:
            agent.wait = asyncio.Event()
            call.session.tasks.ask("book friday")
            await asyncio.sleep(0.1)
            task = call.session.tasks.active
            assert task is not None

            async def body() -> str:
                try:
                    await asyncio.sleep(seconds)
                    log.append("finished")
                except asyncio.CancelledError:
                    log.append("cancelled")
                    raise
                return "ok"
            gateway = call.core.parts.gateway.for_task(task.id, task.revision)
            assert isinstance(await gateway.admit("book", {}, "c1"), Allow)
            waiting = asyncio.create_task(gateway.run("c1", body))
            await asyncio.sleep(0.5)
            await call.session.stop()
            waiting.cancel()
            return call, list(log), call.session.tasks.all[0].actions[0].status
    _, log, status = await run_write(3.0)
    assert log == ["finished"] and status == "ok"
    _, log, status = await run_write(60.0)                                # longer than step 4 waits: unknown, never cancelled
    assert log == [] and status == "unknown"


async def test_stop_joins_and_force_takes_over() -> None:
    async with calling(stop=False) as call:
        call.voice.say("word " * 100)
        await asyncio.sleep(1.0)
        started = call.now
        first = asyncio.create_task(call.session.stop())
        second = asyncio.create_task(call.session.stop())
        await asyncio.sleep(2.0)
        assert not first.done() and not second.done()
        await call.session.stop(force=True)
        assert call.now - started < 3.0
        assert (await first).reason == (await second).reason == "stopped"
        assert len(call.got(SessionEnded)) == 1
        await call.session.stop()                                         # idempotent


async def test_stop_from_handler_does_not_deadlock() -> None:
    async with calling(stop=False) as call:
        reports: list[Any] = []

        async def handler(event: CallerSaid) -> None:
            reports.append(await call.session.stop())
        call.session.subscribe(CallerSaid, handler)
        await call.caller.says("please hang up")
        await call.session.wait_closed()
        assert call.now - EPOCH_S < 10.0
        await asyncio.sleep(0.01)
        assert len(reports) == 1 and reports[0].reason == "stopped"


async def test_stop_from_inside_a_write_tool_does_not_deadlock() -> None:
    agent = Agent()
    async with calling(agent=agent, stop=False) as call:
        agent.wait = asyncio.Event()
        call.session.tasks.ask("hang up")
        await asyncio.sleep(0.1)
        task = call.session.tasks.active
        assert task is not None

        async def body() -> str:
            await call.session.stop()
            return "ok"
        started = call.now
        gateway = call.core.parts.gateway.for_task(task.id, task.revision)
        assert isinstance(await gateway.admit("hang_up", {}, "c1"), Allow)
        await gateway.run("c1", body)
        assert call.session._closed.is_set() and call.now - started < 5.0


async def test_stop_while_connecting() -> None:
    call = make_call()

    async def never(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(1000)
    call.model.connect = never                                            # type: ignore[method-assign]
    starting = asyncio.create_task(call.session.start())
    await asyncio.sleep(1.0)
    await call.session.stop()
    assert call.now < 3.0
    with pytest.raises(EasyV2VError) as failed:
        await starting
    assert failed.value.code == "EASYV2V_E408"


async def test_a_caller_who_hangs_up_while_the_provider_connects_ends_the_call() -> None:
    """Nobody reads the transport until the provider has answered, which it may never do."""
    phone = FakePhone()
    model, connects = StubModel(), 0
    session = Session(model=model, transport=TwilioTransport(phone, "MZ1"), journal=False)

    async def mute(*args: Any, **kwargs: Any) -> Any:
        nonlocal connects
        connects += 1
        await asyncio.sleep(12.0)
        raise TimeoutError
    model.connect = mute                                                 # type: ignore[method-assign]
    starting = asyncio.create_task(session.start())
    for _ in range(150):                                                 # 3 s of a caller who says hello
        phone.answer({"event": "media", "streamSid": "MZ1", "media": {"payload": "/w=="}})
        await asyncio.sleep(0.02)
    phone.answer({"event": "stop", "streamSid": "MZ1"})
    left = asyncio.get_running_loop().time()
    with pytest.raises(EasyV2VError) as failed:
        await starting
    assert failed.value.code == "EASYV2V_E408" and asyncio.get_running_loop().time() - left < 0.5
    assert (await session.wait_closed()).reason == "caller_left"
    await asyncio.sleep(60.0)
    assert connects == 1


async def test_a_transport_that_was_opened_halfway_is_closed() -> None:
    class Room(MemoryTransport):
        """Joins a room, and then something goes wrong."""
        closes = 0

        def __init__(self, *, hangs: bool) -> None:
            super().__init__()
            self.hangs = hangs

        async def open(self, input_format: AudioFormat, output_format: AudioFormat) -> None:
            await asyncio.sleep(1000.0 if self.hangs else 0.0)
            raise RuntimeError("the room is full")

        async def close(self) -> None:
            self.closes += 1
            await super().close()
    room = Room(hangs=False)
    with pytest.raises(RuntimeError, match="full"):
        await make_call(transport=room).session.start()
    assert room.closes == 1
    for how in ("stop", "cancel"):
        call = make_call(transport=(room := Room(hangs=True)))
        starting = asyncio.create_task(call.session.start())
        await asyncio.sleep(1.0)
        if how == "stop":
            await call.session.stop()
        else:
            starting.cancel()
        with pytest.raises((EasyV2VError, asyncio.CancelledError)):
            await starting
        assert room.closes == 1, how


async def test_no_waiter_hangs_after_stop() -> None:
    agent = Agent()
    async with calling(agent=agent, stages=[Stage("a", exits=["b"]), Stage("b")], ack=False, stop=False) as call:
        agent.wait = asyncio.Event()
        call.session.tasks.ask("book friday")
        call.caller.starts()                                              # so that nothing leaves
        await asyncio.sleep(0.1)
        steer = call.session.steer
        receipts = [steer.note("a"), steer.guide("b"), steer.tell("c"), steer.say(_clip()), steer.silence(until="resume"),
                    steer.correct("d")]
        waiting = [asyncio.create_task(_wait(receipt)) for receipt in receipts]
        waiting.append(asyncio.create_task(call.session.wait_closed()))
        rebase = asyncio.create_task(call.session.rebase())
        await asyncio.sleep(0.05)
        await call.session.stop(force=True)
        done, pending = await asyncio.wait([*waiting, rebase], timeout=1.0)
        assert not pending
        rebase.exception()
        assert all(receipt.settled for receipt in receipts)
        assert call.session.tasks.all[0].status in (TaskStatus.STOPPED, TaskStatus.FAILED)
        assert not call.core.host.running("")
        assert not [text for text in codes(call) if text.startswith("internal")]


def _clip() -> Any:
    return make_clip("hello")


async def _wait(receipt: Any) -> Any:
    return await receipt


async def test_nothing_leaves_after_admission_closed() -> None:
    """I17: only answers that are owed."""
    async with calling(stop=False) as call:
        call.voice.say("one two three four five six")
        await asyncio.sleep(0.3)
        held = call.session.steer.tell("the slot is open")
        stopping = asyncio.create_task(call.session.stop())
        await asyncio.sleep(0.05)
        sent = len(call.ops(object))
        await stopping
        assert held.settled
        assert not [op for op in call.ops(object)[sent:] if not isinstance(op, p.AnswerWork | p.AnswerWorkBatch)]


async def test_an_owed_answer_is_issued_while_steering_stays_closed() -> None:
    async with calling() as call:
        steering, receipts, seen = call.core.parts.steering, call.core.parts.receipts, []
        real = receipts.open

        def opened(*args: Any) -> Any:
            seen.append(steering.closed)
            return real(*args)
        receipts.open = opened                                             # type: ignore[method-assign, assignment]
        call.core.close_admission()
        owed = call.core.issue(AnswerLine("done", task_id="t1", work_id="w1"))
        other = call.core.issue(Tell("too late"))
        assert owed.state is not ReceiptState.REFUSED and other.state is ReceiptState.REFUSED
        assert seen == [True, True] and steering.closed


async def test_uplink_is_restarted_once_then_the_call_ends() -> None:
    call = make_call()
    failures: list[float] = []

    async def broken() -> None:
        failures.append(call.now)
        await asyncio.sleep(0.1)
        raise OSError("no audio")
    call.session._uplink.run = broken                                     # type: ignore[method-assign]
    await call.session.start()
    report = await call.session.wait_closed()
    assert len(failures) == 2 and report.reason == "uplink_failed"


async def test_host_timers_and_tasks() -> None:
    posted: list[Input] = []
    failed: list[str] = []
    loop = asyncio.get_running_loop()
    host = Host(loop.time, lifecycle.call_later, lambda name, exc: failed.append(name), posted.append)
    host.bind()
    host.arm("a", 1.0)
    host.arm("a", 2.0)                                                    # re-armed: the first never fires
    await asyncio.sleep(1.5)
    assert not posted
    await asyncio.sleep(1.0)
    fired, = posted
    assert isinstance(fired, TimerFired) and host.is_current(fired) and not host.is_current(fired)

    async def broken() -> None:
        raise ValueError
    host.spawn("x", broken())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert failed == ["x"]
