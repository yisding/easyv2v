"""T68: the session's verbs from real worker threads, on a real clock. State changes only on the loop's thread (I23)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from easyv2v.events import CallerSaid, FactsChanged, StageChanged
from easyv2v.journal.writer import Journal, read_journal
from easyv2v.steering.receipts import ReceiptState
from easyv2v.steering.stages import Stage
from tests.session.invariants import Checker
from tests.session.kit import make_call

WORKERS, ROUNDS = 6, 15


async def test_threads_steer_facts_and_stage() -> None:
    call = make_call(stages=[Stage("a", exits=["b"]), Stage("b", exits=["a"])])
    checker, session, core = Checker(call), call.session, call.core
    here = threading.get_ident()
    elsewhere: list[str] = []

    def guarded(owner: Any, name: str) -> None:
        real: Callable[..., Any] = getattr(owner, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if threading.get_ident() != here:
                elsewhere.append(name)
            return real(*args, **kwargs)
        setattr(owner, name, wrapped)
    for owner, name in ((core, "_handle"), (core, "_finish_step"), (core.parts.delivery, "offer"), (core.parts.receipts, "record"),
                        (core.parts.store, "add"), (core.parts.stages, "evaluate"), (core.shell, "write"),
                        (core.shell, "publish")):
        guarded(owner, name)
    await session.start()
    call.voice.begin()
    try:
        receipts: list[Any] = []
        moved: list[bool] = []

        def work(worker: int) -> None:
            assert threading.get_ident() != here
            for number in range(ROUNDS):
                receipts.append(session.steer.note(f"note {worker}.{number}", key=f"k{worker}"))
                session.facts[f"fact{worker}"] = number
                assert session.facts[f"fact{worker}"] == number
                if worker < 2:
                    moved.append(session.stages.go("ab"[number % 2]).moved)
        await asyncio.wait_for(asyncio.gather(*(asyncio.to_thread(work, worker) for worker in range(WORKERS))), 20)
        await asyncio.sleep(0.1)
        assert not elsewhere
        assert len(receipts) == WORKERS * ROUNDS
        assert all(core.parts.receipts.get(receipt.id) is receipt for receipt in receipts)     # taken over, not copied
        assert all(receipt.settled or receipt.state is not ReceiptState.REFUSED for receipt in receipts)
        assert {name: session.facts[name] for name in session.facts} == {f"fact{worker}": ROUNDS - 1 for worker in range(WORKERS)}
        assert len(call.got(FactsChanged)) == WORKERS * ROUNDS
        changes = call.got(StageChanged)
        assert len(changes) == 1 + sum(moved) and any(moved)                                   # the first entry, then each move
        assert [change.revision for change in changes] == list(range(1, len(changes) + 1))
        assert all(change.before == earlier.after for earlier, change in zip(changes, changes[1:], strict=False))
        waited = await asyncio.wait_for(asyncio.to_thread(session.steer.tell, "the table is free"), 5)
        await asyncio.sleep(0.05)
        assert waited.state is not ReceiptState.REFUSED
        assert not checker.violations
    finally:
        await session.stop(force=True)
        call.voice.end()


async def test_sync_handlers_run_on_the_loop() -> None:
    """A plain function subscribed to an event runs on the loop's thread."""
    call = make_call()
    seen: list[int] = []
    call.session.subscribe(CallerSaid, lambda event: seen.append(threading.get_ident()))
    await call.session.start()
    try:
        await call.caller.says("hello there", seconds=0.1)
        await call.until(lambda: seen, within=5.0)
        assert seen == [threading.get_ident()]
    finally:
        await call.session.stop(force=True)


async def test_a_call_ends_although_every_thread_of_the_pool_is_blocked(tmp_path: Path) -> None:
    release = threading.Event()
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
    call = make_call()
    call.session._journal = Journal(tmp_path / "call.jsonl", session_id=call.session.id, wire=False)
    await call.session.start()
    blocked = asyncio.create_task(asyncio.to_thread(release.wait, 30))       # a synchronous tool whose backend hangs
    try:
        async with asyncio.timeout(5):
            report = await call.session.stop(force=True)
        assert report.reason == "stopped" and not call.session._lifecycle.errors
        written = call.session._journal._thread
        assert written is not None and not written.is_alive()                # flushed to its end
        assert "session_ended" in [record["name"] for record in read_journal(tmp_path / "call.jsonl")]
        assert not blocked.done()
    finally:
        release.set()
        await blocked
