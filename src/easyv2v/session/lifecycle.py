"""Tasks and timers of a session, its start order and its eight-step stop."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

from easyv2v._clock import now as loop_now
from easyv2v.errors import error
from easyv2v.events import Problem, SessionEnded
from easyv2v.session.ports import CallerVoice, FromTransport, Tick, TimerFired
from easyv2v.transports.protocol import CallerAudio, TransportClosed

if TYPE_CHECKING:
    from easyv2v.session.core import Core
    from easyv2v.session.ports import Input
    from easyv2v.session.uplink import Uplink
    from easyv2v.transports.protocol import Transport

HEAD_START_S = 1.5                                 # a briefing loader and on_session handlers may delay the greeting this long
TICK_S = 0.02
_LATE_TICKS = 10                                   # further behind than this: go on from now instead of catching up
SHIELDED = "write:"                                # tasks with this name run to their end whatever happens to the agent (5.7)


class Handle(Protocol):
    def cancel(self) -> None: ...


def call_later(delay_s: float, fn: Callable[[], None]) -> Handle:
    return asyncio.get_running_loop().call_later(delay_s, fn)


class Host:
    """The part of Runtime that knows about asyncio: named timers, owned tasks, and the thread the session lives on."""
    def __init__(self, clock: Callable[[], float], later: Callable[[float, Callable[[], None]], Handle],
                 fail: Callable[[str, BaseException], None], post: Callable[[Input], None]) -> None:
        self.clock, self._later, self._fail, self._post = clock, later, fail, post
        self.loop: asyncio.AbstractEventLoop | None = None
        self._home: int | None = None
        self._tokens = 0
        self._timers: dict[str, tuple[int, Handle]] = {}
        self._named: dict[str, asyncio.Task[object]] = {}
        self._tasks: set[asyncio.Task[object]] = set()

    def bind(self) -> None:
        """Called on the session's loop, before anything else happens there."""
        self.loop, self._home = asyncio.get_running_loop(), threading.get_ident()

    @property
    def on_loop(self) -> bool:
        return self._home is None or threading.get_ident() == self._home

    # ---- timers ----
    def arm(self, name: str, delay_s: float) -> None:
        self.disarm(name)
        self._tokens += 1
        token = self._tokens
        self._timers[name] = (token, self._later(max(0.0, delay_s), lambda: self._post(
            TimerFired(at=self.clock(), name=name, token=token))))

    def disarm(self, name: str) -> None:
        if name in self._timers:
            self._timers.pop(name)[1].cancel()

    def is_current(self, item: TimerFired) -> bool:
        """False for a timer that was cancelled or armed again after it fired. A current one is used up."""
        if name_token := self._timers.get(item.name):
            if name_token[0] == item.token:
                del self._timers[item.name]
                return True
        return False

    def stop_timers(self) -> None:
        for name in list(self._timers):
            self.disarm(name)

    # ---- tasks ----
    def spawn(self, name: str, coro: Coroutine[Any, Any, object]) -> None:
        self.cancel(name)
        task: asyncio.Task[object] = asyncio.get_running_loop().create_task(self._contained(name, coro), name=name)
        self._named[name] = task
        self._tasks.add(task)
        task.add_done_callback(lambda done: self._ended(name, done, coro))

    def cancel(self, name: str) -> None:
        if name in self._named:
            self._named[name].cancel()

    def running(self, *prefixes: str) -> set[asyncio.Task[object]]:
        return {task for task in self._tasks if not task.done() and task.get_name().startswith(prefixes)}

    async def _contained(self, name: str, coro: Coroutine[Any, Any, object]) -> object:
        try:
            return await coro
        except Exception as failure:
            self._fail(name, failure)
            return None

    def _ended(self, name: str, task: asyncio.Task[object], coro: Coroutine[Any, Any, object]) -> None:
        coro.close()                                       # cancelled before its first step: nobody ever awaited it
        self._tasks.discard(task)
        if self._named.get(name) is task:
            del self._named[name]


class Budget(NamedTuple):
    graceful: float
    force: float


# the budgets of 6.11, by step
SPEAK, SIGNAL, WRITES, FREE, LINK, SETTLE, FLUSH = (
    Budget(10.0, 0.0), Budget(1.0, 0.2), Budget(5.0, 1.0), Budget(2.0, 0.5), Budget(15.0, 1.0), Budget(1.0, 0.2),
    Budget(1.0, 0.2))


class Lifecycle:
    """Starts and stops one session. `stop()` may be called from anywhere, also from code the session itself runs."""
    def __init__(self, core: Core, transport: Transport, uplink: Uplink, *,
                 open_transport: Callable[[], Awaitable[None]],            # with the negotiated formats
                 briefing: Callable[[], Coroutine[Any, Any, object]] | None,          # loads and stores it
                 hooks: Sequence[Callable[[], Coroutine[Any, Any, object]]],          # the on_session handlers
                 opened: Callable[[], None],                               # the journal header and SessionStarted
                 finish: Callable[[float], Awaitable[None]]) -> None:      # step 8: event queues, journal
        self._core, self._transport, self._uplink = core, transport, uplink
        self._open_transport, self._briefing, self.hooks = open_transport, briefing, hooks
        self._opened, self._finish = opened, finish
        self._pumps: dict[str, asyncio.Task[None]] = {}
        self._starting: asyncio.Task[Any] | None = None
        self._stopping: asyncio.Task[None] | None = None
        self._forced = asyncio.Event()
        self.callers: set[asyncio.Task[Any]] = set()                      # tasks that wait for this stop: never awaited here
        self.reason = ""
        self.errors: list[str] = []
        self.usage_confirmed = False
        self.transport_open = False

    # ---- start ----
    async def start(self) -> None:
        """Validated before; opens everything, the microphone last. A failed start unwinds what had been done."""
        if self._starting is not None or self._stopping is not None:
            raise error("E408", message="a session is started once; make a new Session for the next call",
                        fix="create the Session again")
        self._starting = starting = asyncio.create_task(self._start(), name="start")
        try:
            await starting
        except BaseException as failure:
            stopped = self._stopping is not None                           # stop() was called while we connected
            await self.stop(force=True, reason="start_failed")
            if stopped and isinstance(failure, asyncio.CancelledError) and not _being_cancelled():
                raise error("E408", message="the session was stopped while it connected", fix="start a new session") from None
            if isinstance(failure, BaseExceptionGroup):
                raise failure.exceptions[0] from None
            raise

    async def _start(self) -> None:
        core, host = self._core, self._core.host
        until = loop_now() + HEAD_START_S
        self._opened()
        line = asyncio.create_task(self._watch_the_line(), name="line")
        try:
            for index, hook in enumerate(self.hooks):
                host.spawn(f"hook:{index}", hook())
            async with asyncio.TaskGroup() as group:
                group.create_task(self._connect(until))
                group.create_task(core.parts.bridge.warm(core.shell.conversation_id))
            await self._head_start("hook:", until)
            self.transport_open = True                                     # half open after a failure: close() ends that too
            await self._open_transport()
        finally:
            line.cancel()
        for name, run in (("pump", self._pump), ("ingress", self._ingress), ("uplink", self._run_uplink)):
            self._pumps[name] = asyncio.create_task(self._guard(name, run()), name=name)
        core.begin_call()

    async def _watch_the_line(self) -> None:
        """Nobody reads the transport while the provider connects, which may take a minute. The caller may hang up."""
        if gone := getattr(self._transport, "gone", None):
            self._core.post(FromTransport(at=loop_now(), event=await gone()))

    async def _connect(self, until: float) -> None:
        """The first prompt carries the briefing, so the connection waits for its loader, but never longer than the budget."""
        if self._briefing is not None:
            self._core.host.spawn("briefing", self._briefing())
            await self._head_start("briefing", until)
        await self._core.link.start()

    async def _head_start(self, name: str, until: float) -> None:
        if waiting := self._core.host.running(name):
            await asyncio.wait(waiting, timeout=max(0.0, until - loop_now()))

    # ---- the tasks of the audio path ----
    async def _guard(self, name: str, run: Coroutine[Any, Any, None]) -> None:
        try:
            await run
        except Exception as failure:
            self._core.emit(Problem(code=f"{name}_failed", message=repr(failure), fatal=True))
            self.begin(f"{name}_failed")

    async def _pump(self) -> None:
        due = loop_now()
        while True:
            now = loop_now()
            if now - due > _LATE_TICKS * TICK_S:
                due = now
            self._core.post(Tick(at=now))
            due += TICK_S
            await asyncio.sleep(max(0.0, due - loop_now()))

    async def _ingress(self) -> None:
        async for event in self._transport.events():
            if isinstance(event, CallerAudio):
                self._uplink.on_audio(event.pcm, loop_now())
            else:
                self._core.post(FromTransport(at=loop_now(), event=event))
                if isinstance(event, TransportClosed):
                    return
        self._core.post(FromTransport(at=loop_now(), event=TransportClosed("closed")))

    async def _run_uplink(self) -> None:
        """Restarted once: a session that cannot hear is over, but one bad frame is not a reason to end a call."""
        try:
            await self._uplink.run()
        except Exception as failure:
            self._core.emit(Problem(code="uplink_restarted", message=repr(failure), fatal=False))
            self._core.post(CallerVoice(at=loop_now(), speaking=False))
            await self._uplink.run()

    # ---- stop ----
    def begin(self, reason: str, *, force: bool = False) -> asyncio.Task[None]:
        """Start the stop, or join the one that runs. Synchronous, so a step of the Core can call it."""
        if force:
            self._forced.set()
        if self._stopping is None:
            self.reason = reason
            self._stopping = asyncio.get_running_loop().create_task(self._run_stop(), name="stop")
        return self._stopping

    async def stop(self, *, force: bool = False, reason: str = "stopped") -> None:
        stopping = self.begin(reason, force=force)
        caller = asyncio.current_task()
        if caller is not None:
            self.callers.add(caller)
        try:
            await asyncio.shield(stopping)
        finally:
            if caller is not None:
                self.callers.discard(caller)

    async def _run_stop(self) -> None:
        core = self._core
        if self._starting is not None and not self._starting.done():       # stop() while connecting
            self._starting.cancel()
            await asyncio.wait({self._starting}, timeout=0.2)
        self._close_admission()                                            # 1
        await self._step("speech", self._let_it_be_heard, SPEAK)           # 2
        await self._step("signal", self._signal, SIGNAL)                   # 3
        await self._step("writes", self._drain_writes, WRITES)             # 4
        await self._step("transport", self._free_the_caller, FREE)         # 5
        await self._step("link", self._close_link, LINK)                   # 6
        await self._step("settle", self._settle, SETTLE)                   # 7
        await self._step("journal", self._flush, FLUSH)                    # 8
        core.host.stop_timers()

    def _close_admission(self) -> None:
        try:
            self._core.close_admission()
        except Exception as failure:
            self._failed("admission", failure)

    def _failed(self, step: str, failure: BaseException) -> None:
        self.errors.append(f"{step}: {failure!r}")
        self._core.emit(Problem(code="stop", message=f"{step}: {failure!r}", fatal=False))

    async def _step(self, name: str, run: Callable[[float], Awaitable[None]], budget: Budget) -> None:
        """One step, within its budget. A forced stop cuts a running step down to the budget it has under force.
        Every step runs, whatever became of the one before it."""
        forced = self._forced.is_set()
        limit = budget.force if forced else budget.graceful
        if limit <= 0:
            return
        work = asyncio.ensure_future(run(limit))
        watch = asyncio.ensure_future(self._forced.wait())
        try:
            await asyncio.wait({work, watch} if not forced else {work}, timeout=limit, return_when=asyncio.FIRST_COMPLETED)
            if not work.done() and not forced and self._forced.is_set() and budget.force > 0:
                await asyncio.wait({work}, timeout=budget.force)
            if not work.done():
                work.cancel()
                await asyncio.wait({work}, timeout=0.05)
                if not self._forced.is_set() and name != "speech":
                    self.errors.append(f"{name}: over its budget of {limit:g} s")
            elif not work.cancelled() and (failure := work.exception()) is not None:
                self._failed(name, failure)
        finally:
            watch.cancel()

    async def _let_it_be_heard(self, budget_s: float) -> None:
        while self._core.still_speaking():
            await asyncio.sleep(TICK_S)

    async def _signal(self, budget_s: float) -> None:
        host, bridge = self._core.host, self._core.parts.bridge
        watchers = host.running("director:", "monitor:", "hook:", "briefing") - self.callers
        for task in watchers:
            task.cancel()
        ended = asyncio.ensure_future(bridge.shutdown(budget_s=budget_s))  # cancels the agent runs and waits for them
        await asyncio.wait({ended, *watchers}, timeout=budget_s)
        if ended.done():
            ended.result()

    async def _drain_writes(self, budget_s: float) -> None:
        writes = self._core.host.running(SHIELDED)
        only_callers = bool(writes) and writes <= self.callers            # a write tool that waits for this stop itself
        await self._core.parts.gateway.drain(budget_s=0.0 if only_callers else budget_s)

    async def _free_the_caller(self, budget_s: float) -> None:
        for name in ("uplink", "pump"):
            if name in self._pumps:
                self._pumps[name].cancel()
                await asyncio.wait({self._pumps[name]}, timeout=budget_s / 4)
        if self.transport_open:
            await self._transport.close()
        if "ingress" in self._pumps:
            self._pumps["ingress"].cancel()

    async def _close_link(self, budget_s: float) -> None:
        self.usage_confirmed = await self._core.link.close(timeout_s=budget_s)

    async def _settle(self, budget_s: float) -> None:
        self._core.settle(self.reason)
        host = self._core.host
        left = {task for task in host.running("") if task not in self.callers and task is not asyncio.current_task()}
        for task in left:
            if not task.get_name().startswith(SHIELDED):
                task.cancel()
        if left := {task for task in left if not task.get_name().startswith(SHIELDED)}:
            await asyncio.wait(left, timeout=budget_s)

    async def _flush(self, budget_s: float) -> None:
        self._core.emit(SessionEnded(reason=self.reason, duration_s=self._core.elapsed()))
        self._core.flush()
        await self._finish(budget_s)


def _being_cancelled() -> bool:
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0
