"""A recording Runtime with a settable floor and timers, and the receipts it hands out."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Generator, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, TypeVar

from easyv2v._clock import IdSource
from easyv2v.audio.formats import Clip
from easyv2v.errors import error
from easyv2v.events import Event
from easyv2v.session.ports import TimerFired
from easyv2v.steering.directives import Correct, Guide, Note, Say, Silence, kind_of
from easyv2v.steering.receipts import Evidence, Plan, Receipt, ReceiptRecord, ReceiptState, Route, SteerTiming
from easyv2v.types import Floor, FloorState, LatencyClass, LatencyCost, Strength
from tests.support.build import make_floor, make_view
from tests.support.calls import FakeCallHandle, FakeSteering, SimpleFacts

if TYPE_CHECKING:
    from easyv2v.audio.formats import Speaker
    from easyv2v.models.protocol import ModelOp
    from easyv2v.session.ports import Input
    from easyv2v.steering.directives import Directive
    from easyv2v.tools import ToolCall
    from easyv2v.view import CallHandle, ConversationView

EventT = TypeVar("EventT", bound=Event)

_IN_PROGRESS = frozenset({ReceiptState.HELD, ReceiptState.SENT, ReceiptState.ACKED, ReceiptState.PLAYING})
_PROVEN = frozenset({ReceiptState.ENFORCED, ReceiptState.OBSERVED})
_UNKNOWN = frozenset({ReceiptState.DELIVERED, ReceiptState.INCONCLUSIVE, ReceiptState.LOST})

DEFAULT_PLAN = Plan(Route.SPEECH, Strength.ADVISORY, LatencyCost(LatencyClass.NEXT_UTTERANCE))


class FakeReceipt(Receipt):
    """A receipt that a test moves by hand: `receipt.move(ReceiptState.OBSERVED, "heard")`."""
    def __init__(self, id: str, directive: Directive, plan: Plan = DEFAULT_PLAN, *, issued: float = 0.0) -> None:
        self.id = id
        self.directive = directive
        self.plan = plan
        self.forced = False
        self.attempts = 1
        self._state = ReceiptState.HELD
        self._why = ""
        self._waiting_for: str | None = "turn undecided"
        self._evidence: tuple[Evidence, ...] = ()
        self._timing = SteerTiming(issued)
        self._in_force = False
        self._callbacks: list[Callable[[Receipt], object]] = []
        self._changed: list[asyncio.Future[None]] = []

    def move(self, state: ReceiptState, why: str = "", *, evidence: tuple[Evidence, ...] = (), forced: bool = False,
             **timing: Any) -> FakeReceipt:
        """Set the state. Terminal states are final, as in the real receipt. `timing`: fields of SteerTiming."""
        if self.settled:
            raise AssertionError(f"{self.id} already ended {self._state}; it cannot become {state}")
        self._state, self._why = state, why or str(state)
        self._waiting_for = None
        self._evidence += evidence
        self.forced = self.forced or forced
        self._timing = replace(self._timing, **timing)
        if state in (ReceiptState.SENT, ReceiptState.ACKED):
            self._in_force = self.directive.lifetime != "once"
        waiting, self._changed = self._changed, []
        for future in waiting:
            if not future.done():
                future.set_result(None)
        if self.settled:
            callbacks, self._callbacks = self._callbacks, []
            for fn in callbacks:
                fn(self)
        return self

    def hold(self, waiting_for: str) -> None:
        self._waiting_for = waiting_for

    @property
    def state(self) -> ReceiptState:
        return self._state

    @property
    def proven(self) -> bool:
        return self._state in _PROVEN

    @property
    def unknown(self) -> bool:
        return self._state in _UNKNOWN

    @property
    def settled(self) -> bool:
        return self._state not in _IN_PROGRESS

    @property
    def why(self) -> str:
        return self._why

    @property
    def waiting_for(self) -> str | None:
        return self._waiting_for if self._state is ReceiptState.HELD else None

    @property
    def evidence(self) -> tuple[Evidence, ...]:
        return self._evidence

    @property
    def timing(self) -> SteerTiming:
        return self._timing

    @property
    def in_force(self) -> bool:
        return self._in_force

    def withdraw(self, reason: str = "app") -> bool:
        if self._state is ReceiptState.HELD:
            self.move(ReceiptState.CANCELLED, f"withdrawn: {reason}")
            return True
        was_in_force, self._in_force = self._in_force, False
        return was_in_force

    def on_settled(self, fn: Callable[[Receipt], object]) -> None:
        if self.settled:
            fn(self)
        else:
            self._callbacks.append(fn)

    def __await__(self) -> Generator[Any, None, Receipt]:
        while not self.settled:
            yield from self._next_change().__await__()
        return self

    async def reached(self, state: ReceiptState, *, timeout_s: float | None = None) -> bool:
        try:
            async with asyncio.timeout(timeout_s):
                while self._state is not state and not self.settled:
                    await self._next_change()
        except TimeoutError:
            pass
        return self._state is state

    def raise_if_failed(self) -> None:
        if not self.proven:
            raise error("E409", message=self._why or str(self._state))

    def record(self) -> ReceiptRecord:
        directive = self.directive
        if isinstance(directive, Say):
            text = directive.line if isinstance(directive.line, str) else directive.line.text
        else:
            text = directive.reason if isinstance(directive, Silence) else str(getattr(directive, "text", ""))
        return ReceiptRecord(
            self.id, str(kind_of(directive)), text, self._state, self._why, self.forced, self.attempts,
            str(self.plan.route), self.plan.strength.name.lower(), str(self.plan.latency.cls), str(self.plan.basis),
            confidence=str(self._timing.confidence), task_id=directive.task_id)

    def _next_change(self) -> asyncio.Future[None]:
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._changed.append(future)
        return future


@dataclass(frozen=True, slots=True)
class Timer:
    due: float
    token: int


class FakeRuntime:
    """Implements Runtime and records everything it is asked for.

    `log` holds every submit, emit, journal, issue and play_clip in one order; give it to a FakePlayer too and the order
    between playback, wire and events can be asserted. Time moves only through `advance()` or by setting `now`."""
    def __init__(self, *, now: float = 100.0, on_input: Callable[[Input], object] | None = None,
                 speaker: Speaker | None = None) -> None:
        self.now = now
        self.conn = 1
        self.tag = "7f3a"
        self.on_loop = True
        self.link_up = True                                # False: submit() returns False and records nothing in `ops`
        self.speaker = speaker
        self.on_input = on_input                           # called with every posted input, timers included
        self.plan_for: Callable[[Directive], Plan] = _plan_for
        self.deps: Any = None
        self.facts = SimpleFacts()
        self.refuse_stages: set[str] = set()
        # what was recorded
        self.log: list[tuple[str, Any]] = []
        self.ops: list[ModelOp] = []
        self.unsent: list[ModelOp] = []
        self.events: list[Event] = []
        self.records: list[tuple[str, dict[str, Any], str | None]] = []
        self.posted: list[Input] = []
        self.issued: list[FakeReceipt] = []
        self.clips: list[tuple[Clip, str]] = []
        self.stage_moves: list[tuple[str, str]] = []
        self.ended_calls: list[tuple[Clip | str | None, str]] = []
        self.timers: dict[str, Timer] = {}
        self.tasks: dict[str, asyncio.Task[object]] = {}
        self.unstarted: list[str] = []                     # spawned with no loop running; the coroutine was closed
        self.failures: dict[str, BaseException] = {}       # what spawned tasks raised
        self.steer = FakeSteering(self)
        self._ids = IdSource("s1")
        self._tokens = 0
        self._floor = make_floor()
        self._view = make_view()

    # ---- what a test sets and moves ----
    def set_floor(self, floor: Floor | FloorState, **changes: Any) -> FloorState:
        self._floor = replace(floor, **changes) if isinstance(floor, FloorState) else make_floor(floor, **changes)
        return self._floor

    def set_view(self, view: ConversationView | None = None, **changes: Any) -> ConversationView:
        self._view = replace(view or self._view, **changes)
        return self._view

    def advance(self, seconds: float) -> list[Input]:
        """Move time forward. Timers that fall due are posted in order, each at its own due time, including timers armed
        while an earlier one was handled. Returns what was posted meanwhile."""
        before, end = len(self.posted), self.now + seconds
        while self.timers:
            name = min(self.timers, key=lambda key: (self.timers[key].due, self.timers[key].token))
            if self.timers[name].due > end:
                break
            self.now = max(self.now, self.timers[name].due)
            self.fire(name)
        self.now = end
        return self.posted[before:]

    def fire(self, name: str) -> Input:
        """Post an armed timer now, whatever its delay."""
        timer = self.timers.pop(name)
        item = TimerFired(at=self.now, name=name, token=timer.token)
        self.post(item)
        return item

    def emitted(self, event: type[EventT]) -> list[EventT]:
        """The events of one class, in order."""
        return [item for item in self.events if isinstance(item, event)]

    def journaled(self, name: str) -> list[dict[str, Any]]:
        return [data for recorded, data, _ in self.records if recorded == name]

    async def settle(self) -> None:
        """Wait until every spawned task has ended. Tasks that wait for the test must be released first."""
        while self.tasks:
            await asyncio.wait(list(self.tasks.values()))

    # ---- Runtime ----
    @property
    def has_speaker(self) -> bool:
        return self.speaker is not None

    def new_id(self, prefix: str) -> str:
        return self._ids.next(prefix)

    def submit(self, op: ModelOp) -> bool:
        if not self.link_up:
            self.unsent.append(op)
            return False
        self.ops.append(op)
        self.log.append(("submit", op))
        return True

    def emit(self, event: Event) -> None:
        self.events.append(event)
        self.log.append(("emit", event))

    def journal(self, name: str, data: Mapping[str, Any], *, cause: str | None = None) -> None:
        self.records.append((name, dict(data), cause))
        self.log.append(("journal", name))

    def arm(self, name: str, delay_s: float) -> None:
        self._tokens += 1
        self.timers[name] = Timer(self.now + max(0.0, delay_s), self._tokens)

    def disarm(self, name: str) -> None:
        self.timers.pop(name, None)

    def spawn(self, name: str, coro: Coroutine[Any, Any, object]) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:                               # a synchronous test: remember the request, run nothing
            coro.close()
            self.unstarted.append(name)
            return
        self.cancel(name)
        task: asyncio.Task[object] = loop.create_task(coro, name=name)
        self.tasks[name] = task
        task.add_done_callback(lambda done: self._ended(name, done))

    def cancel(self, name: str) -> None:
        if name in self.tasks:
            self.tasks[name].cancel()

    def post(self, item: Input) -> None:
        self.posted.append(item)
        if self.on_input is not None:
            self.on_input(item)

    def view(self, trigger: str = "manual") -> ConversationView:
        return replace(self._view, facts=dict(self.facts) or self._view.facts, trigger=trigger)  # type: ignore[arg-type]

    def floor(self) -> FloorState:
        return self._floor

    def call_handle(self, tool_call: ToolCall | None = None) -> CallHandle:
        return FakeCallHandle(self, tool_call)

    def issue(self, directive: Directive) -> FakeReceipt:
        receipt = FakeReceipt(self.new_id("r"), directive, self.plan_for(directive), issued=self.now)
        self.issued.append(receipt)
        self.log.append(("issue", directive))
        return receipt

    def play_clip(self, clip: Clip, owner: str) -> FakeReceipt:
        self.clips.append((clip, owner))
        self.log.append(("play_clip", clip))
        return self.issue(Say(clip))

    async def speak(self, text: str) -> Clip:
        if self.speaker is None:
            raise error("E404")
        return await self.speaker(text)

    def _ended(self, name: str, task: asyncio.Task[object]) -> None:
        if self.tasks.get(name) is task:
            del self.tasks[name]
        failure = None if task.cancelled() else task.exception()
        if failure is not None:
            self.failures[name] = failure


def _plan_for(directive: Directive) -> Plan:
    """A plausible plan per kind. Set `runtime.plan_for` when the plan itself matters to a test."""
    if isinstance(directive, Silence):
        return Plan(Route.LOCAL, Strength.ENFORCED, LatencyCost(LatencyClass.INTERRUPT, cuts_speech="yes"))
    if isinstance(directive, Say) and isinstance(directive.line, Clip):
        return Plan(Route.CLIP, Strength.ENFORCED, LatencyCost(LatencyClass.LOCAL))
    if isinstance(directive, Correct):
        return replace(DEFAULT_PLAN, pre_silence=True)
    if isinstance(directive, Note):
        return replace(DEFAULT_PLAN, route=Route.FACT)
    if isinstance(directive, Guide):
        return replace(DEFAULT_PLAN, route=Route.RULE)
    return DEFAULT_PLAN
