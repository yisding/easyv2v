"""A Core over doubles: every component, the wire and the event stream write to one log."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from easyv2v._clock import IdSource
from easyv2v.events import Event
from easyv2v.models.capabilities import ModelRow
from easyv2v.models.protocol import ModelEvent, ModelOp
from easyv2v.profiles import BridgePolicy, Limits
from easyv2v.session.core import Core, Shell
from easyv2v.session.ports import Input, LinkChanged, Tick
from easyv2v.view import Facts
from tests.support import FakeRuntime, make_parts, make_row, make_transport_info


class FakeLink:
    """The LinkPort. `up` and `conn` are the test's."""
    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.log, self.conn, self.up = log, 1, True
        self.sent: list[ModelOp] = []
        self.rebases: list[tuple[str, bool]] = []
        self.usage: Mapping[str, float] = {}
        self.fenced_ms = 0

    def submit(self, op: ModelOp) -> bool:
        self.sent.append(op)
        self.log.append(("wire", op))
        return self.up

    def on_event(self, ev: ModelEvent, now: float) -> None: self.log.append(("Link.on_event", ev))
    def on_standby(self, conn: int, ev: ModelEvent, now: float) -> bool: return False
    def on_link_changed(self, item: LinkChanged) -> None: self.log.append(("Link.on_link_changed", item))
    def on_timer(self, name: str, now: float) -> None: self.log.append(("Link.on_timer", name))
    def on_tick(self, now: float) -> None: self.log.append(("Link.on_tick", now))
    async def start(self) -> None: ...
    def begin_rebase(self, reason: str, *, at_once: bool = False) -> None: self.rebases.append((reason, at_once))
    async def rebase(self, reason: str) -> None: ...
    async def close(self, *, timeout_s: float) -> bool: return True


class NoTimer:
    def cancel(self) -> None: ...


class CoreRig:
    """Must be made inside a running loop. Time is `rig.now`; the loop's own clock plays no part."""
    def __init__(self, row: ModelRow | None = None, *, stages: Any = (), **parts: Any) -> None:
        self.runtime = FakeRuntime()
        self.log = self.runtime.log
        self.now = 100.0
        self.published: list[Event] = []
        self.timers: list[tuple[float, Callable[[], None]]] = []
        self.left: list[str] = []
        self.records: list[tuple[str, dict[str, Any]]] = []
        self.core = Core(Shell(
            session_id="s1", conversation_id="c1", tag="7f3a", info=make_transport_info(), ids=IdSource("s1"),
            facts=Facts({}, on_change=lambda keys: self.core.facts_changed(keys)), policy=BridgePolicy(), limits=Limits(),
            write=self._write, publish=self._publish, leave=self.left.append, hang_up=self.left.append, stages=stages,
            clock=lambda: self.now, later=self._later))
        self.parts = make_parts(self.runtime, row=row or make_row(), **parts)
        self.parts.oversight.blocked_by = ""                         # set by its constructor, which a double does not run
        self.link = FakeLink(self.log)
        self.core.attach(self.parts, self.link)
        self.core.begin()
        self.log.clear()

    def _write(self, name: str, data: Mapping[str, Any], cause: str | None) -> int:
        self.records.append((name, dict(data)))
        return len(self.records)

    def _publish(self, event: Event) -> None:
        self.published.append(event)
        self.log.append(("publish", event))

    def _later(self, delay_s: float, fn: Callable[[], None]) -> NoTimer:
        self.timers.append((self.now + delay_s, fn))
        return NoTimer()

    def post(self, item: Input) -> list[str]:
        """Handle one input. Returns the names of the calls that were made, up to the first step of "after every input"."""
        self.log.clear()
        self.core.post(item)
        return self.calls()

    def calls(self) -> list[str]:
        return [name for name, _ in self.log]

    def tick(self) -> list[str]:
        return self.post(Tick(at=self.now))
