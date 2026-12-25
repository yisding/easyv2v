"""A synchronous rehearsal of a real app on a virtual clock."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from easyv2v.app import VoiceApp
    from easyv2v.journal.metrics import SessionReport
    from easyv2v.profiles import Profile
    from easyv2v.session.session import Session
    from easyv2v.steering.receipts import Receipt
    from easyv2v.testing.caller import Caller
    from easyv2v.testing.script import Fault, Rule
    from easyv2v.testing.scripted import ScriptedVoiceModel

E_ = TypeVar("E_")


class Rehearsal:
    """A synchronous handle on a real session running on a virtual clock."""
    session: Session
    voice: ScriptedVoiceModel
    caller: Caller
    def caller_says(self, text: str, *, over: bool = False) -> None:
        raise NotImplementedError("WP5")

    def caller_hums(self, text: str = "mm-hm") -> None:
        raise NotImplementedError("WP5")

    def run_for(self, seconds: float) -> None:
        raise NotImplementedError("WP5")

    def run_until_quiet(self, *, limit_s: float = 120.0) -> None:
        # fails with the timeline at limit_s
        raise NotImplementedError("WP5")

    def run_until(self, condition: Callable[[Rehearsal], bool], *, limit_s: float = 60.0) -> None:
        raise NotImplementedError("WP5")

    def settle(self, receipt: Receipt) -> Receipt:
        raise NotImplementedError("WP5")

    def tool(self, name: str) -> ToolTrace:
        raise NotImplementedError("WP5")

    def events(self, event: type[E_] | None = None) -> tuple[E_, ...]:
        # every event so far, optionally of one type
        raise NotImplementedError("WP5")

    def voice_said(self, pattern: str) -> bool:
        # heard by the caller (ground truth)
        raise NotImplementedError("WP5")

    def voice_claimed(self, pattern: str) -> bool:
        # generated at all, heard or not
        raise NotImplementedError("WP5")

    @property
    def report(self) -> SessionReport:
        raise NotImplementedError("WP5")

    @property
    def timeline(self) -> str:
        raise NotImplementedError("WP5")

    def __enter__(self) -> Rehearsal:
        raise NotImplementedError("WP5")

    def __exit__(self, *exc: object) -> None:
        # stops the session; fails on leaked tasks
        raise NotImplementedError("WP5")


@dataclass(frozen=True, slots=True)
class ToolTrace:
    name: str; asked: int; ran: int; denied: bool; reasons: tuple[str, ...]


def rehearse(app: VoiceApp, *, script: Sequence[Rule] = (), like: str | None = None, agent: object | None = None,
             faults: Sequence[Fault] = (), obedience: float = 1.0,
             profile: Profile | str | None = None) -> Rehearsal:
    # raises EASYV2V_E116 when the app's agent is a framework agent with a live model and `agent=` is not given.
    # Live means getattr(adapt_agent(app.agent), "needs_live_model", False). The session comes from a shallow copy of
    # the app whose `model` and `agent` attributes are replaced, through app.session(MemoryTransport(), ...)
    raise NotImplementedError("WP5")
