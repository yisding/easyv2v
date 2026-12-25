"""The delivery timing engine: what may leave now. Pure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.steering.directives import Directive, Kind
    from easyv2v.steering.receipts import Plan
    from easyv2v.types import FloorState


@dataclass(frozen=True, slots=True)
class Pending:
    receipt_id: str
    directive: Directive
    plan: Plan
    kind: Kind
    issued_at: float
    stage_rev: int


@dataclass(frozen=True, slots=True)
class Release:
    """One batch that becomes one group of wire messages: coalesced notes, merged rules, or one speech item."""
    items: tuple[Pending, ...]
    forced: bool
    waited_for: str                     # journaled: "caller talking", "turn undecided", "voice speaking", "gate closed", ...


class Delivery:
    """Pure. Asked after every input and every tick: what may leave now?"""
    def __init__(self, row: ModelRow) -> None:
        raise NotImplementedError("WP2")

    def offer(self, item: Pending) -> tuple[str, ...]:
        # returns receipt ids superseded by key
        raise NotImplementedError("WP2")

    def withdraw(self, receipt_id: str) -> bool:
        raise NotImplementedError("WP2")

    def drop_stage(self, below_rev: int) -> tuple[str, ...]:
        # held stage-lifetime items of older stages
        raise NotImplementedError("WP2")

    def drop_task(self, task_id: str, below_rev: int) -> tuple[str, ...]:
        raise NotImplementedError("WP2")

    def fresh_words(self, task_id: str, on: bool) -> None:
        # the caller said something new for this task: hold its answer
        raise NotImplementedError("WP2")

    def replaced(self, now: float) -> None:
        # a ReplaceInstructions just left: start speech_after_replace_s
        raise NotImplementedError("WP2")

    def due(self, floor: FloorState, now: float) -> tuple[Release, ...]:
        raise NotImplementedError("WP2")

    def expired(self, now: float) -> tuple[str, ...]:
        # items whose slot says at_cap="expire"
        raise NotImplementedError("WP2")

    def waiting_for(self, receipt_id: str) -> str | None:
        raise NotImplementedError("WP2")

    @property
    def pending(self) -> tuple[Pending, ...]:
        raise NotImplementedError("WP2")
