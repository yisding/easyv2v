"""What the voice is told about work."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Answer
    from easyv2v.bridge.ledger import TaskLedger
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.profiles import BridgePolicy, Profile
    from easyv2v.session.ports import Runtime
    from easyv2v.steering.receipts import Receipt
    from easyv2v.types import FloorState, TaskRecord


class Results:
    """What the voice is told about work: silent progress, the spoken update, the answer, the re-offers, the waiting clip."""
    def __init__(self, ledger: TaskLedger, row: ModelRow, profile: Profile, policy: BridgePolicy,
                 runtime: Runtime) -> None:
        raise NotImplementedError("WP3")

    def progress(self, task: TaskRecord, text: str, now: float) -> None:
        raise NotImplementedError("WP3")

    def answer(self, task: TaskRecord, answer: Answer, now: float) -> None:
        # envelope -> AnswerLine -> delivery
        raise NotImplementedError("WP3")

    def failure(self, task: TaskRecord, why: Literal["failed", "stopped", "deadline"], now: float) -> None:
        # truth table
        raise NotImplementedError("WP3")

    def receipt(self, provider_ids: Sequence[str], status: Literal["working", "needs_confirmation"], now: float,
                *, question: str = "") -> None:
        # Gemini: close open calls with a receipt
        raise NotImplementedError("WP3")

    def close_silently(self, provider_id: str, text: str, now: float) -> None:
        # "revised", "joined", "nothing was asked"
        raise NotImplementedError("WP3")

    def status(self, task: TaskRecord, now: float) -> None:
        # a bound status line, on request (6.6 step 4)
        raise NotImplementedError("WP3")

    def on_receipt(self, receipt: Receipt, now: float) -> None:
        # told state; the single re-offers
        raise NotImplementedError("WP3")

    def on_floor(self, floor: FloorState, now: float) -> None:
        # the spoken update rule, the waiting clip
        raise NotImplementedError("WP3")

    def on_caller_turn(self, now: float) -> None:
        # expire_after_turns
        raise NotImplementedError("WP3")
