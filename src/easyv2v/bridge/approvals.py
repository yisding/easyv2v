"""Questions to the caller."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Question, Reply
    from easyv2v.bridge.ledger import TaskLedger
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.profiles import BridgePolicy
    from easyv2v.session.ports import Runtime
    from easyv2v.steering.receipts import Receipt


class Approvals:
    """Questions to the caller. One open at a time; others queue."""
    def __init__(self, ledger: TaskLedger, row: ModelRow, policy: BridgePolicy, language: str,
                 runtime: Runtime) -> None:
        raise NotImplementedError("WP3")

    async def ask(self, task_id: str, question: Question, *, values: Sequence[str] = ()) -> Reply:
        # values: the argument values in the question; ALL must be heard for the question to count as asked
        raise NotImplementedError("WP3")

    def on_caller_words(self, text: str, started_at: float, now: float) -> bool:
        # True while a question is open:
        # the words are buffered, not forwarded
        raise NotImplementedError("WP3")

    def on_utterance_end(self, text: str, started_at: float, now: float) -> bool:
        # True: consumed as a reply (or discarded)
        raise NotImplementedError("WP3")

    def on_key(self, key: str, now: float) -> None:
        raise NotImplementedError("WP3")

    def on_receipt(self, receipt: Receipt, heard_at: float | None, now: float) -> None:
        # the question was heard / not heard
        raise NotImplementedError("WP3")

    def on_timer(self, name: str, now: float) -> None:
        raise NotImplementedError("WP3")

    def close_all(self, kind: Literal["superseded", "closed"], now: float) -> None:
        raise NotImplementedError("WP3")

    @property
    def open_question(self) -> str | None:
        raise NotImplementedError("WP3")
