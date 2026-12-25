"""Rebuilds the caller's request from our own transcript."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.brains.protocol import BrainTask
    from easyv2v.profiles import BridgePolicy
    from easyv2v.types import ActionRecord, TaskRecord
    from easyv2v.view import ConversationView


class RequestBuilder:
    def __init__(self, policy: BridgePolicy) -> None:
        raise NotImplementedError("WP3")

    def build(self, record: TaskRecord, view: ConversationView, *, provider_request: str | None,
              optional: bool, replaces: str | None, already_done: Sequence[ActionRecord]) -> BrainTask:
        raise NotImplementedError("WP3")

    def mark_ran(self, turn_count: int) -> None:
        # advances the transcript cursor
        raise NotImplementedError("WP3")

    def newer_than_last_run(self, view: ConversationView) -> bool:
        # does our transcript hold caller words the agent has not seen?
        raise NotImplementedError("WP3")
