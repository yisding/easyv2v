"""Hand-offs that never came."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.bridge.bridge import Bridge
    from easyv2v.bridge.ledger import TaskLedger
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import WorkCall
    from easyv2v.profiles import Profile
    from easyv2v.session.ports import Runtime
    from easyv2v.view import ConversationView


class Recovery:
    """The missed hand-off sweep. The ONLY owner of promise and claim decisions and of their events."""
    def __init__(self, ledger: TaskLedger, bridge: Bridge, row: ModelRow, profile: Profile, language: str,
                 triage: Callable[[ConversationView], bool | Awaitable[bool]] | None, runtime: Runtime) -> None:
        raise NotImplementedError("WP3")

    def on_caller_settled(self, view: ConversationView, now: float) -> None:
        # rules 1, 2 and 4 (6.7)
        raise NotImplementedError("WP3")

    def on_exchange_settled(self, view: ConversationView, now: float) -> None:
        # rules 3, 5 and 6
        raise NotImplementedError("WP3")

    def on_voice_utterance(self, text: str, heard: bool, now: float) -> None:
        # remembers promise and claim phrases;
        # emits PromiseUnbacked / ClaimUnbacked
        raise NotImplementedError("WP3")

    def covers(self, ev: WorkCall, now: float) -> str | None:
        # task id that should adopt a late hand-off
        raise NotImplementedError("WP3")
