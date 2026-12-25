"""The one path every tool call takes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from easyv2v.brains.protocol import ToolGateway
    from easyv2v.bridge.approvals import Approvals
    from easyv2v.bridge.ledger import TaskLedger
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.profiles import BridgePolicy, Profile
    from easyv2v.session.ports import Runtime
    from easyv2v.steering.stages import StageMachine
    from easyv2v.tools import Effect, GateFn, ToolRule, ToolSpec
    from easyv2v.types import FloorState


class Gateway:
    """Every tool call passes here, whether a framework, the voice model or a ToolSpec started it."""
    def __init__(self, ledger: TaskLedger, stages: StageMachine, rules: Mapping[str, ToolRule],
                 specs: Mapping[str, ToolSpec], row: ModelRow, profile: Profile, policy: BridgePolicy,
                 approvals: Approvals, approver: GateFn | None, runtime: Runtime) -> None:
        # approvals: where step 8 parks a spoken question. approver: Session(approvals=), for framework pauses
        raise NotImplementedError("WP3")

    def for_task(self, task_id: str, revision: int, origin: Literal["agent", "voice"] = "agent") -> ToolGateway:
        raise NotImplementedError("WP3")

    def block_writes(self, owner: str, until: float) -> None:
        # a monitor block or a pending stop phrase; capped at 10 s
        raise NotImplementedError("WP3")

    def unblock_writes(self, owner: str) -> None:
        raise NotImplementedError("WP3")

    def on_floor(self, fs: FloorState, now: float) -> None:
        # called by the Core after every input: wakes writes
        # waiting at the commit guard
        raise NotImplementedError("WP3")

    def writes_in_flight(self) -> int:
        raise NotImplementedError("WP3")

    def close(self, reason: str) -> None:
        # teardown: everything from here on is denied
        raise NotImplementedError("WP3")

    async def drain(self, *, budget_s: float) -> None:
        # teardown step 4: wait for shielded writes, then mark unknown
        raise NotImplementedError("WP3")

    def effect_of(self, name: str) -> Effect:
        raise NotImplementedError("WP3")
