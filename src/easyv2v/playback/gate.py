"""Who may be heard: claims on the output, and the watermark that keeps stale speech out."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal


class ClaimKind(IntEnum):
    DUCK = 1         # play quieter
    CLOSED = 2       # discard model audio
    EXCLUSIVE = 3    # discard model audio; only this owner's clip plays


@dataclass(frozen=True, slots=True)
class Claim:
    id: int
    kind: ClaimKind
    owner: str                                      # "barge_in", "monitor:refund_promise", "say:r7", "silence:r9"
    opened_at: float
    deadline: float                                 # mandatory: no claim can mute the agent for good
    gain_db: float = 0.0


class Gate:
    """The strongest live claim decides admission; ducking is independent of it. Releasing one claim can never undo
    another's. Pure and synchronous."""
    stale_through: int                              # watermark: segments <= this are never played
    def __init__(self) -> None:
        raise NotImplementedError("WP1")

    def claim(self, kind: ClaimKind, owner: str, *, now: float, ttl_s: float, gain_db: float = 0.0) -> Claim:
        raise NotImplementedError("WP1")

    def release(self, claim: Claim) -> None:
        # idempotent
        raise NotImplementedError("WP1")

    def expire(self, now: float) -> tuple[Claim, ...]:
        # drop claims past their deadline; returns them
        raise NotImplementedError("WP1")

    def fence(self, segment: int) -> bool:
        # stale_through = max(stale_through, segment); True if it moved
        raise NotImplementedError("WP1")

    def admits(self, segment: int, owner: str = "model") -> bool:
        raise NotImplementedError("WP1")

    def effective(self) -> Claim | None:
        # the strongest live CLOSED or EXCLUSIVE claim, else None
        raise NotImplementedError("WP1")

    def gain_db(self) -> float:
        # the minimum over live DUCK claims, whatever else is live; 0.0 with none
        raise NotImplementedError("WP1")

    def state(self) -> Literal["open", "closed", "exclusive"]:
        raise NotImplementedError("WP1")
