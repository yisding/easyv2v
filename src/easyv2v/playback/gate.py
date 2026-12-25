"""Who may be heard: claims on the output, and the watermark that keeps stale speech out."""

from __future__ import annotations

import math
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
        self.stale_through = 0
        self._live: dict[int, Claim] = {}
        self._last_id = 0

    def claim(self, kind: ClaimKind, owner: str, *, now: float, ttl_s: float, gain_db: float = 0.0) -> Claim:
        """A lifetime of zero or less gives a claim that the next expire() drops: control calls never raise for it."""
        if not math.isfinite(ttl_s):
            raise ValueError("a claim needs a deadline: ttl_s must be finite")
        self._last_id += 1
        claim = Claim(self._last_id, kind, owner, now, now + max(0.0, ttl_s), gain_db)
        self._live[claim.id] = claim
        return claim

    def release(self, claim: Claim) -> None:
        # idempotent
        self._live.pop(claim.id, None)

    def expire(self, now: float) -> tuple[Claim, ...]:
        # drop claims past their deadline; returns them
        gone = tuple(claim for claim in self._live.values() if claim.deadline <= now)
        for claim in gone:
            del self._live[claim.id]
        return gone

    def fence(self, segment: int) -> bool:
        # stale_through = max(stale_through, segment); True if it moved
        moved = segment > self.stale_through
        self.stale_through = max(self.stale_through, segment)
        return moved

    def admits(self, segment: int, owner: str = "model") -> bool:
        claim = self.effective()
        if claim is None:
            return segment > self.stale_through
        return claim.kind is ClaimKind.EXCLUSIVE and claim.owner == owner

    def effective(self) -> Claim | None:
        # the strongest live CLOSED or EXCLUSIVE claim, else None
        """Of two of the same kind, the newer one."""
        shut = (claim for claim in self._live.values() if claim.kind is not ClaimKind.DUCK)
        return max(shut, key=lambda claim: (claim.kind, claim.id), default=None)

    def gain_db(self) -> float:
        # the minimum over live DUCK claims, whatever else is live; 0.0 with none
        return min((claim.gain_db for claim in self._live.values() if claim.kind is ClaimKind.DUCK), default=0.0)

    def state(self) -> Literal["open", "closed", "exclusive"]:
        claim = self.effective()
        if claim is None:
            return "open"
        return "closed" if claim.kind is ClaimKind.CLOSED else "exclusive"
