"""From a directive to a plan, and from a released batch to model operations. Pure."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v._clock import IdSource
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import ModelOp, ToolDecl
    from easyv2v.profiles import BridgePolicy, Profile
    from easyv2v.steering.delivery import Pending
    from easyv2v.steering.directives import Directive
    from easyv2v.steering.receipts import Plan
    from easyv2v.transports.protocol import Precision


@dataclass(frozen=True, slots=True)
class PlanContext:
    has_speaker: bool = False
    owns_playback: bool = True          # False for a future sideband topology
    has_stages: bool = False
    precision: Precision = "device"


@dataclass(frozen=True, slots=True)
class Situation:
    """What lower() needs at the moment of writing."""
    now: float
    conn: int
    tag: str                            # per-session control tag, e.g. "7f3a"
    stage: str | None
    stage_rev: int
    instructions: str                   # the full recomposed voice prompt, for Route.REPLACE
    tools: tuple[ToolDecl, ...]


def plan(directive: Directive, row: ModelRow, profile: Profile, ctx: PlanContext) -> Plan:
    # pure
    raise NotImplementedError("WP2")


def lower(batch: Sequence[Pending], plan: Plan, row: ModelRow, s: Situation, ids: IdSource) -> tuple[ModelOp, ...]:
    # pure
    raise NotImplementedError("WP2")


def lowering_table(rows: Mapping[str, ModelRow]) -> list[dict[str, str]]:
    # section 7.1, generated; compared in a test
    raise NotImplementedError("WP2")


def latency_table(rows: Mapping[str, ModelRow], profile: Profile, policy: BridgePolicy) -> list[dict[str, str]]:
    # section 3.3, generated: directive rows from plan(), the rest from MECHANISMS; compared in a test
    raise NotImplementedError("WP2")
# the non-directive rows of 3.3 as data: mechanism, class, costs, default. WP2 fills it together with latency_table()
MECHANISMS: tuple[Mapping[str, str], ...] = ()
