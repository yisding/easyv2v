"""Every latency and hand-off figure, computed from journal records alone."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.steering.receipts import ReceiptRecord
    from easyv2v.types import TaskRecord, Turn


@dataclass(frozen=True, slots=True)
class Stat:
    count: int
    missing: int                                  # never hidden: a p50 over 3 of 40 turns says so
    p50_ms: float | None                          # None when count == 0; never a made-up number
    p95_ms: float | None                          # None below 20 samples
    max_ms: float | None
    low_confidence: int = 0                       # samples whose end point was interpolated (reported, and included)
    def within(self, ms: float) -> bool:
        # max <= ms. False with zero samples: an empty budget fails
        raise NotImplementedError("WP4")


@dataclass(frozen=True, slots=True)
class LatencyReport:
    first_word: Stat                              # turns with a cut-in are excluded and counted as missing
    answer: Stat
    answer_done: Stat
    steer: Mapping[str, Stat]                     # by verb; proven receipts only
    opportunity: Mapping[str, Stat]
    held: Mapping[str, Stat]
    stop: Stat
    added_hold: Stat                              # delay WE put on assistant audio; reserve excluded
    reserve: Stat
    released_unchecked_ms: int                    # held audio that was played without a check
    cut_ins: int                                  # voice onsets while the caller talked, or that the caller resumed over within 700 ms
    longest_silence_s: float
    longest_unexplained_silence_s: float          # 3.1: no open task, or no acknowledgement or status heard for it


@dataclass(frozen=True, slots=True)
class HandoffReport:
    caller_turns: int; delegated: int; recovered: int; adopted: int
    delegated_share: float | None                 # delegated / caller_turns; None with no turns
    recovery_missed: int                          # ClaimUnbacked, or the caller repeated a request no task covered
    answers: int; unheard: int; reoffered: int; gave_up: int
    status_reoffered: int                         # spoken updates that needed their second offer
    superseded: int                               # TASKS superseded by a newer revision (steers are in SessionReport.steers)
    refused_stale: int; forced_sends: int; false_claims: int


@dataclass(frozen=True, slots=True)
class SessionReport:
    reason: str
    turns: tuple[Turn, ...]
    receipts: tuple[ReceiptRecord, ...]           # plain data, so a saved journal yields the same report
    steers: Mapping[str, int]                     # directives by final ReceiptState value; "forced" counted too
    tasks: tuple[TaskRecord, ...]
    latency: LatencyReport
    handoffs: HandoffReport
    usage: Mapping[str, float]                    # voice seconds and agent runs metered apart
    usage_confirmed: bool
    journal: Path | None


def report_from(records: Iterable[Mapping[str, Any]]) -> SessionReport:
    # the same code for a live session and a saved journal
    raise NotImplementedError("WP4")


def render_timeline(records: Iterable[Mapping[str, Any]], *, width: int = 110) -> str:
    raise NotImplementedError("WP4")
