"""Runs a scenario many times and reports pass rates."""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.journal.metrics import SessionReport

_Z = 1.959964                                            # 95 %, two-sided


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    runs: int; passed: int; low: float; high: float      # pass rate with a 95% interval
    rates: Mapping[str, float]                           # missed hand-offs, unheard answers, false claims, forced sends


def _interval(passed: int, runs: int) -> tuple[float, float]:
    """Wilson's interval: it stays honest at 20 of 20, where the plain one has no width."""
    rate, spread = passed / runs, _Z * _Z / runs
    middle = (rate + spread / 2) / (1 + spread)
    half = _Z / (1 + spread) * math.sqrt(rate * (1 - rate) / runs + spread / (4 * runs))
    return middle - half if passed else 0.0, middle + half if passed < runs else 1.0


async def run_scenario(fn: Callable[[int], Awaitable[SessionReport]], *, n: int = 20,
                       grade: Callable[[SessionReport], bool]) -> ScenarioResult:
    # graded on ledger state, not prose
    """fn(index) runs one call and returns its report; the runs follow one another. An exception ends the scenario."""
    if n < 1:
        raise ValueError("n must be at least 1")
    reports = [await fn(index) for index in range(n)]
    passed = sum(bool(grade(report)) for report in reports)
    counts = [report.handoffs for report in reports]

    def rate(events: int, chances: int) -> float:
        return events / chances if chances else 0.0
    turns, answers = sum(count.caller_turns for count in counts), sum(count.answers for count in counts)
    receipts = sum(len(report.receipts) for report in reports)
    low, high = _interval(passed, n)
    return ScenarioResult(n, passed, low, high, {
        "missed_handoffs": rate(sum(count.recovery_missed for count in counts), turns),       # of the caller's turns
        "unheard_answers": rate(sum(count.unheard for count in counts), answers),             # of the answers
        "false_claims": rate(sum(count.false_claims for count in counts), turns),             # of the caller's turns
        "forced_sends": rate(sum(count.forced_sends for count in counts), receipts)})         # of the directives
