"""Runs a scenario many times and reports pass rates."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.journal.metrics import SessionReport


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    runs: int; passed: int; low: float; high: float      # pass rate with a 95% interval
    rates: Mapping[str, float]                           # missed hand-offs, unheard answers, false claims, forced sends


async def run_scenario(fn: Callable[[int], Awaitable[SessionReport]], *, n: int = 20,
                       grade: Callable[[SessionReport], bool]) -> ScenarioResult:
    # graded on ledger state, not prose
    raise NotImplementedError("WP5")
