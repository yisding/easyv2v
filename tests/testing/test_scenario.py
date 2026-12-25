from __future__ import annotations

import dataclasses

import pytest

from easyv2v.journal.metrics import HandoffReport, SessionReport, report_from
from easyv2v.steering.receipts import ReceiptRecord, ReceiptState
from easyv2v.testing.scenario import run_scenario


def _report(index: int) -> SessionReport:
    """Even runs are clean. Odd ones miss one hand-off of four turns, leave one answer of two unheard and force one send."""
    odd = index % 2
    counts = HandoffReport(caller_turns=4, delegated=2, recovered=0, adopted=0, delegated_share=0.5, recovery_missed=odd,
                           answers=2, unheard=odd, reoffered=0, gave_up=0, status_reoffered=0, superseded=0, refused_stale=0,
                           forced_sends=odd, false_claims=0)
    receipts = tuple(ReceiptRecord(f"r{n}", "tell", "x", ReceiptState.OBSERVED) for n in range(5))
    return dataclasses.replace(report_from([]), handoffs=counts, receipts=receipts, reason=str(index))


async def test_scenario_interval() -> None:
    seen: list[int] = []

    async def run(index: int) -> SessionReport:
        seen.append(index)
        return _report(index)
    result = await run_scenario(run, n=20, grade=lambda report: report.handoffs.recovery_missed == 0)
    assert seen == list(range(20))
    assert (result.runs, result.passed) == (20, 10)
    assert (round(result.low, 3), round(result.high, 3)) == (0.299, 0.701)       # Wilson, 95 %: published values
    assert result.rates == {"missed_handoffs": 0.125, "unheard_answers": 0.25, "false_claims": 0.0, "forced_sends": 0.1}
    every = await run_scenario(run, grade=lambda report: True)
    assert (every.runs, every.passed, every.high) == (20, 20, 1.0) and round(every.low, 3) == 0.839, "20 of 20 is not 100 %"
    none = await run_scenario(run, n=5, grade=lambda report: False)
    assert (none.passed, none.low) == (0, 0.0) and round(none.high, 3) == 0.434
    with pytest.raises(ValueError):
        await run_scenario(run, n=0, grade=lambda report: True)


async def test_rates_are_zero_without_anything_to_count() -> None:
    async def run(index: int) -> SessionReport:
        return report_from([])
    assert set((await run_scenario(run, n=2, grade=lambda report: True)).rates.values()) == {0.0}
