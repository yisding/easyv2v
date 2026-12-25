"""Evidence windows over speech the caller heard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from easyv2v.types import Confidence

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.playback.ledger import Heard
    from easyv2v.steering.receipts import Evidence, Receipt


@dataclass(frozen=True, slots=True)
class Verdict:
    receipt_id: str
    evidence: Evidence
    opportunity_at: float | None = None
    effect_at: float | None = None
    confidence: Confidence = Confidence.HIGH


class Verifier:
    """Evidence windows. Fed by the Core; returns verdicts; never writes receipt state itself."""
    def __init__(self, row: ModelRow, language: str) -> None:
        raise NotImplementedError("WP2")

    def watch(self, receipt: Receipt, *, placed_at: float, placed_ms: int | None, quiet_line: bool) -> None:
        # placed_ms: the ack's end_ms on the provider timeline, where the row has transcript times
        raise NotImplementedError("WP2")

    def utterance(self, segment: int, heard: Heard, started_at: float, ended: bool, now: float) -> tuple[Verdict, ...]:
        raise NotImplementedError("WP2")

    def piece(self, segment: int, text: str, start_ms: int, played_at: float | None, now: float) -> tuple[Verdict, ...]:
        raise NotImplementedError("WP2")

    def tool_call(self, name: str, now: float) -> tuple[Verdict, ...]:
        # a voice-side call: evidence for a stage check (6.10)
        raise NotImplementedError("WP2")

    def gap(self, reason: str, now: float) -> None:
        # audio without transcript, missing frames, reconnect
        raise NotImplementedError("WP2")

    def tick(self, now: float) -> tuple[Verdict, ...]:
        # windows that closed by time
        raise NotImplementedError("WP2")

    def cancel(self, receipt_id: str) -> None:
        raise NotImplementedError("WP2")
