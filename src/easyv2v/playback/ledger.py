"""What the caller has heard, counted in samples."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.models.capabilities import Behaviour, Capabilities
    from easyv2v.models.protocol import Transcript
    from easyv2v.transports.protocol import Playhead
    from easyv2v.types import Confidence, Turn


class Fate(StrEnum):
    PLAYED = "played"; DUCKED = "ducked"; FENCED = "fenced"; FLUSHED = "flushed"; TRIMMED = "trimmed"


@dataclass(frozen=True, slots=True)
class Heard:
    text: str                                       # rounded DOWN to whole transcript pieces
    unheard: str                                    # generated after that, then fenced, flushed or still queued
    ms: int                                         # played duration of the segment
    confidence: Confidence


class PlaybackLedger:
    """Counts samples, not time. Every model sample gets exactly one Fate. Pure: no clock, no I/O."""
    def received(self, segment: int, samples: int, voiced: bool) -> None:
        raise NotImplementedError("WP1")

    def written(self, segment: int, samples: int, cursor: int, fate: Fate) -> None:
        # PLAYED or DUCKED
        raise NotImplementedError("WP1")

    def dropped(self, segment: int, samples: int, fate: Fate) -> None:
        # FENCED, FLUSHED, TRIMMED
        raise NotImplementedError("WP1")

    def __init__(self, caps: Capabilities, behaviour: Behaviour) -> None:
        raise NotImplementedError("WP1")

    def clip_written(self, clip_id: str, samples: int, cursor: int, total: int) -> None:
        raise NotImplementedError("WP1")

    def transcript(self, segment: int, piece: Transcript, rx_ms: int) -> None:
        raise NotImplementedError("WP1")

    def advance(self, head: Playhead) -> None:
        # current epoch: monotone, clamped to what was written. Older epoch: ignored
        raise NotImplementedError("WP1")

    def cut(self, head: Playhead) -> Heard:
        # freeze the newest segment at the final head of the epoch that just ended
        raise NotImplementedError("WP1")

    def amend(self, head: Playhead) -> Heard | None:
        # a late report for an ENDED epoch: re-freeze that cut; None if unchanged
        raise NotImplementedError("WP1")

    def clip_confirmed(self, clip_id: str) -> bool:
        # a confirmed report at or past the clip's last sample
        raise NotImplementedError("WP1")

    def heard(self, segment: int | None = None) -> Heard:
        raise NotImplementedError("WP1")

    def clip_heard(self, clip_id: str) -> float:
        # 0.0-1.0 of an app-supplied clip
        raise NotImplementedError("WP1")

    def played_at(self, segment: int, piece_index: int) -> float | None:
        # loop time a transcript piece was played
        raise NotImplementedError("WP1")

    def untranscribed_ms(self, segment: int, *, played_only: bool = False) -> int:
        # voiced audio with no transcript covering it. REALTIME and AHEAD rows: of what was received.
        # BURST rows (audio arrives far ahead of its transcript): of what has been PLAYED, or of the whole once it ended
        raise NotImplementedError("WP1")

    def turns(self) -> tuple[Turn, ...]:
        raise NotImplementedError("WP1")
