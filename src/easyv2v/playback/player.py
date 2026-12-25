"""Everything between model audio and the transport."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat, Clip
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import AudioOut, GenerationEnded, Transcript
    from easyv2v.playback.gate import Claim, Gate
    from easyv2v.playback.ledger import Heard, PlaybackLedger
    from easyv2v.transports.protocol import Playhead, Transport


class Edge(StrEnum):
    ONSET = "onset"; OFFSET = "offset"


@dataclass(frozen=True, slots=True)
class Cut:
    at: float; segment: int; heard: Heard; discarded_ms: int; head: Playhead


@dataclass(frozen=True, slots=True)
class PumpReport:
    wrote_ms: int
    underrun: bool
    added_hold_ms: int                              # delay this tick added by an armed hold (not the reserve)
    released_unchecked_ms: int = 0                  # held audio released without a check (hold_timeout="play")
    dropped_unchecked_ms: int = 0                   # held audio dropped without a check (hold_timeout="drop")
    clip_done: str | None = None                    # clip id whose last sample a CONFIRMED report has passed
    clip_stalled: str | None = None                 # clip id whose exclusive claim reached its deadline unconfirmed
    played_onset: int | None = None                 # segment whose first voiced frame was played this tick


class Player:
    """Everything between model audio and the transport. Synchronous. Owns the Gate, the ledger and the queue."""
    gate: Gate
    ledger: PlaybackLedger
    def __init__(self, transport: Transport, row: ModelRow, *, model_format: AudioFormat, transport_format: AudioFormat,
                 hold_ms: int, hold_timeout: Literal["play", "drop"] = "play") -> None:
        raise NotImplementedError("WP1")

    # inputs
    def on_audio(self, ev: AudioOut, now: float) -> Edge | None:
        # segments the audio; ONSET/OFFSET of *producing*
        raise NotImplementedError("WP1")

    def on_generation_ended(self, ev: GenerationEnded, now: float) -> Edge | None:
        raise NotImplementedError("WP1")

    def on_transcript(self, ev: Transcript, now: float) -> None:
        raise NotImplementedError("WP1")

    def on_played(self, head: Playhead) -> Cut | None:
        # an amended Cut when a late report moved an ended epoch's cut
        raise NotImplementedError("WP1")

    def tick(self, now: float) -> PumpReport:
        # every 20 ms: write while written - played < lead (this epoch)
        raise NotImplementedError("WP1")

    # control: all synchronous, all safe to call in any order
    def duck(self, owner: str, now: float, *, db: float = -15.0, ttl_s: float = 2.0) -> Claim:
        raise NotImplementedError("WP1")

    def cut(self, owner: str, now: float) -> Cut:
        # fence newest, purge queue, transport.clear, ledger.cut
        raise NotImplementedError("WP1")

    def close(self, owner: str, now: float, *, ttl_s: float) -> tuple[Claim, Cut]:
        # cut + CLOSED claim
        raise NotImplementedError("WP1")

    def release(self, claim: Claim) -> None:
        raise NotImplementedError("WP1")

    def play_clip(self, clip: Clip, owner: str, now: float) -> Claim:
        # EXCLUSIVE claim; model audio is fenced meanwhile;
        # the clip's last frame is written with a mark
        raise NotImplementedError("WP1")

    def stop_clip(self, owner: str, now: float) -> Cut:
        raise NotImplementedError("WP1")

    def arm_hold(self, owner: str) -> None:
        # engages at the next onset; no deadline
        raise NotImplementedError("WP1")

    def disarm_hold(self, owner: str) -> None:
        # the last owner out removes the delay in the next silence
        raise NotImplementedError("WP1")

    def pass_text(self, segment: int, chars: int) -> None:
        # a hold-mode monitor has passed this much transcript
        raise NotImplementedError("WP1")

    def resume_at_next_dip(self) -> None:
        # the resume rule (6.5): a dip >= resume_dip_ms starts a new segment
        raise NotImplementedError("WP1")

    def fence_before(self, segment: int) -> bool:
        # fence every segment older than this one (6.5, flush_on_server)
        raise NotImplementedError("WP1")

    # read
    @property
    def segment(self) -> int:
        # newest segment received
        raise NotImplementedError("WP1")

    @property
    def producing(self) -> bool:
        # model output above the floor within 250 ms, or a generation is open (fenced or not)
        raise NotImplementedError("WP1")

    @property
    def speaking(self) -> bool:
        # producing an UNFENCED segment: the model is saying something the caller may hear
        raise NotImplementedError("WP1")

    @property
    def audible(self) -> bool:
        # speaking, or voiced audio is queued or unplayed, or a clip is playing
        raise NotImplementedError("WP1")

    @property
    def hold_armed(self) -> bool:
        raise NotImplementedError("WP1")

    def heard(self, segment: int | None = None) -> Heard:
        raise NotImplementedError("WP1")

    def untranscribed_ms(self) -> int:
        raise NotImplementedError("WP1")
