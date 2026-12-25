"""Who has the floor, and whether the model has committed to the caller's last words. Pure."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.types import FloorState


class FloorTracker:
    """Pure reducer over events. Answers: who has the floor, has the model committed to the caller's last words,
    and which of the three settle instants (6.4) has just been reached?"""
    def __init__(self, row: ModelRow) -> None:
        raise NotImplementedError("WP2")

    def caller_voice(self, speaking: bool, now: float, *, newest_segment: int) -> None:
        # local VAD edge
        raise NotImplementedError("WP2")

    def caller_text(self, text: str, backchannel: bool, now: float, *, newest_segment: int,
                    end_ms: int | None = None) -> None:
        raise NotImplementedError("WP2")

    def voice_onset(self, segment: int, now: float) -> None:
        # an UNFENCED segment began: may commit the turn
        raise NotImplementedError("WP2")

    def voice_edge(self, audible: bool, speaking: bool, now: float) -> None:
        # Player.audible / Player.speaking changed
        raise NotImplementedError("WP2")

    def voice_text(self, now: float, *, start_ms: int | None = None) -> None:
        raise NotImplementedError("WP2")

    def model_idle(self, idle: bool, now: float) -> None:
        # ModelIdle, or False when we answered a call
        raise NotImplementedError("WP2")

    def gate(self, state: Literal["open", "closed", "exclusive"], now: float) -> None:
        raise NotImplementedError("WP2")

    def handoff(self, work_id: str, now: float) -> None:
        # commit; an acknowledgement is now owed for it
        raise NotImplementedError("WP2")

    def work(self, open: bool, now: float) -> None:
        raise NotImplementedError("WP2")

    def speech_requested(self, now: float) -> None:
        # we sent something that asks for speech
        raise NotImplementedError("WP2")

    def state(self, now: float) -> FloorState:
        raise NotImplementedError("WP2")

    def utterance_ended(self, now: float) -> bool:
        # True once per caller utterance
        raise NotImplementedError("WP2")

    def caller_settled(self, now: float) -> bool:
        # True once per caller turn (voice state ignored)
        raise NotImplementedError("WP2")

    def exchange_settled(self, now: float) -> bool:
        # True once per caller turn (both sides quiet)
        raise NotImplementedError("WP2")
