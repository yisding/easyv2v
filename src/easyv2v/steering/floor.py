"""Who has the floor, and whether the model has committed to the caller's last words. Pure."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from easyv2v.types import Floor, FloorState

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow

_MUTUAL_QUIET_S = 0.5                               # both sides, before an exchange counts as settled
_BACKCHANNEL_CONFIRM_S = 0.7                        # sustained caller audio after nothing but "mm-hm" (6.5)
_EPS = 1e-9


class FloorTracker:
    """Pure reducer over events. Answers: who has the floor, has the model committed to the caller's last words,
    and which of the three settle instants (6.4) has just been reached?"""
    def __init__(self, row: ModelRow) -> None:
        behaviour = row.behaviour
        self._acks_itself = row.capabilities.note_cancels_auto_ack
        self._text_quiet_s: float = behaviour.caller_text_quiet_ms.value / 1000
        self._confirm_s: float = behaviour.barge_confirm_ms.value / 1000
        self._ack_window_s: float = behaviour.ack_window_s.value
        self._speech_owed_s: float = behaviour.speech_owed_s.value
        self._reply_grace_s: float = behaviour.reply_grace_s.value
        self._handoff_grace_s: float = behaviour.handoff_grace_s.value
        self._began: float | None = None                   # the first input: quiet times are counted from it
        self._text_lag_s: float = behaviour.transcript_tail_s.value
        # the caller
        self._has_vad = False
        self._vad_on = False
        self._voice_from = 0.0                             # when the sustained caller audio began, or the last commit
        self._voice_to: float | None = None                # the last VAD offset
        self._text_at: float | None = None                 # the last transcript fragment
        self._words_at: float | None = None                # the last one that was not a backchannel
        self._only_backchannel = False                     # nothing but backchannels in this utterance so far
        self._newest_at_start = 0                          # the newest segment when the caller's utterance began
        self._last_end_ms: int | None = None
        self._caller_rev = 0
        self._was_talking = False
        # the voice and the model
        self._audible = self._speaking = False
        self._quiet_from: float | None = None
        self._heard_at: float | None = None                # the newest played onset of an unfenced segment
        self._idle: bool | None = None
        self._gate: Literal["open", "closed", "exclusive"] = "open"
        self._work = False
        # the exchange
        self._turn: Literal["none", "undecided", "committed", "settled"] = "none"
        # what a sound that was nothing goes back to
        self._turn_before: Literal["none", "undecided", "committed", "settled"] = "none"
        self._undecided_by_energy = False
        self._committed_at = 0.0
        self._ack_for: str | None = None
        self._ack_from = 0.0
        self._speech_from: float | None = None
        self._utterance_open = self._caller_open = self._exchange_open = False    # which instants are still to come

    # ---- the caller ----
    def caller_voice(self, speaking: bool, now: float, *, newest_segment: int) -> None:
        # local VAD edge
        self._see(now)
        if speaking and not self._talking(now):
            self._utterance_begins(newest_segment)
        self._has_vad = True
        if speaking and not self._vad_on:
            self._voice_from = now
        elif not speaking and self._vad_on:
            self._sustained(now)                           # it may have crossed the threshold since the last look
            self._voice_to = now
        self._vad_on = speaking
        self._utterance_open |= speaking

    def caller_text(self, text: str, backchannel: bool, now: float, *, newest_segment: int,
                    end_ms: int | None = None) -> None:
        if not text.strip():
            return
        self._see(now)
        talking = self._talking(now)
        # with a VAD: words of an utterance that had ended before the model committed to it change nothing
        late = (self._has_vad and not talking and self._turn == "committed" and self._voice_to is not None
                and self._committed_at >= self._voice_to and now - self._voice_to < self._text_lag_s)
        if not talking and not self._utterance_open and not late:
            self._utterance_begins(newest_segment)
        self._text_at = now
        if end_ms is not None:
            self._last_end_ms = max(end_ms, self._last_end_ms or 0)
        self._utterance_open |= not self._has_vad
        self._caller_open = self._exchange_open = True
        if backchannel:
            self._only_backchannel = self._words_at is None or self._only_backchannel
            if self._undecided_by_energy:                  # the sound was only "mm-hm"
                self._turn, self._undecided_by_energy = self._turn_before, False
                self._voice_from = now
            return
        self._only_backchannel = False
        self._words_at = now
        self._caller_rev += 1
        if late:
            return
        self._turn, self._undecided_by_energy = "undecided", False

    def _utterance_begins(self, newest_segment: int) -> None:
        self._newest_at_start = newest_segment
        self._only_backchannel = False
        self._words_at = None

    def _talking(self, now: float) -> bool:
        if self._has_vad:
            return self._vad_on
        return self._text_at is not None and now - self._text_at < self._text_quiet_s - _EPS

    def _sustained(self, now: float) -> None:
        """Caller audio past the barge-in threshold opens the turn before any transcript arrives."""
        if not self._vad_on or self._turn == "undecided":
            return
        needed = max(self._confirm_s, _BACKCHANNEL_CONFIRM_S) if self._only_backchannel else self._confirm_s
        if now - self._voice_from >= needed - _EPS:
            self._turn_before, self._turn, self._undecided_by_energy = self._turn, "undecided", True
            self._exchange_open = True

    # ---- the voice and the model ----
    def voice_onset(self, segment: int, now: float) -> None:
        # an UNFENCED segment began: may commit the turn
        self._see(now)
        self._sustained(now)
        self._speech_from = None
        if self._ack_for is not None:                      # it began after the hand-off, or it would not be an onset now
            self._ack_for = None
        if segment > self._newest_at_start and self._turn == "undecided":
            self._commit(now)

    def voice_played(self, segment: int, now: float) -> None:
        # the first voiced frame of an UNFENCED segment was played to the caller
        self._see(now)
        self._heard_at = now

    def voice_edge(self, audible: bool, speaking: bool, now: float) -> None:
        # Player.audible / Player.speaking changed
        self._see(now)
        if self._audible and not audible:
            self._quiet_from = now
        self._audible, self._speaking = audible, speaking

    def voice_text(self, now: float, *, start_ms: int | None = None) -> None:
        self._see(now)
        if start_ms is not None and self._last_end_ms is not None and start_ms > self._last_end_ms and (
                self._speaking and self._turn == "undecided"):
            self._commit(now)                              # fenced speech does not count: a stale sentence proves nothing

    def model_idle(self, idle: bool, now: float) -> None:
        # ModelIdle, or False when we answered a call
        self._see(now)
        self._idle = idle

    def gate(self, state: Literal["open", "closed", "exclusive"], now: float) -> None:
        self._see(now)
        self._gate = state

    def handoff(self, work_id: str, now: float) -> None:
        # commit; an acknowledgement is now owed for it
        self._see(now)
        self._commit(now)
        if self._acks_itself:
            self._ack_for, self._ack_from = work_id, now

    def work_answered(self, work_id: str, now: float) -> None:
        # we answered that hand-off ourselves: its acknowledgement is no longer worth waiting for
        self._see(now)
        if self._ack_for == work_id:
            self._ack_for = None

    def work(self, open: bool, now: float) -> None:
        self._see(now)
        self._work = open

    def speech_requested(self, now: float) -> None:
        # we sent something that asks for speech
        self._see(now)
        self._speech_from = now

    def _commit(self, now: float) -> None:
        self._turn, self._undecided_by_energy = "committed", False
        self._committed_at = now
        self._voice_from = now                             # a caller who talks on needs a full threshold again

    def _see(self, now: float) -> None:
        if self._began is None:
            self._began = now

    # ---- questions ----
    def state(self, now: float) -> FloorState:
        self._see(now)
        self._sustained(now)
        if self._ack_for is not None and now - self._ack_from >= self._ack_window_s - _EPS:
            self._ack_for = None
        if self._speech_from is not None and now - self._speech_from >= self._speech_owed_s - _EPS:
            self._speech_from = None
        talking = self._talking(now)
        if talking:
            floor = Floor.CALLER
        elif self._turn == "undecided":
            floor = Floor.UNDECIDED
        elif self._audible or self._idle is False:
            floor = Floor.VOICE
        else:
            floor = Floor.WORKING if self._work else Floor.QUIET
        return FloorState(
            floor, talking, self._audible, self._speaking, self._idle, self._gate, self._turn, self._work,
            ack_owed=self._ack_for is not None, ack_owed_for=self._ack_for, speech_owed=self._speech_from is not None,
            caller_quiet_s=self._caller_quiet(now), voice_quiet_s=self._voice_quiet(now),
            since_caller_text_s=self._since(self._text_at, now), caller_rev=self._caller_rev,
            voice_heard_at=self._heard_at)

    def utterance_ended(self, now: float) -> bool:
        # True once per caller utterance
        if not self._utterance_open or self._talking(now):
            return False
        self._utterance_open = False
        return True

    def caller_settled(self, now: float) -> bool:
        # True once per caller turn (voice state ignored)
        if not self._caller_open or not self._quiet_for(self._reply_grace_s, now):
            return False
        self._caller_open = False
        return True

    def exchange_settled(self, now: float) -> bool:
        # True once per caller turn (both sides quiet)
        if not self._exchange_open or not self._quiet_for(self._handoff_grace_s, now) or (
                self._voice_quiet(now) < _MUTUAL_QUIET_S - _EPS):
            return False
        self._exchange_open = False
        self._turn, self._undecided_by_energy = "settled", False
        return True

    def _quiet_for(self, wanted_s: float, now: float) -> bool:
        return self._caller_quiet(now) >= wanted_s - _EPS and self._since(self._text_at, now) >= wanted_s - _EPS

    def _caller_quiet(self, now: float) -> float:
        if self._talking(now):
            return 0.0
        return self._since(self._voice_to if self._has_vad else self._text_at, now)

    def _voice_quiet(self, now: float) -> float:
        return 0.0 if self._audible else self._since(self._quiet_from, now)

    def _since(self, at: float | None, now: float) -> float:
        """Seconds since `at`, or since the first input when that has never happened."""
        return max(0.0, now - (at if at is not None else self._began if self._began is not None else now))
