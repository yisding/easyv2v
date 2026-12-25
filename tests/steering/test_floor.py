"""The floor facts of 6.4, the commit definition and the three settle instants."""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Literal

import pytest

from easyv2v.steering.floor import FloorTracker
from easyv2v.types import Floor
from tests.support.build import BIDI, LIVE, TURN_BASED, make_row


def tracker(name: str = LIVE) -> FloorTracker:
    floor = FloorTracker(make_row(name))
    floor.state(0.0)
    return floor


def spoke(floor: FloorTracker, start: float, end: float, *, newest: int = 0, words: str = "book a table") -> None:
    floor.caller_voice(True, start, newest_segment=newest)
    floor.caller_text(words, False, (start + end) / 2, newest_segment=newest)
    floor.caller_voice(False, end, newest_segment=newest)


def test_floor_states_from_event_sequences() -> None:
    floor = tracker()
    assert floor.state(0.5).floor is Floor.QUIET and floor.state(0.5).turn == "none"
    floor.caller_voice(True, 1.0, newest_segment=0)
    assert floor.state(1.1).floor is Floor.CALLER and floor.state(1.1).caller_quiet_s == 0.0
    assert floor.state(1.1).turn == "none" and floor.state(1.4).turn == "undecided"               # sustained past 320 ms
    floor.caller_text("book a table", False, 1.6, newest_segment=0)
    floor.caller_voice(False, 2.0, newest_segment=0)
    now = floor.state(2.5)
    assert (now.floor, now.turn, now.caller_quiet_s, now.since_caller_text_s, now.caller_rev) == (
        Floor.UNDECIDED, "undecided", 0.5, 0.8999999999999999, 1)
    floor.voice_edge(True, True, 2.6)                       # the old sentence is audible: UNDECIDED outranks VOICE
    assert floor.state(2.6).floor is Floor.UNDECIDED
    floor.handoff("w1", 2.7)
    floor.work(True, 2.7)
    assert floor.state(2.7).floor is Floor.VOICE and floor.state(2.7).turn == "committed"
    floor.voice_edge(False, False, 3.0)
    assert floor.state(3.0).floor is Floor.WORKING and floor.state(3.4).voice_quiet_s == 0.3999999999999999
    floor.work(False, 3.5)
    assert floor.state(3.5).floor is Floor.QUIET
    states: tuple[Literal["open", "closed", "exclusive"], ...] = ("closed", "exclusive", "open")
    for state in states:
        floor.gate(state, 3.6)                            
        assert floor.state(3.6).gate == state
    floor.speech_requested(4.0)
    assert floor.state(7.9).speech_owed and not floor.state(8.0).speech_owed
    floor.speech_requested(9.0)
    floor.voice_onset(1, 9.5)
    assert not floor.state(9.5).speech_owed


def test_without_a_vad_the_transcript_says_who_talks() -> None:
    floor = tracker()
    floor.caller_text("book", False, 1.0, newest_segment=0)
    floor.caller_text("a table", False, 1.5, newest_segment=0)
    assert floor.state(2.1).floor is Floor.CALLER and not floor.utterance_ended(2.1)
    assert floor.state(2.2).floor is Floor.UNDECIDED and floor.utterance_ended(2.2)
    assert floor.state(2.2).caller_rev == 2


def test_commit_needs_handoff_or_speech_after_caller_words() -> None:
    by_handoff = tracker()
    spoke(by_handoff, 1.0, 2.0)
    by_handoff.handoff("w1", 2.3)
    assert by_handoff.state(2.3).turn == "committed"
    by_onset = tracker()
    spoke(by_onset, 1.0, 2.0, newest=7)
    by_onset.voice_onset(7, 2.2)                            # began before the caller's words
    assert by_onset.state(2.2).turn == "undecided"
    by_onset.voice_onset(8, 2.4)
    assert by_onset.state(2.4).turn == "committed"
    by_onset.caller_voice(True, 2.6, newest_segment=8)
    by_onset.caller_text("actually, Friday", False, 2.8, newest_segment=8)                        # more words
    assert by_onset.state(2.8).turn == "undecided"
    by_time = tracker()
    by_time.voice_edge(True, True, 0.5)
    by_time.caller_text("a table", False, 1.0, newest_segment=0, end_ms=900)
    by_time.voice_text(1.2, start_ms=800)
    assert by_time.state(1.2).turn == "undecided"
    by_time.voice_text(1.3, start_ms=1_000)
    assert by_time.state(1.3).turn == "committed"


def test_voice_heard_at_needs_a_played_onset() -> None:
    floor = tracker()
    floor.voice_onset(1, 1.0)
    floor.voice_edge(True, True, 1.0)
    assert floor.state(1.1).voice_audible and floor.state(1.1).voice_heard_at is None     # only about to be played
    floor.voice_played(1, 1.2)
    assert floor.state(1.3).voice_heard_at == 1.2
    floor.voice_onset(2, 2.0)
    assert floor.state(2.0).voice_heard_at == 1.2
    floor.voice_played(2, 2.3)
    assert floor.state(9.0).voice_heard_at == 2.3


def test_voice_played_changes_nothing_else() -> None:
    floor = tracker()
    spoke(floor, 1.0, 2.0)
    floor.speech_requested(2.1)
    before = floor.state(2.2)
    floor.voice_played(1, 2.2)
    assert floor.state(2.2) == replace(before, voice_heard_at=2.2) and before.turn == "undecided" and before.speech_owed


def test_our_own_answer_ends_an_owed_acknowledgement() -> None:
    floor = tracker()
    floor.handoff("d1", 1.0)
    floor.work_answered("d2", 1.1)
    assert floor.state(1.1).ack_owed and floor.state(1.1).ack_owed_for == "d1"
    floor.work_answered("d1", 1.2)
    assert not floor.state(1.2).ack_owed and floor.state(1.2).ack_owed_for is None
    other = tracker(BIDI)                                   # nothing is owed where a note cancels nothing
    other.handoff("d1", 1.0)
    assert not other.state(1.0).ack_owed
    other.work_answered("d1", 1.1)
    assert not other.state(1.1).ack_owed


def test_late_words_of_an_ended_utterance_do_not_reopen_the_turn() -> None:
    floor = tracker()
    spoke(floor, 1.0, 2.0)
    floor.handoff("w1", 2.2)
    floor.caller_text("for two", False, 2.5, newest_segment=0)
    assert floor.state(2.5).turn == "committed" and floor.state(2.5).caller_rev == 2
    still_talking = tracker()
    still_talking.caller_voice(True, 1.0, newest_segment=0)
    still_talking.caller_text("book", False, 1.5, newest_segment=0)
    still_talking.handoff("w1", 1.6)                        # it handed over before the caller had finished
    still_talking.caller_text("for Friday", False, 1.9, newest_segment=0)
    assert still_talking.state(1.9).turn == "undecided"


def test_stale_speech_does_not_commit_turn() -> None:                           # T55, unit form
    floor = tracker()
    floor.voice_onset(7, 0.5)
    floor.voice_edge(True, True, 0.5)
    floor.caller_voice(True, 1.0, newest_segment=7)
    floor.caller_text("no, Friday", False, 1.3, newest_segment=7, end_ms=1_300)
    floor.voice_edge(False, False, 1.4)                     # cut: segment 7 is fenced, and goes on for 1.4 s
    floor.caller_voice(False, 2.0, newest_segment=7)
    for at in (2.1, 2.3, 2.6):
        floor.voice_text(at, start_ms=int(at * 1_000))
        assert floor.state(at).floor is Floor.UNDECIDED
    floor.voice_onset(8, 2.9)
    assert floor.state(2.9).turn == "committed"


def test_settle_edges_fire_once_each() -> None:
    floor = tracker()
    asked = (floor.utterance_ended, floor.caller_settled, floor.exchange_settled)
    assert not any(ask(0.9) for ask in asked)
    floor.voice_edge(True, True, 0.5)
    spoke(floor, 1.0, 2.0)
    fired: dict[str, list[float]] = {ask.__name__: [] for ask in asked}
    for step in range(0, 121):
        at = 2.0 + step * 0.05
        if step == 80:                                      # the voice stops at 6.0
            floor.voice_edge(False, False, at)
        for ask in asked:
            if ask(at):
                fired[ask.__name__].append(round(at, 2))
    # the voice does not delay the caller's instants; the exchange needs both sides quiet for 500 ms
    assert fired == {"utterance_ended": [2.0], "caller_settled": [2.6], "exchange_settled": [6.5]}
    assert floor.state(8.0).turn == "settled"
    spoke(floor, 9.0, 10.0)
    assert floor.utterance_ended(10.0) and floor.caller_settled(10.6) and floor.exchange_settled(11.8)


def test_backchannel_does_not_undecide() -> None:
    floor = tracker()
    floor.voice_onset(1, 0.5)
    floor.voice_edge(True, True, 0.5)
    floor.caller_voice(True, 1.0, newest_segment=1)
    floor.caller_text("mm-hm", True, 1.2, newest_segment=1)
    assert floor.state(1.5).turn == "none"                  # 500 ms of sound: after a backchannel 700 ms are needed
    floor.caller_voice(False, 1.6, newest_segment=1)
    assert floor.state(1.6).turn == "none" and floor.state(1.6).caller_rev == 0 and floor.state(1.6).floor is Floor.VOICE
    floor.caller_voice(True, 3.0, newest_segment=1)
    assert floor.state(3.4).turn == "undecided"             # by energy, before the transcript arrives
    floor.caller_text("right", True, 3.5, newest_segment=1)
    assert floor.state(3.5).turn == "none"                  # which then says that it was nothing
    floor.caller_text("wait, no", False, 3.6, newest_segment=1)
    assert floor.state(3.6).turn == "undecided" and floor.state(3.6).caller_rev == 1


def test_ack_owed_cleared_only_by_onset_after_handoff() -> None:
    floor = tracker()
    floor.voice_onset(1, 1.0)
    floor.voice_edge(True, True, 1.0)
    floor.handoff("w1", 2.0)
    floor.voice_text(2.1, start_ms=2_050)                   # speech that was in progress already
    floor.voice_edge(True, True, 2.2)
    assert floor.state(2.2).ack_owed and floor.state(2.2).ack_owed_for == "w1"
    floor.voice_onset(2, 3.0)
    assert not floor.state(3.0).ack_owed and floor.state(3.0).ack_owed_for is None
    floor.handoff("w2", 4.0)
    assert floor.state(6.9).ack_owed_for == "w2" and not floor.state(7.0).ack_owed                # ack_window_s
    for name in (BIDI, TURN_BASED):                         # no automatic acknowledgement to protect
        other = tracker(name)
        other.handoff("w1", 1.0)
        assert not other.state(1.0).ack_owed and other.state(1.0).turn == "committed"


def test_model_busy_keeps_floor_voice() -> None:
    floor = tracker(BIDI)
    assert floor.state(0.1).model_idle is None
    floor.model_idle(False, 1.0)                            # we answered a call: it will generate now
    busy = floor.state(1.0)
    assert busy.floor is Floor.VOICE and not busy.voice_audible and busy.model_idle is False
    floor.model_idle(True, 2.0)
    assert floor.state(2.0).floor is Floor.QUIET


def test_noise_opens_the_turn_but_is_not_a_caller_turn() -> None:
    floor = tracker()
    floor.caller_voice(True, 1.0, newest_segment=0)
    assert floor.state(1.5).turn == "undecided" and floor.state(1.5).caller_rev == 0
    floor.caller_voice(False, 1.6, newest_segment=0)
    assert not floor.caller_settled(3.0)
    assert floor.exchange_settled(3.4) and floor.state(3.4).turn == "settled"


# ---- adversarial ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", [LIVE, BIDI, TURN_BASED])
def test_floor_property_random_event_sequences(name: str) -> None:
    """Whatever arrives in whatever order: the facts stay consistent, and each instant fires once per utterance."""
    row = make_row(name)
    behaviour = row.behaviour
    reply_grace, handoff_grace = behaviour.reply_grace_s.value, behaviour.handoff_grace_s.value
    ack_window, speech_owed = behaviour.ack_window_s.value, behaviour.speech_owed_s.value
    for seed in range(60):
        rng = random.Random(seed)
        floor, at, segment, vad = FloorTracker(row), 0.0, 0, seed % 2 == 0
        words = rev = 0
        handed: float | None = None
        asked: float | None = None
        activity, ended_for = 0, -1                         # caller events so far; which of them an utterance end answered
        for _ in range(300):
            at += rng.choice((0.0, 0.01, 0.05, 0.2, 0.4, 0.7, 2.5))
            event = rng.randrange(12)
            if event == 0 and vad:
                floor.caller_voice(rng.random() < 0.5, at, newest_segment=segment)
                activity += 1
            elif event == 1:
                backchannel = rng.random() < 0.3
                floor.caller_text(rng.choice(("", " ", "mm-hm", "no, Friday")), backchannel, at, newest_segment=segment,
                                  end_ms=rng.choice((None, int(at * 1_000))))
                activity += 1
                words += 1
            elif event == 2:
                segment += rng.randrange(2)
                floor.voice_onset(segment, at)
                handed = asked = None                       # an onset after the hand-off and after the request
            elif event == 3:
                audible = rng.random() < 0.5
                floor.voice_edge(audible, audible and rng.random() < 0.7, at)
            elif event == 4:
                floor.voice_text(at, start_ms=rng.choice((None, int(at * 1_000) - 300, int(at * 1_000) + 300)))
            elif event == 5:
                floor.model_idle(rng.random() < 0.5, at)
            elif event == 6:
                floor.handoff(f"w{seed}", at)
                handed = at
            elif event == 7:
                floor.speech_requested(at)
                asked = at
            elif event == 8:
                floor.work(rng.random() < 0.5, at)
            now = floor.state(at)
            where = (name, seed, at)
            assert (now.floor is Floor.CALLER) == now.caller_talking, where
            assert not now.caller_talking or now.caller_quiet_s == 0.0, where
            assert now.caller_talking or now.turn != "undecided" or now.floor is Floor.UNDECIDED, where
            assert rev <= now.caller_rev <= words, where                        # never back, never without words
            rev = now.caller_rev
            assert now.ack_owed == (now.ack_owed_for is not None), where
            if now.ack_owed:
                assert row.capabilities.note_cancels_auto_ack and handed is not None and at - handed < ack_window, where
            if now.speech_owed:
                assert asked is not None and at - asked < speech_owed, where
            assert min(now.caller_quiet_s, now.voice_quiet_s, now.since_caller_text_s) >= 0.0, where
            assert not now.voice_audible or now.voice_quiet_s == 0.0, where
            if floor.utterance_ended(at):
                assert not now.caller_talking and activity > ended_for, where   # once per utterance, never mid-word
                ended_for = activity
                assert not floor.utterance_ended(at), where
            if floor.caller_settled(at):
                assert min(now.caller_quiet_s, now.since_caller_text_s) >= reply_grace - 1e-6, where
                assert not floor.caller_settled(at), where
            if floor.exchange_settled(at):
                assert min(now.caller_quiet_s, now.since_caller_text_s) >= handoff_grace - 1e-6, where
                assert now.voice_quiet_s >= 0.5 - 1e-6 and floor.state(at).turn == "settled", where
                assert not floor.exchange_settled(at), where


def test_only_speech_that_began_after_the_caller_words_commits() -> None:
    """Every order of a stale onset, a stale transcript piece and a fresh onset around the caller's words."""
    for stale_segment in (0, 3, 7):
        for stale_onset_at in (1.1, 1.5, 2.1, 2.4):                             # during and after the caller's words
            floor = tracker()
            floor.voice_onset(7, 0.5)
            floor.voice_edge(True, True, 0.5)
            floor.caller_voice(True, 1.0, newest_segment=7)
            floor.caller_text("no, Friday", False, 1.3, newest_segment=7, end_ms=1_300)
            floor.voice_edge(False, False, 1.4)
            floor.caller_voice(False, 2.0, newest_segment=7)
            floor.voice_onset(stale_segment, stale_onset_at)                    # not above the newest one the caller knew
            floor.voice_text(stale_onset_at, start_ms=1_200)                    # words from before the caller's end
            assert floor.state(2.5).turn == "undecided", (stale_segment, stale_onset_at)
            floor.voice_onset(8, 2.6)
            assert floor.state(2.6).turn == "committed"
            floor.caller_voice(True, 3.0, newest_segment=8)
            floor.caller_text("and at three", False, 3.2, newest_segment=8)
            floor.caller_voice(False, 3.5, newest_segment=8)
            assert floor.state(3.6).turn == "undecided"                         # more words: undecided again
            floor.voice_onset(8, 3.7)
            assert floor.state(3.7).turn == "undecided"
