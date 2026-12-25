from __future__ import annotations

from typing import Any

import pytest

from easyv2v.audio.formats import AudioFormat, Clip
from easyv2v.audio.pcm import rms
from easyv2v.audio.resample import Resampler
from easyv2v.errors import EasyV2VError
from easyv2v.models.protocol import Transcript
from easyv2v.playback.gate import ClaimKind
from easyv2v.playback.ledger import Fate
from easyv2v.playback.player import Edge
from easyv2v.testing import vox
from easyv2v.types import Confidence
from tests.playback.rig import LOUD, Rig, cut_up
from tests.support import make_clip
from tests.support.build import BIDI, DUPLEX, LIVE, MULAW8, PCM24

# ---- segments --------------------------------------------------------------------------------------------

def test_energy_segments_count_received_samples_not_wall_time() -> None:
    rig = Rig()
    rig.quiet(100)
    rig.say("one")
    rig.quiet(380)                                         # a pause inside a sentence
    rig.say("two")
    assert rig.player.segment == 1
    rig.quiet(100)
    rig.idle(2_000)                                        # frames the provider failed to deliver are not silence
    rig.say("three")
    assert rig.player.segment == 1
    rig.quiet(400)
    rig.say("four")
    assert rig.player.segment == 2
    onsets = [segment for _, edge, segment in rig.edges if edge is Edge.ONSET]
    assert onsets[0] == 1 and onsets[-1] == 2


def test_a_long_chunk_is_measured_frame_by_frame() -> None:
    rig = Rig()
    pause = bytes(PCM24.bytes_for(400))
    chunk = vox.encode("one", PCM24) + pause + vox.encode("two", PCM24)
    rig.hear_model(chunk, 0.18)
    assert rig.player.segment == 2


def test_provider_segments_follow_generation_ids() -> None:
    rig = Rig(BIDI)
    rig.burst("let me check", "g1")
    rig.idle(3_000)                                        # a tool call in mid-sentence
    rig.burst("that for you", "g1")
    assert rig.player.segment == 1 and rig.player.producing
    assert rig.end("g1") is Edge.OFFSET and not rig.player.producing
    rig.text("Friday", generation="g2")                    # the transcript may come first
    assert rig.player.segment == 2 and not rig.player.producing
    rig.burst("friday", "g2")
    assert rig.player.segment == 2 and rig.player.producing
    rig.burst("late", "g1")
    assert rig.player.segment == 2
    assert [(edge, segment) for _, edge, segment in rig.edges] == [(Edge.ONSET, 1), (Edge.ONSET, 2)]
    assert rig.end("unknown") is None
    rig.idle(3_500)
    assert rig.player.heard(2).text == "Friday"


def test_a_pause_in_the_transcript_ends_a_segment() -> None:
    """The silence itself was never delivered: the audio runs on, and only the transcript times show the pause."""
    rig = Rig()
    rig.say("one two")
    rig.text("one", 0, 300)
    rig.text(" two", 300, 600)
    rig.player.cut("barge_in", rig.now)
    rig.say("old")
    assert rig.player.segment == 1 and not rig.player.speaking
    rig.text(" new", 1_700, 2_000)
    assert rig.player.segment == 2
    rig.say("new")
    assert rig.player.speaking
    rig.quiet(600)
    assert rig.truth == "one two new" and rig.player.heard(2).text == " new"


def test_lagging_transcripts_reach_their_own_segment() -> None:
    rig = Rig()
    rig.say("one two")
    rig.quiet(500)
    rig.say("three")
    assert rig.player.segment == 2
    rig.text("one two", 0, 600)                            # both arrive after the second onset
    rig.text("three", 1_100, 1_400)
    assert rig.player.segment == 2                         # the pause is known already
    rig.quiet(600)
    assert (rig.player.heard(1).text, rig.player.heard(2).text) == ("one two", "three")
    assert rig.player.heard(2).confidence is Confidence.HIGH


def test_on_transcript_returns_the_segment_of_the_piece() -> None:
    """Not always the newest one before the call: the session files the piece under this number."""
    rig = Rig()
    rig.say("one two")
    rig.quiet(500)
    rig.say("three")
    assert rig.player.segment == 2
    assert rig.text("one two", 0, 600) == 1                # it lags its audio
    assert rig.text("three", 1_100, 1_400) == 2
    assert rig.text(" four", 2_500, 2_800) == rig.player.segment == 3              # after a pause in the transcript
    ahead = Rig(DUPLEX)
    ahead.say("one two")
    assert ahead.text("one two") == 1
    ahead.quiet(800)
    assert ahead.text(" three four") == 2                  # no times: the next sentence, ahead of its audio
    ids = Rig(BIDI)
    ids.burst("one", "g1")
    ids.burst("two", "g2")
    assert ids.text("one", generation="g1") == 1 and ids.text("two", generation="g2") == 2


def test_on_transcript_returns_the_newest_segment_for_a_caller() -> None:
    rig = Rig()
    assert rig.player.on_transcript(Transcript("caller", "hello"), rig.now) == 0
    rig.say("one two")
    rig.text("one two", 0, 600)
    before = [(turn.text, turn.unheard) for turn in rig.player.ledger.turns()]
    assert rig.player.audible and rig.player.on_transcript(Transcript("caller", "sorry"), rig.now) == 1
    rig.quiet(600)
    assert not rig.player.audible and rig.player.on_transcript(Transcript("caller", "sorry"), rig.now) == 1
    assert rig.player.segment == 1 and rig.player.heard(1).text == "one two"
    assert "".join(before[0]) == "one two" and len(rig.player.ledger.turns()) == 1


def test_edges_and_flags() -> None:
    rig = Rig()
    assert not (rig.player.producing or rig.player.speaking or rig.player.audible)
    rig.say("hello")
    assert rig.player.producing and rig.player.speaking and rig.player.audible
    rig.quiet(240)
    assert rig.player.producing
    rig.quiet(20)
    assert not rig.player.producing and not rig.player.audible
    assert [edge for _, edge, _ in rig.edges] == [Edge.ONSET, Edge.OFFSET]
    rig.say("again")                                       # the same sentence goes on
    assert rig.edges[-1][1:] == (Edge.ONSET, 1)
    rig.player.cut("x", rig.now)
    assert rig.player.producing and not rig.player.speaking and not rig.player.audible


def test_onset_is_reported_when_it_is_played() -> None:
    rig = Rig()
    rig.quiet(200)
    rig.say("hello there")
    onset, played = rig.edges[0][0], rig.first("played_onset")
    assert played == onset + 100 + 20                      # the reserve, and the first frame itself
    assert [report.played_onset for _, report in rig.reports if report.played_onset] == [1]


# ---- the gate, cuts and the watermark -------------------------------------------------------------------

def test_local_cut_then_late_server_interrupted() -> None:
    """T31, unit form: the new answer is heard in full."""
    rig = Rig(BIDI)
    rig.burst("the old answer goes on", "g1")
    rig.text("the old answer goes on", generation="g1")
    rig.idle(500)
    cut = rig.player.cut("barge_in", rig.now)
    assert cut.segment == 1 and cut.discarded_ms == 1_500 - 480
    rig.burst("and on", "g1")                              # already on its way
    rig.burst("a new", "g2")
    rig.idle(100)
    assert rig.end("g1", "interrupted") is None            # the server's own report comes last
    assert rig.player.gate.stale_through == 1
    rig.burst("answer", "g2")
    rig.end("g2")
    rig.idle(1_500)
    assert rig.truth == "the old a new answer"
    assert rig.player.heard(1).text == "" and rig.player.heard(1).unheard == "the old answer goes on"


def test_an_interrupted_generation_is_fenced() -> None:
    rig = Rig(BIDI)
    rig.burst("one two three", "g1")
    rig.idle(320)
    assert rig.end("g1", "interrupted") is Edge.OFFSET
    assert rig.player.gate.stale_through == 1 and not rig.player.speaking
    rig.idle(1_000)
    assert rig.truth == "one two"                          # what the lead had placed, and nothing from the queue


def test_gate_reopens_only_at_an_onset() -> None:
    rig = Rig()
    rig.say("one two")
    claim, _ = rig.player.close("silence", rig.now, ttl_s=3.0)
    rig.say("three")
    rig.player.release(claim)
    rig.say("four")                                        # the gate is open, but this is mid-sentence
    rig.quiet(400)
    claim, _ = rig.player.close("silence", rig.now, ttl_s=3.0)
    rig.say("five")                                        # an onset under a claim is fenced for good
    rig.player.release(claim)
    rig.say("six")
    rig.quiet(400)
    rig.say("seven")
    rig.quiet(300)
    assert rig.truth == "one two seven"


@pytest.mark.parametrize("row", [DUPLEX, BIDI])
def test_cut_fences_newest_segment_not_playing_one(row: str) -> None:
    rig = Rig(row)
    ids = ("g1", "g2") if row == BIDI else ("", "")
    rig.burst("one two three", ids[0])
    rig.hear_model(bytes(PCM24.bytes_for(400)), 0.0, ids[0]) if row == DUPLEX else None
    rig.burst("four five", ids[1])
    assert rig.player.segment == 2
    rig.idle(600)
    assert rig.player.cut("barge_in", rig.now).segment == 2
    rig.idle(2_000)
    assert rig.truth in ("one", "one two") and rig.player.gate.stale_through == 2


def test_fence_before() -> None:
    rig = Rig(BIDI, lead_ms=120)
    rig.burst("the old answer", "g1")
    rig.end("g1")
    rig.idle(300)
    rig.burst("a new one", "g2")
    assert rig.player.fence_before(2) and not rig.player.fence_before(2)
    assert not rig.player.fence_before(1)
    assert rig.player.audible and rig.player.speaking
    rig.end("g2")
    rig.idle(1_200)
    assert rig.truth == "the a new one"                    # the old audio in the transport went too


def test_fence_before_keeps_new_audio_in_the_transport() -> None:
    rig = Rig(BIDI, lead_ms=120)
    rig.burst("old", "g1")
    rig.end("g1")
    rig.burst("new words", "g2")
    rig.idle(280)                                          # the lead now reaches into the new segment
    rig.player.fence_before(2)
    rig.idle(900)
    assert rig.truth == "old new words"


def test_resume_at_next_dip() -> None:
    rig = Rig()
    rig.say("one two")
    rig.player.resume_at_next_dip()                        # nothing is fenced: no effect
    rig.quiet(100)
    rig.say("three")
    assert rig.player.segment == 1
    rig.player.cut("barge_in", rig.now)
    rig.say("four")
    rig.player.resume_at_next_dip()
    rig.say("five")
    rig.quiet(60)                                          # not yet a dip
    rig.say("six")
    assert rig.player.segment == 1
    rig.quiet(80)
    rig.say("seven")
    assert rig.player.segment == 2 and rig.edges[-1][1:] == (Edge.ONSET, 2)
    rig.quiet(100)                                         # the rule applied once
    rig.say("eight")
    assert rig.player.segment == 2
    rig.quiet(300)
    assert rig.truth == "one two three seven eight"


def test_playhead_epochs_and_late_reports() -> None:
    """T62."""
    rig = Rig(lead_ms=120)
    rig.say("one two three")
    for index, text in enumerate(("one", " two", " three")):
        rig.text(text, index * 300, index * 300 + 300)
    assert rig.player.on_played(rig.transport.play(0)) is None
    cut = rig.player.cut("barge_in", rig.now)
    final = cut.head.cursor
    assert cut.heard.text == "one two" and cut.head.epoch == 0
    rig.quiet(400)
    rig.say("four five")
    assert rig.transport.written > 0                       # writing resumed at once, in the new epoch
    live = rig.player.ledger._played

    late = rig.player.on_played(rig.transport.report_late(final + PCM24.rate * 60 // 1_000))
    assert late is not None and late.segment == 1 and late.heard.ms == cut.heard.ms + 60
    assert late.discarded_ms == cut.discarded_ms - 60
    assert rig.player.on_played(rig.transport.report_late(final)) is None                  # an older report, overtaken
    assert rig.player.on_played(rig.transport.report_late(10 ** 9)) is not None            # clamped to what was written
    assert rig.player.heard(1).ms <= 900
    assert rig.player.ledger._played == live               # the live head never moved

    rig.stalled = True                                     # the playhead stops: at most one lead is placed beyond it
    before = rig.transport.written
    rig.say("six seven")
    assert rig.transport.written - before <= PCM24.rate * 120 // 1_000
    assert rig.player.audible


def test_an_earlier_late_report_takes_words_back() -> None:
    rig = Rig()
    rig.say("one two three")
    rig.text("one", 0, 300)
    rig.text(" two", 300, 600)
    rig.transport.play(0)
    head = rig.transport.play_to(rig.transport.written, confirmed=False, report=False)
    cut = rig.player.cut("x", rig.now)
    assert cut.head.cursor == head.cursor and cut.heard.text == "one two"
    # Confirmed reports went up to 780 ms of audio; an estimate beyond them may be corrected down to there, not below.
    amended = rig.player.on_played(rig.transport.report_late(100))
    assert amended is not None and amended.heard.ms == rig.player.heard(1).ms < cut.heard.ms
    assert amended.discarded_ms > cut.discarded_ms


# ---- playout ---------------------------------------------------------------------------------------------

def test_lead_bounds_transport_backlog() -> None:
    for lead_ms in (20, 60, 160):
        rig = Rig(BIDI, lead_ms=lead_ms)
        rig.burst("one two three four five six", "g1")
        rig.end("g1")
        most = 0
        for _ in range(100):
            rig.step()
            most = max(most, rig.transport.written - rig.player.ledger._played)
        assert most == PCM24.rate * lead_ms // 1_000
        assert rig.truth == "one two three four five six" and rig.total("underrun") == 0
    # The transport is empty when a cut comes, so what is discarded is exactly what was not heard.
    rig = Rig(BIDI, lead_ms=160)
    rig.burst("one two three four", "g1")
    rig.idle(400)
    assert rig.player.cut("x", rig.now).discarded_ms == 1_200 - 380


def test_no_steering_delay_beyond_the_reserve() -> None:
    """I19: nothing armed and no claim: the first frame leaves one reserve after its onset, the rest as they arrive."""
    rig = Rig()
    rig.quiet(200)
    rig.say("one two three")
    wrote = [at for at, report in rig.reports if report.wrote_ms]
    assert wrote[0] == rig.edges[0][0] + 100 and wrote == list(range(wrote[0], wrote[-1] + 20, 20))
    assert rig.total("added_hold_ms") == rig.total("underrun") == 0
    burst = Rig(BIDI)
    burst.burst("one", "g1")
    assert burst.step().wrote_ms == 60                     # BURST output plays as soon as it arrives


def test_reserve_grows_on_underrun_and_shrinks() -> None:
    rig = Rig()

    def reserve() -> int:
        rig.quiet(600)
        rig.say("word")
        onset = [at for at, edge, _ in rig.edges if edge is Edge.ONSET][-1]
        first = next(at for at, report in rig.reports if at >= onset and report.wrote_ms)
        rig.quiet(600)
        return first - onset

    assert reserve() == 100
    rig.say("hole")
    rig.idle(200)                                          # 100 ms more than the reserve covers
    holes = rig.total("underrun")
    rig.say("inside")
    assert rig.total("underrun") == holes + 1
    assert reserve() == 140
    for _ in range(6):
        rig.say("hole")
        rig.idle(400)
        rig.say("again")
        rig.quiet(600)
    assert reserve() == 240                                # reserve_max_ms
    rig.quiet(60_000)
    assert reserve() == 200
    rig.quiet(300_000)
    assert reserve() == 100


def test_a_pause_or_an_end_is_no_underrun() -> None:
    rig = Rig()
    rig.say("one")
    rig.quiet(300)
    rig.say("two")
    rig.idle(3_000)                                        # the model just stops sending
    rig.quiet(500)
    rig.say("three")
    assert rig.total("underrun") == 0


def test_silence_between_segments_does_not_build_up_delay() -> None:
    rig = Rig()
    rig.idle(40)
    for _ in range(20):
        rig.say("word")
        rig.quiet(1_000)
        rig.hear_model(bytes(PCM24.bytes_for(20)), 0.0)    # a clock that runs 2% fast
    onsets = [at for at, edge, _ in rig.edges if edge is Edge.ONSET]
    played = [at for at, report in rig.reports if report.played_onset]
    assert {at - onset for at, onset in zip(played, onsets, strict=True)} == {120}
    assert rig.player.ledger.fates()[Fate.TRIMMED] > 0


def test_ahead_output_keeps_its_own_pauses() -> None:
    """AHEAD: two seconds arrive at once and are played on the model's timeline."""
    rig = Rig(DUPLEX)
    for words, pause in (("one", 200), ("two", 700), ("three", 0)):
        rig.burst(words, "")
        rig.hear_model(bytes(PCM24.bytes_for(pause)), 0.0)
    rig.idle(2_500)
    assert rig.truth == "one two three"
    played = [at for at, report in rig.reports if report.played_onset]
    assert played[1] - played[0] == 300 + 200 + 300 + 700
    assert played[0] in (260, 280)                         # reserve_ms = 250


def test_ahead_output_catches_up_in_silence_only() -> None:
    rig = Rig(DUPLEX)
    rig.say("one two")
    rig.idle(500)                                          # a stall longer than the reserve
    rig.burst("three", "")
    rig.hear_model(bytes(PCM24.bytes_for(380)), 0.0)
    rig.burst("four", "")
    rig.idle(1_500)
    assert rig.truth == "one two three four"
    fates = rig.player.ledger.fates(1)
    assert 0 < fates[Fate.TRIMMED] <= PCM24.rate * 380 // 1_000
    assert fates[Fate.PLAYED] >= 4 * PCM24.rate * 300 // 1_000


def test_player_converts_model_format_to_transport_format() -> None:
    rig = Rig(BIDI, fmt=PCM24, out=MULAW8)
    speech = vox.encode("one two three", PCM24)
    for frame in cut_up(speech, PCM24.bytes_for(20)):
        rig.hear_model(frame, LOUD, "g1")
    rig.end("g1")
    rig.idle(1_200)
    played = rig.transport.played_pcm
    assert len(played) == 7_200 + 12                       # 900 ms of mu-law, and the filter's own 1.5 ms
    assert rms(played, MULAW8) > 0.1
    assert sum(rig.player.ledger.fates().values()) == len(played)                  # counted in the transport's samples
    assert 900 <= rig.player.heard(1).ms <= 902
    straight = Rig(LIVE, fmt=MULAW8)                       # Twilio with GPT-Live: no conversion at all
    straight.say("one two")
    straight.quiet(200)
    assert straight.truth == "one two"


# ---- ducking ---------------------------------------------------------------------------------------------

def test_duck_is_a_ramp_and_reversible() -> None:
    rig = Rig(BIDI, lead_ms=20)
    flat = (10_000).to_bytes(2, "little") * (PCM24.rate // 5)                      # 200 ms
    rig.hear_model(flat, LOUD, "g1")
    rig.idle(40)
    claim = rig.player.duck("barge_in", rig.now)
    rig.idle(40)
    rig.player.release(claim)
    rig.idle(60)
    played = rig.transport.played_pcm
    levels = [int.from_bytes(played[at:at + 2], "little", signed=True) for at in range(0, len(played), 2)]
    steps = [abs(a - b) for a, b in zip(levels, levels[1:], strict=False)]
    assert max(steps) <= 18                                # 20 ms from full level to -15 dB: no click
    assert min(levels) == 1_778 and levels[0] == levels[-1] == 10_000
    fates = rig.player.ledger.fates()
    assert fates[Fate.DUCKED] == 3 * 480 and fates[Fate.FLUSHED] == 0
    assert rig.player.gate.gain_db() == 0.0


def test_duck_applies_while_hold_armed() -> None:
    rig = Rig(hold_ms=200)
    rig.player.arm_hold("monitor")
    rig.player.duck("barge_in", rig.now, ttl_s=9.0)
    rig.say("one two three")
    assert rig.player.hold_armed and rig.player.ledger.fates()[Fate.DUCKED] > 0
    assert rig.player.ledger.fates()[Fate.PLAYED] == 0


# ---- the hold --------------------------------------------------------------------------------------------

def held_call(rig: Rig, words: list[str], *, at: int = 0, lag_ms: int, check_ms: int = 0) -> None:
    """Real-time speech whose transcript comes `lag_ms` after each word, and is passed `check_ms` later."""
    segment, start = rig.player.segment + 1, rig.ms
    frames = rig.frames(" ".join(words))
    chars = 0
    for step in range(len(frames) + (lag_ms + check_ms) // 20 + 30):
        since = rig.ms - start
        for index, word in enumerate(words):
            if since == index * 300 + 300 + lag_ms:
                rig.text(word + " ", at + index * 300, at + index * 300 + 300)
            if since == index * 300 + 300 + lag_ms + check_ms:
                chars += len(word) + 1
                rig.player.pass_text(segment, chars)
        if step < len(frames):
            rig.step(frames[step])
        else:
            rig.quiet(20)


def test_hold_delay_paid_once_and_trimmed_in_silence() -> None:
    rig = Rig(hold_ms=1_100)
    rig.player.arm_hold("m")
    held_call(rig, ["one", "two", "three", "four"], lag_ms=100, check_ms=60)
    wrote = [at for at, report in rig.reports if report.wrote_ms]
    assert rig.truth == "one two three four"
    assert wrote[0] - rig.edges[0][0] == 460               # the first word, its lag and its check
    times = [rig.player.ledger.played_at(1, index) for index in range(4)]
    assert times == [pytest.approx((wrote[0] + 300 * n) / 1_000) for n in (1, 2, 3, 4)]        # never chopped after that
    assert rig.total("added_hold_ms") == 460 - 100         # the reserve is not counted
    assert rig.total("released_unchecked_ms") == 0

    rig.player.disarm_hold("m")
    assert not rig.player.hold_armed
    rig.quiet(1_100)
    reports, onset = len(rig.reports), rig.ms + 20
    rig.say("five six")
    assert next(at for at, report in rig.reports[reports:] if report.wrote_ms) == onset + 100
    assert rig.total("added_hold_ms") == 360


def test_hold_added_delay_is_at_most_hold_ms() -> None:
    rig = Rig(hold_ms=300)
    rig.player.arm_hold("m")
    rig.say("one two three four")                          # no transcript at all
    rig.quiet(800)
    assert rig.first("wrote_ms") == rig.edges[0][0] + 300
    assert rig.total("added_hold_ms") == 200 and rig.truth == "one two three four"


def test_hold_engages_at_an_onset_only() -> None:
    rig = Rig(hold_ms=400)
    rig.say("one")
    rig.player.arm_hold("m")                               # speech that already plays is never delayed
    rig.say("two")
    rig.quiet(500)
    assert rig.total("added_hold_ms") == 0 and rig.truth == "one two"
    rig.player.disarm_hold("m")
    frames = rig.frames("three")
    rig.now += 0.02
    rig.transport.now = rig.now
    assert rig.hear_model(frames[0], LOUD) is Edge.ONSET
    rig.player.arm_hold("m")                               # armed in answer to that onset, in the same step
    rig.player.tick(rig.now)
    for frame in frames[1:]:
        rig.step(frame)
    assert rig.truth == "one two"
    rig.quiet(500)
    assert rig.truth == "one two three"


def test_hold_has_no_deadline() -> None:
    rig = Rig(hold_ms=300)
    rig.player.arm_hold("stage")
    rig.player.arm_hold("monitor")
    rig.quiet(120_000)
    assert rig.player.hold_armed and rig.player.gate.effective() is None
    rig.player.disarm_hold("monitor")
    assert rig.player.hold_armed                           # the other owner still wants it
    onset = rig.ms + 20
    rig.say("one two")
    assert next(at for at, report in rig.reports if report.wrote_ms) == onset + 300


def test_hold_timeout_play_and_drop_are_counted() -> None:
    play = Rig(hold_ms=300, hold_timeout="play")
    play.player.arm_hold("m")
    play.say("one two")
    play.quiet(600)
    assert play.truth == "one two" and play.total("released_unchecked_ms") == 600
    assert play.total("dropped_unchecked_ms") == 0

    drop = Rig(hold_ms=300, hold_timeout="drop")
    drop.player.arm_hold("m")
    for frame in drop.frames("one two three"):
        drop.step(frame)
        if drop.ms == 340:
            claim = drop.player.gate.effective()
            assert claim is not None and (claim.kind, claim.owner) == (ClaimKind.CLOSED, "hold:timeout")
            assert claim.deadline == pytest.approx(claim.opened_at + 3.0)
    drop.quiet(20)
    assert drop.truth == "" and drop.total("dropped_unchecked_ms") == 900
    assert drop.total("released_unchecked_ms") == 0
    drop.quiet(400)
    held_call(drop, ["four"], at=1_320, lag_ms=0)          # the next onset opens the gate, under the hold
    assert drop.player.gate.effective() is None and drop.truth == "four"


def test_checked_speech_is_heard_before_the_rest_is_dropped() -> None:
    rig = Rig(hold_ms=500, hold_timeout="drop")
    rig.player.arm_hold("m")
    for index, frame in enumerate(rig.frames("one two three four")):
        rig.step(frame)
        if index == 15:
            rig.text("one ", 0, 300)
            rig.player.pass_text(1, 4)
    rig.quiet(1_000)
    assert rig.truth == "one" and rig.player.heard(1).text == "one "


@pytest.mark.parametrize("timeout", ["play", "drop"])
def test_hold_on_burst_output_counts_from_the_time_it_is_due(timeout: Any) -> None:
    """Audio far ahead of its transcript is not late: the hold counts from when each frame would have been played."""
    rig = Rig(BIDI, hold_ms=600, hold_timeout=timeout)
    rig.player.arm_hold("m")
    words = ["alpha", "bravo", "charlie", "delta", "foxtrot", "golf", "hotel", "india"]
    rig.burst(" ".join(words), "g1")
    chars = 0
    for step in range(200):
        if step % 15 == 10 and step // 15 < len(words):
            rig.text(words[step // 15] + " ", generation="g1")
            chars += len(words[step // 15]) + 1
            rig.player.pass_text(1, chars)
        if step == 130:
            rig.end("g1")
        rig.step()
    assert rig.truth == " ".join(words) and rig.total("dropped_unchecked_ms") == 0
    assert rig.total("added_hold_ms") <= 600


@pytest.mark.parametrize("lags", [(100,) * 8, (0, 100, 200, 300, 400, 500, 500, 500)])
def test_hold_on_burst_output_is_paid_once(lags: tuple[int, ...]) -> None:
    """The text comes at the pace of speech and ever later. No frame waits again once the reply has begun."""
    rig = Rig(BIDI, hold_ms=1_100, hold_timeout="drop")
    rig.player.arm_hold("m")
    words = ["alpha", "bravo", "charlie", "delta", "foxtrot", "golf", "hotel", "india"]
    rig.burst(" ".join(words), "g1")
    chars = 0
    for step in range(200):
        for index, word in enumerate(words):
            if step * 20 == index * 300 + 300 + lags[index]:
                rig.text(word + " ", generation="g1")
                chars += len(word) + 1
                rig.player.pass_text(1, chars)
        if step == 130:
            rig.end("g1")
        rig.step()
    assert rig.truth == " ".join(words) and rig.total("dropped_unchecked_ms") == rig.total("released_unchecked_ms") == 0
    assert [report.added_hold_ms for _, report in rig.reports if report.added_hold_ms] == [1_100]
    wrote = [at for at, report in rig.reports if report.wrote_ms]
    assert wrote == list(range(wrote[0], wrote[-1] + 20, 20)), "no gap inside the reply"


# ---- clips -----------------------------------------------------------------------------------------------

def test_clip_exclusive_progress_and_confirmed_end() -> None:
    """I22: `clip_done` needs a confirmed report at or past the last sample."""
    rig = Rig(lead_ms=60)
    rig.say("hello you")
    clip = make_clip("this call is recorded")
    claim = rig.player.play_clip(clip, "say:r1", rig.now)
    assert claim.kind is ClaimKind.EXCLUSIVE and claim.deadline == pytest.approx(rig.now + 1.2 + 5.0)
    assert rig.player.gate.stale_through == 1 and rig.player.audible and not rig.player.speaking
    before = rig.truth
    rig.stalled = True
    for _ in range(10):
        rig.step(rig.frames("nonsense")[0])                # the model goes on, unheard
    assert rig.player.ledger.clip_heard(clip.id) == 0.0
    while rig.player.ledger.clip_heard(clip.id) < 1.0:
        rig.now = round(rig.now + 0.02, 6)
        rig.transport.now = rig.now
        rig.transport.play(20, confirmed=False, report=False)                      # interpolated positions
        report = rig.player.tick(rig.now)
        assert report.clip_done is None
    rig.step()
    assert rig.first("clip_done") is None and rig.player.audible
    assert list(rig.transport.epochs[-1].marks.values()) == [PCM24.rate * 1_200 // 1_000]      # on the last frame
    assert rig.player.on_played(rig.transport.play(0)) is None                     # the mark comes back
    assert rig.step().clip_done == clip.id
    assert not rig.player.audible and rig.player.gate.state() == "exclusive"
    assert rig.step().clip_done is None                    # reported once
    rig.stalled = False
    rig.player.release(claim)
    rig.quiet(400)
    rig.say("back again")
    rig.quiet(200)
    assert rig.truth == before + " this call is recorded back again"


def test_an_earlier_playing_proves_nothing_about_the_next_one() -> None:
    """The same clip twice. The second one is stopped before its first frame, then played in full."""
    rig = Rig()
    clip = make_clip("this call is recorded")
    rig.player.play_clip(clip, "a", rig.now)
    rig.idle(1_400)
    assert rig.first("clip_done") is not None
    rig.player.play_clip(clip, "b", rig.now)
    assert rig.step().clip_done is None and rig.player.audible
    rig.player.stop_clip("b", rig.now)
    rig.player.play_clip(clip, "c", rig.now)
    cut = rig.player.stop_clip("c", rig.now)
    assert (cut.heard.text, cut.heard.unheard, rig.player.ledger.clip_heard(clip.id)) == ("", clip.text, 0.0)
    rig.player.play_clip(clip, "d", rig.now)
    begun = rig.now
    while rig.step().clip_done is None:
        assert rig.now < begun + 2.0
    assert rig.now >= begun + 1.2 and rig.player.ledger.clip_heard(clip.id) == 1.0


def test_clip_stalled_at_deadline() -> None:
    rig = Rig()
    clip = make_clip("this call is recorded")
    rig.stalled = True
    rig.player.play_clip(clip, "say:r1", rig.now)
    rig.idle(6_180)
    assert rig.first("clip_stalled") is None and rig.transport.written == PCM24.rate * 60 // 1_000
    assert rig.step().clip_stalled == clip.id
    assert rig.player.gate.state() == "open" and not rig.player.audible
    assert rig.step().clip_stalled is None and rig.first("clip_done") is None
    assert len(rig.transport.epochs) == 3 and rig.transport.written == 0           # what was placed is cleared


def test_stop_clip_reports_the_words_that_were_heard() -> None:
    rig = Rig()
    clip = make_clip("this call is recorded")
    rig.player.play_clip(clip, "say:r1", rig.now)
    rig.idle(700)
    untouched = rig.player.stop_clip("someone else", rig.now)
    assert untouched.discarded_ms == 0 and rig.player.gate.state() == "exclusive"
    cut = rig.player.stop_clip("say:r1", rig.now)
    assert rig.truth == "this call is" and cut.heard.text == "this call"           # rounded down
    assert cut.heard.unheard == "is recorded" and cut.discarded_ms == 1_200 - 680
    assert rig.player.gate.state() == "open" and rig.player.ledger.clip_heard(clip.id) == pytest.approx(680 / 1_200)
    rig.idle(500)
    assert rig.truth == "this call is"


def test_a_clip_ends_with_its_claim_a_cut_or_another_clip() -> None:
    rig = Rig()
    first = rig.player.play_clip(make_clip("alpha bravo"), "a", rig.now)
    rig.idle(200)
    rig.player.play_clip(make_clip("charlie"), "b", rig.now)
    assert first not in rig.player.gate._live.values()
    second = rig.player.play_clip(make_clip("delta"), "b", rig.now)
    rig.idle(100)
    rig.player.release(second)
    rig.idle(500)
    assert rig.truth == "alpha delta" and rig.player.gate.state() == "open"
    rig.player.play_clip(make_clip("echo echo"), "c", rig.now)
    rig.idle(100)
    claim, _ = rig.player.close("silence", rig.now, ttl_s=1.0)
    rig.idle(500)
    assert rig.truth == "alpha delta echo" and rig.player.gate.effective() == claim


def test_clip_is_converted_once_and_checked_first() -> None:
    rig = Rig(out=MULAW8)
    rig.say("hello")
    with pytest.raises(EasyV2VError, match="E404"):
        rig.player.play_clip(Clip("no audio"), "a", rig.now)
    with pytest.raises(EasyV2VError, match="E103"):
        rig.player.play_clip(Clip("odd", bytes(100), AudioFormat("pcm16", 44_100)), "a", rig.now)
    assert rig.player.speaking and rig.player.gate.state() == "open"               # nothing had been stopped
    clip = make_clip("this call is recorded")
    rig.player.play_clip(clip, "a", rig.now)
    rig.idle(1_300)
    assert rig.first("clip_done") and rig.player.ledger.clip_heard(clip.id) == 1.0


def test_caller_speech_lowers_confidence() -> None:
    rig = Rig()
    rig.say("one two")
    rig.text("one two", 0, 600)
    rig.player.on_transcript(Transcript("caller", "sorry"), rig.now)
    assert rig.player.heard().confidence is Confidence.MEDIUM
    assert rig.player.untranscribed_ms() == 0
    rig.say("three")
    assert rig.player.untranscribed_ms() == 300


def test_late_text_of_a_fenced_sentence_is_not_the_resumed_segment() -> None:
    rig = Rig(DUPLEX)
    rig.say("one two three")
    rig.player.cut("barge_in", rig.now)
    rig.player.resume_at_next_dip()
    rig.quiet(100)
    rig.say("four")
    rig.text("one two three")                              # no times on this row: it needs 650 ms at the least
    rig.say("five")
    rig.text("four five")
    rig.quiet(700)
    assert (rig.player.heard(1).text, rig.player.heard(2).text) == ("", "four five")
    assert rig.player.heard(2).confidence is Confidence.LOW                        # an estimate, and marked as one


def test_late_words_of_a_silenced_speech_are_not_credited_to_the_next() -> None:
    """No times, and text 1.2 s behind the sound: what comes before the new speech can have text is the old one's."""
    rig = Rig(DUPLEX)
    old, new = "zero one two three four five".split(), "alpha bravo charlie delta".split()
    start = len(old) * 300 + 600
    due = {(index + 1) * 300 + 1_200: word for index, word in enumerate(old)}
    due |= {start + (index + 1) * 300 + 1_200: word for index, word in enumerate(new)}
    frames = {0: rig.frames(" ".join(old)), start // 20: rig.frames(" ".join(new))}
    pcm = {begin + index: frame for begin, some in frames.items() for index, frame in enumerate(some)}
    for step in range(max(due) // 20 + 1):
        rig.step(pcm.get(step, bytes(PCM24.bytes_for(20))), LOUD if step in pcm else 0.0)
        if rig.ms == 1_200:
            rig.player.cut("silence", rig.now)
        if word := due.get(rig.ms):
            rig.text(f" {word}")
    first, second = rig.player.heard(1), rig.player.heard(2)
    assert (first.text + first.unheard).split() == old and second.text.split() == new
    assert rig.truth.split() == [*old[:4], *new] and first.text.split() == old[:len(first.text.split())]
    assert first.text and second.confidence is not Confidence.HIGH


# ---- found in review -------------------------------------------------------------------------------------

def test_silence_before_an_onset_under_a_claim_does_not_fence_the_segment() -> None:
    """Only an onset that arrives under a claim fences its segment: a generation may open with silence."""
    rig = Rig(BIDI)
    claim, _ = rig.player.close("silence", rig.now, ttl_s=3.0)
    for _ in range(5):
        rig.step(bytes(PCM24.bytes_for(20)), 0.0, "g1")
    assert rig.player.gate.stale_through == 0
    rig.player.release(claim)
    rig.burst("hello there", "g1")
    rig.end("g1")
    rig.idle(1_000)
    assert rig.truth == "hello there"
    fenced = Rig(BIDI)                                     # the onset itself under the claim: fenced for good
    claim, _ = fenced.player.close("silence", fenced.now, ttl_s=3.0)
    fenced.burst("hello", "g1")
    fenced.player.release(claim)
    fenced.burst("there", "g1")
    fenced.idle(1_000)
    assert fenced.truth == "" and fenced.player.gate.stale_through == 1


def test_a_transport_cleared_by_someone_else_does_not_stall_the_player() -> None:
    """The lead rule counts in the transport's current epoch, whoever began it."""
    rig = Rig()
    rig.transport.clear()
    rig.transport.clear()
    rig.say("one two three")
    rig.quiet(300)
    assert rig.truth == "one two three" and rig.player.heard(1).ms >= 900
    rig.say("four five")
    rig.transport.clear()                                  # in mid-sentence, behind the player's back
    rig.say("six")
    rig.quiet(300)
    assert rig.truth.split()[-1] == "six" and rig.player.ledger._written == rig.transport.written
    cut = rig.player.cut("barge_in", rig.now)
    assert cut.head.epoch == len(rig.transport.epochs) - 2


def test_ahead_output_does_not_wait_out_what_was_cut() -> None:
    """AHEAD: after a cut, the next sentence plays one reserve after it arrives, not at its place on the old timeline."""
    rig = Rig(DUPLEX)
    rig.burst("one two three four five six", "")
    rig.hear_model(bytes(PCM24.bytes_for(600)), 0.0)
    rig.burst("seven eight", "")                           # 3 s of audio, all of it here already
    rig.idle(700)
    assert rig.player.cut("barge_in", rig.now).segment == 2
    rig.idle(500)
    rig.hear_model(bytes(PCM24.bytes_for(600)), 0.0)
    arrived = rig.ms
    rig.burst("nine ten", "")
    rig.idle(1_200)
    assert rig.truth == "one two nine ten"
    played = [at for at, report in rig.reports if report.played_onset == 3]
    assert played and played[0] - arrived in (260, 280)    # reserve_ms = 250
    kept = Rig(DUPLEX)                                     # without a cut the pause keeps its length
    kept.burst("one", "")
    kept.hear_model(bytes(PCM24.bytes_for(600)), 0.0)
    kept.burst("two", "")
    kept.idle(1_600)
    onsets = [at for at, report in kept.reports if report.played_onset]
    assert onsets[1] - onsets[0] == 300 + 600


def test_ahead_output_does_not_wait_out_what_fence_before_dropped() -> None:
    rig = Rig(DUPLEX)
    rig.burst("one two three four five six", "")
    rig.hear_model(bytes(PCM24.bytes_for(600)), 0.0)
    rig.burst("seven eight", "")
    rig.idle(400)
    assert rig.player.fence_before(2)
    at = rig.ms
    rig.idle(1_000)
    assert rig.truth == "one seven eight"
    played = [when for when, report in rig.reports if report.played_onset == 2]
    assert played and played[0] - at <= 40


def test_text_ahead_of_its_audio_is_not_heard() -> None:
    """No times and no ids: text that the newest sentence cannot hold, once it has ended, belongs to the next one."""
    rig = Rig(DUPLEX)
    rig.say("one two")
    rig.text("one two")
    rig.quiet(800)
    rig.text(" three four")                                # 550 ms of speech at the least, and nothing of it is here
    assert rig.player.heard(1).text == "one two" and rig.player.segment == 2
    assert rig.player.heard(2).text == "" and rig.player.heard(2).unheard == " three four"
    rig.quiet(600)                                         # the segment that a transcript opened has not begun
    assert not rig.player.ledger._segments[2].ended
    rig.say("three four")
    assert rig.player.segment == 2
    rig.quiet(600)
    assert rig.player.heard(2).text == " three four" and rig.truth == "one two three four"
    late = Rig(DUPLEX)                                     # text that is only late still lands in its own sentence
    late.say("one two three")
    late.quiet(900)
    late.text("one two three")
    assert late.player.segment == 1 and late.player.heard(1).text == "one two three"


def test_a_claim_with_no_time_left_is_no_error() -> None:
    """Control calls never raise in the audio path: such a claim lasts until the next tick."""
    rig = Rig()
    rig.say("one two")
    claim, cut = rig.player.close("silence", rig.now, ttl_s=0.0)
    assert claim.deadline == rig.now and cut.segment == 1 and rig.player.gate.state() == "closed"
    rig.idle(20)
    assert rig.player.gate.state() == "open"
    assert rig.player.duck("barge_in", rig.now, ttl_s=-1.0).deadline == rig.now


@pytest.mark.parametrize("out", [PCM24, MULAW8, AudioFormat("pcm16", 16_000)])
def test_a_long_clip_is_converted_as_it_plays(out: AudioFormat, monkeypatch: pytest.MonkeyPatch) -> None:
    """Converting it in one step would stop the audio of every call on the loop, and delay the cut."""
    clip = make_clip(" ".join(["this call is recorded"] * 20))
    whole = Resampler(clip.format, out)
    expected = whole.feed(clip.pcm) + whole._drain()
    rig = Rig(out=out)
    rig.say("one two")
    fed: list[int] = []
    feed = Resampler.feed

    def counted(self: Resampler, pcm: bytes) -> bytes:
        fed.append(len(pcm))
        return feed(self, pcm)
    monkeypatch.setattr(Resampler, "feed", counted)
    rig.player.play_clip(clip, "say:r1", rig.now)
    assert not fed and len(rig.transport.clears) == 1
    rig.step()
    assert sum(fed) < len(clip.pcm) / 50
    while rig.step().clip_done is None:
        assert rig.now < 60.0
    assert bytes(rig.transport.epochs[-1].pcm) == expected
    assert sum(fed) == len(clip.pcm) and rig.player.ledger.clip_heard(clip.id) == 1.0


def test_a_clip_that_cannot_be_played_stops_nothing() -> None:
    rig = Rig()
    rig.say("one two")
    with pytest.raises(EasyV2VError, match="E404"):
        rig.player.play_clip(Clip("words", b"", PCM24), "say:r1", rig.now)
    with pytest.raises(EasyV2VError, match="E103"):
        rig.player.play_clip(Clip("words", bytes(960), AudioFormat("alaw", 44_100)), "say:r1", rig.now)
    rig.say("three")
    rig.idle(200)
    assert not rig.transport.clears and rig.truth == "one two three"
