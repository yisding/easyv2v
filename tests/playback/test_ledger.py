from __future__ import annotations

from typing import Any

import pytest

from easyv2v.models.protocol import Transcript
from easyv2v.playback.ledger import Fate, PlaybackLedger
from easyv2v.transports.protocol import Playhead, Precision
from easyv2v.types import Confidence
from tests.support import make_row
from tests.support.build import BIDI, DUPLEX, LIVE

RATE = 1_000                                               # one sample is one millisecond: positions read as times


def ledger(row: str = LIVE, **capabilities: Any) -> PlaybackLedger:
    shipped = make_row(row, capabilities=capabilities)
    book = PlaybackLedger(shipped.capabilities, shipped.behaviour)
    book._count_at(RATE)
    return book


def head(cursor: int, at: float = 0.0, epoch: int = 0, *, confirmed: bool = True,
         precision: Precision = "device") -> Playhead:
    return Playhead(cursor, at, precision, epoch, confirmed)


def piece(text: str, start: int | None = None, end: int | None = None, **fields: Any) -> Transcript:
    return Transcript("assistant", text, start, end, **fields)


def speak(book: PlaybackLedger, segment: int, ms: int, cursor: int) -> None:
    """Voice that is received and written."""
    book.received(segment, ms, True)
    book.written(segment, ms, cursor, Fate.PLAYED)


def test_heard_text_rounds_down_and_reanchors_on_gap() -> None:
    book = ledger()
    speak(book, 1, 900, 900)
    for text, start, end in (("We", 5_000, 5_300), (" open", 5_300, 5_600), (" at nine", 5_600, 5_900)):
        book.transcript(1, piece(text, start, end), 4_800)
    book.advance(head(599, 1.0))
    heard = book.heard(1)
    assert (heard.text, heard.unheard, heard.ms) == ("We", " open at nine", 599)   # 1 ms short of "open"
    book.advance(head(600, 1.1))
    assert book.heard(1).text == "We open" and book.heard(1).confidence is Confidence.HIGH

    # A steady offset (200 ms here) is no gap. When the provider's clock has run ahead by 700 ms, frames were lost.
    speak(book, 2, 300, 1_200)
    book.transcript(2, piece("Yes.", 7_350, 7_650), 7_000)
    book.advance(head(1_200, 2.0))
    assert book.heard(2).text == "Yes." and book.heard(2).confidence is Confidence.HIGH
    speak(book, 3, 600, 1_800)
    book.transcript(3, piece("And", 10_000, 10_300), 8_950)
    book.transcript(3, piece(" more.", 10_300, 10_600), 8_950)
    book.advance(head(1_500, 3.0))
    assert (book.heard(3).text, book.heard(3).unheard) == ("And", " more.")        # anchored on its own first piece
    assert book.heard(3).confidence is Confidence.LOW
    speak(book, 4, 300, 2_100)
    book.transcript(4, piece("Then.", 12_050, 12_350), 11_000)
    assert book.heard(4).confidence is Confidence.HIGH                             # the new offset holds


def test_a_new_provider_timeline_is_not_a_gap() -> None:
    book = ledger()
    speak(book, 1, 300, 300)
    book.transcript(1, piece("Hello.", 60_000, 60_300), 60_000)
    speak(book, 2, 300, 600)
    book.transcript(2, piece("Again.", 100, 400), 70_000)                          # the times began again
    book.advance(head(600))
    assert book.heard(2).text == "Again." and book.heard(2).confidence is Confidence.HIGH


def test_text_without_times_maps_in_proportion() -> None:
    book = ledger(BIDI)
    speak(book, 1, 1_200, 1_200)
    book.transcript(1, piece("We open "), 0)
    book.transcript(1, piece("at nine."), 0)
    book._end(1)
    book.advance(head(599))
    assert book.heard(1).text == ""
    book.advance(head(600))
    assert (book.heard(1).text, book.heard(1).unheard) == ("We open ", "at nine.")
    assert book.heard(1).confidence is Confidence.MEDIUM                           # nothing anchors it
    book.advance(head(1_200))
    assert book.heard(1).text == "We open at nine."
    # By words or by characters, whichever says "later".
    speak(book, 2, 900, 2_100)
    for text in ("a ", "b ", "extraordinarily"):
        book.transcript(2, piece(text), 0)
    book._end(2)
    book.advance(head(1_200 + 299))
    assert book.heard(2).text == ""


def test_confidence_rules() -> None:
    book = ledger()
    speak(book, 1, 400, 400)
    assert book.heard(1).confidence is Confidence.LOW                              # audio without a transcript
    book.transcript(1, piece("Hello", 0, 400), 0)
    assert book.heard(1).confidence is Confidence.HIGH
    book.transcript(1, Transcript("caller", "wait"), 0)
    assert book.heard(1).confidence is Confidence.MEDIUM
    book.received(2, 400, True)
    book.written(2, 400, 800, Fate.DUCKED)                                         # ducked because the caller spoke
    book.transcript(2, piece("there", 400, 800), 400)
    assert book.heard(2).confidence is Confidence.MEDIUM
    book.advance(head(800, precision="clock"))
    assert book.heard(2).confidence is Confidence.LOW
    assert book.heard(99).text == "" and book.heard(99).ms == 0


def test_interim_text_is_replaced() -> None:
    book = ledger(BIDI)
    speak(book, 1, 900, 900)
    book.transcript(1, piece("We "), 0)
    book.transcript(1, piece("oven at", replace_tail=True), 0)
    book.transcript(1, piece("open at", replace_tail=True), 0)
    assert book.heard(1).unheard == "We open at"
    book.transcript(1, piece("open at nine."), 0)
    assert book.heard(1).unheard == "We open at nine."


def test_played_never_exceeds_written() -> None:
    """I3 on the ledger: a report past the end is clamped, one that goes back is ignored."""
    book = ledger()
    speak(book, 1, 500, 500)
    book.advance(head(9_999, 1.0))
    assert book.heard(1).ms == 500 and book._played == book._written == 500
    book.advance(head(100, 1.1))
    book.advance(head(400, 1.2, epoch=7))
    assert book.heard(1).ms == 500


def test_cut_then_late_report_amends_only_that_epoch() -> None:
    """I21."""
    book = ledger()
    speak(book, 1, 900, 900)
    for text, start, end in (("one", 0, 300), (" two", 300, 600), (" three", 600, 900)):
        book.transcript(1, piece(text, start, end), 0)
    book.advance(head(350, 1.0))
    cut = book.cut(head(620, 1.1))
    assert (cut.text, cut.unheard) == ("one two", " three")
    speak(book, 2, 300, 300)
    book.transcript(2, piece("four", 1_500, 1_800), 1_500)
    book.advance(head(120, 1.3, epoch=1))

    assert book.amend(head(640, 1.4)) is not None                                  # 20 ms more were played: `ms` moved
    assert book.amend(head(640, 1.4)) is None                                      # nothing new
    assert book.amend(head(500, 1.5)) is None                                      # never below a confirmed report

    book = ledger()
    speak(book, 1, 900, 900)
    for text, start, end in (("one", 0, 300), (" two", 300, 600), (" three", 600, 900)):
        book.transcript(1, piece(text, start, end), 0)
    book.advance(head(350, 1.0))
    book.cut(head(620, 1.1))
    speak(book, 2, 300, 300)
    book.advance(head(120, 1.3, epoch=1))
    earlier = book.amend(head(100, 1.4))
    assert earlier is not None and (earlier.text, earlier.ms) == ("one", 350)
    later = book.amend(head(5_000, 1.5))
    assert later is not None and (later.text, later.ms) == ("one two three", 900)  # clamped to what was written
    assert book.amend(head(10, 1.6, epoch=4)) is None
    assert book._played == 120 and book.heard(2).ms == 120                         # the live head never moved


def test_a_late_report_may_move_an_older_segment_of_the_epoch() -> None:
    book = ledger(BIDI)
    speak(book, 1, 600, 600)
    book.transcript(1, piece("one two"), 0)
    book._end(1)
    book.received(2, 600, True)
    book.transcript(2, piece("three four"), 0)
    book.dropped(2, 600, Fate.FLUSHED)
    assert book.cut(head(580)).unheard == "three four"                             # the newest segment
    amended = book.amend(head(600))
    assert amended is not None and amended.text == "one two" and book._amended == 1


def test_clip_progress_and_confirmation() -> None:
    book = ledger()
    book.clip_written("c1", 400, 400, 1_000)
    book.advance(head(400, 0.4))
    assert book.clip_heard("c1") == 0.4 and not book.clip_confirmed("c1")          # confirmed, but not yet at its end
    book.clip_written("c1", 600, 1_000, 1_000)
    book.advance(head(1_000, 1.0, confirmed=False))
    assert book.clip_heard("c1") == 1.0 and not book.clip_confirmed("c1")          # I22: interpolation proves nothing
    book.advance(head(1_000, 1.1))
    assert book.clip_confirmed("c1")
    book.cut(head(1_000, 1.2))
    book.clip_written("c1", 500, 500, 1_000)                                       # played again
    book.advance(head(500, 1.7, epoch=1))
    assert book.clip_heard("c1") == 0.5 and not book.clip_confirmed("c1")
    assert book.clip_heard("other") == 0.0 and not book.clip_confirmed("other")


def test_the_estimate_of_a_clear_confirms_nothing() -> None:
    book = ledger()
    book.clip_written("c1", 500, 500, 500)
    book.cut(head(500, 1.0))
    assert not book.clip_confirmed("c1")
    book.amend(head(500, 1.1))                                                     # the page's own late report does
    assert book.clip_confirmed("c1")


def test_played_at_and_turns() -> None:
    book = ledger()
    speak(book, 1, 600, 600)
    book.transcript(1, piece("one", 0, 300), 0)
    book.transcript(1, piece(" two", 300, 600), 0)
    assert book.played_at(1, 0) is None
    for ms in range(20, 601, 20):
        book.advance(head(ms, 10.0 + ms / 1_000))
    assert book.played_at(1, 0) == pytest.approx(10.3) and book.played_at(1, 1) == pytest.approx(10.6)
    assert book.played_at(1, 2) is None and book.played_at(5, 0) is None
    assert book.turns()[0].ended_at is None
    book._end(1)
    speak(book, 2, 600, 1_200)                                                     # 5 s later, in the same epoch
    book.transcript(2, piece("three", 5_000, 5_300), 5_000)
    book.transcript(2, piece(" four", 5_300, 5_600), 5_000)
    book.advance(head(900, 15.3))
    book.advance(head(960, 15.36))
    book.cut(head(980, 15.38))
    book._begin_clip("c1", "Recorded line.", 400)
    book.clip_written("c1", 400, 400, 400)
    book.advance(head(400, 16.0, epoch=1))
    first, second, clip = book.turns()
    assert (first.who, first.text, first.interrupted, first.settled) == ("assistant", "one two", False, True)
    assert first.started_at == pytest.approx(10.0) and first.ended_at == pytest.approx(10.6)
    assert (second.text, second.unheard, second.interrupted) == ("three", " four", True)
    assert second.started_at == pytest.approx(15.0) and second.ended_at == pytest.approx(15.38)
    assert not second.settled                                                      # its last words may still arrive
    assert (clip.who, clip.text, clip.ended_at) == ("app", "Recorded line.", 16.0)
    assert clip.started_at == pytest.approx(15.6)


def test_untranscribed_measure_realtime_vs_burst() -> None:
    live = ledger(LIVE)
    live.received(1, 2_000, True)
    assert live.untranscribed_ms(1) == 2_000                                       # of what was received
    assert live.untranscribed_ms(1, played_only=True) == 0
    live.transcript(1, piece("Well, let me see.", 0, 1_200), 0)
    assert live.untranscribed_ms(1) == 800
    live.received(1, 500, False)
    assert live.untranscribed_ms(1) == 800                                         # silence needs no transcript

    ahead = ledger(DUPLEX)
    ahead.received(1, 1_000, True)
    ahead.transcript(1, piece("Well, "), 0)
    ahead.received(1, 700, True)
    assert ahead.untranscribed_ms(1) == 700

    burst = ledger(BIDI)
    speak(burst, 1, 9_000, 9_000)                                                  # nine seconds arrive at once
    assert burst.untranscribed_ms(1) == 0                                          # none of it has been played
    burst.advance(head(3_000))
    assert burst.untranscribed_ms(1) == 3_000
    burst.transcript(1, piece("one two three four five six seven eight nine ten "), 0)
    assert burst.untranscribed_ms(1) == 0
    burst._end(1)
    assert burst.untranscribed_ms(1) == 9_000 - 4_900                              # the whole; 100 ms a character
    assert burst.untranscribed_ms(1, played_only=True) == 0
    assert burst.untranscribed_ms(42) == 0


def test_fates_after_a_cut() -> None:
    book = ledger()
    speak(book, 1, 500, 500)
    book.dropped(1, 0, Fate.TRIMMED)
    book.received(1, 100, True)
    book.dropped(1, 100, Fate.FLUSHED)
    book.cut(head(420))
    assert {fate: count for fate, count in book.fates().items() if count} == {Fate.PLAYED: 420, Fate.FLUSHED: 180}
    assert sum(book.fates(2).values()) == 0


def test_doubtful_text_without_times_is_held_to_what_the_voice_can_say() -> None:
    """A segment whose text may hold words of the sentence before it: no more words than 250 ms each allow."""
    book = ledger(DUPLEX)
    speak(book, 1, 600, 600)
    for word in ("one ", "two ", "three ", "four "):
        book.transcript(1, piece(word), 0)
    book._end(1)
    book.advance(head(600))
    assert book.heard(1).text == "one two three four "     # its own text, heard to its end
    book._doubt(1)
    heard = book.heard(1)
    assert (heard.text, heard.unheard, heard.confidence) == ("one two ", "three four ", Confidence.LOW)
    assert book._overfull(1, "five ") and not ledger(DUPLEX)._overfull(1, "")


def test_where_the_words_end_is_worked_out_only_when_something_new_arrived(monkeypatch: pytest.MonkeyPatch) -> None:
    """On rows without transcript times. It was worked out anew in every tick of a long answer."""
    book = ledger(BIDI)
    found: list[int] = []
    find = PlaybackLedger._find_ends

    def counted(self: PlaybackLedger, seg: Any) -> list[int]:
        found.append(len(seg.pieces))
        return find(self, seg)
    monkeypatch.setattr(PlaybackLedger, "_find_ends", counted)
    for word in range(100):                                                    # 240 ms of voice and 60 ms of pause a word
        book.received(1, 240, True)
        book.received(1, 60, False)
        book.transcript(1, piece(f" w{word}"), 0)
    book._end(1)
    book.written(1, 30_000, 30_000, Fate.PLAYED)
    said = []
    for cursor in range(0, 30_020, 20):
        book.advance(head(cursor, cursor / 1000))
        said.append(book.heard(1).text)
    assert len(found) == 1 and said[-1].endswith("w99") and said[len(said) // 2].endswith(("w48", "w49"))
    assert all(later.startswith(earlier) for earlier, later in zip(said, said[1:], strict=False))
    book.transcript(1, piece(" more"), 0)
    assert book.heard(1).text != said[-1]                                      # a late word is placed again


def test_the_time_of_a_sample_is_found_in_the_right_stretch() -> None:
    """Playback that stalled twice: each stretch has a start and an end of its own."""
    book = ledger()
    epoch = book._epochs[0]
    epoch.steady[:] = [(0, 1.0, 100, 1.1), (100, 2.0, 300, 2.2), (350, 3.0, 400, 3.05)]
    assert [round(book._began(epoch, cursor, 9.0), 3) for cursor in (0, 50, 99, 100, 299, 300, 399, 400)] == [
        1.0, 1.05, 1.099, 2.0, 2.199, 3.0, 3.049, 9.0]
    assert [round(book._played_time(epoch, cursor, 9.0), 3) for cursor in (0, 100, 101, 300, 320, 400, 500)] == [
        1.0, 1.1, 2.001, 2.2, 3.05, 3.05, 3.05]
