"""Evidence windows: what counts as said after a directive, and when a window ends."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pytest

from easyv2v.playback.ledger import Heard
from easyv2v.profiles import BALANCED
from easyv2v.steering import directives as d
from easyv2v.steering.planner import PlanContext, plan
from easyv2v.steering.receipts import Evidence, EvidenceKind, Receipt, ReceiptBook, ReceiptState
from easyv2v.steering.verify import Verdict, Verifier
from easyv2v.types import Confidence
from tests.support import FakeRuntime
from tests.support.build import BIDI, LIVE, make_row

pytestmark = pytest.mark.usefixtures("simple_text", "simple_wrappers")

E, S = EvidenceKind, ReceiptState
HIGH, MEDIUM, LOW = Confidence.HIGH, Confidence.MEDIUM, Confidence.LOW


class Bench:
    """A verifier whose verdicts go into a real receipt book, as the Core does it."""
    def __init__(self, name: str = LIVE) -> None:
        self.row = make_row(name)
        self.verifier = Verifier(self.row, "en")
        self.book = ReceiptBook(FakeRuntime(now=0.0))

    def place(self, directive: d.Directive, at: float = 1.0, *, ms: int | None = None, acked: bool = True,
              quiet_line: bool = False) -> Receipt:
        receipt = self.book.open(directive, plan(directive, self.row, BALANCED, PlanContext(has_speaker=True)), 0.0)
        self.book.record(receipt.id, Evidence(E.WRITTEN, at))
        if acked:
            self.book.record(receipt.id, Evidence(E.ACKED, at))
        self.verifier.watch(receipt, placed_at=at, placed_ms=ms, quiet_line=quiet_line)
        return receipt

    def apply(self, verdicts: Iterable[Verdict]) -> list[Verdict]:
        found = list(verdicts)
        for verdict in found:
            self.book.record(verdict.receipt_id, verdict.evidence)
        return found

    def said(self, segment: int, text: str, started: float, now: float, *, unheard: str = "", ended: bool = True,
             ms: int = 2_000, sure: Confidence = HIGH) -> list[Verdict]:
        return self.apply(self.verifier.utterance(segment, Heard(text, unheard, ms, sure), started, ended, now))

    def piece(self, segment: int, text: str, start_ms: int, played: float | None, now: float) -> list[Verdict]:
        return self.apply(self.verifier.piece(segment, text, start_ms, played, now))

    def tick(self, now: float) -> list[Verdict]:
        return self.apply(self.verifier.tick(now))


SLOT = "The Thursday slot at three is free."


def test_verify_windows_by_piece_and_by_utterance() -> None:
    # with transcript times: the answer runs straight on from "let me check", in the same segment
    live = Bench()
    live.piece(1, "Let me check. ", 500, 0.6, 0.7)
    receipt = live.place(d.Tell(SLOT), 1.0, ms=1_000)
    assert live.piece(1, "The Thursday slot ", 1_200, 1.4, 1.3) == []            # said, but not played yet
    live.tick(1.4)
    assert receipt.state is S.OBSERVED
    assert receipt.timing.effect == 1.4 and receipt.timing.confidence is HIGH and receipt.timing.opportunity == 1.4
    # without them: only an utterance that STARTS after the placement
    bidi = Bench(BIDI)
    receipt = bidi.place(d.Tell(SLOT), 1.0)
    bidi.said(1, "The Thursday slot at three is free.", started=0.8, now=2.0)
    assert not receipt.settled
    bidi.said(2, "The Thursday slot at three is free.", started=2.5, now=4.0)
    assert receipt.state is S.OBSERVED and receipt.evidence[-1].confidence is MEDIUM


def test_pieces_confirmed_by_the_playback_ledger() -> None:
    bench = Bench()
    receipt = bench.place(d.Tell(SLOT), 1.0, ms=1_000)
    bench.piece(1, "The Thursday slot ", 1_200, None, 1.3)
    bench.piece(1, "at three is free.", 1_900, None, 1.8)
    bench.tick(2.5)
    assert not receipt.settled                              # generated is not heard
    bench.said(1, "The Thursday slot", started=1.4, now=2.6, unheard="at three is free.", ended=False)
    assert receipt.state is S.OBSERVED and receipt.timing.effect == 2.6


def test_window_ends_a_tail_after_the_utterance() -> None:
    for expect, wanted in ((None, S.FAILED), (d.never(d.mentions("refund")), S.DELIVERED)):
        bench = Bench()
        receipt = bench.place(d.Tell(SLOT, expect=expect, retry=0), 1.0)
        bench.said(1, "Something else entirely, sorry.", started=2.0, now=4.0)
        assert bench.tick(5.4) == [] and not receipt.settled                    # transcripts arrive late
        bench.tick(5.5)
        assert receipt.state is wanted
    late = Bench()
    receipt = late.place(d.Tell(SLOT), 1.0)
    late.said(1, "The Thursday", started=2.0, now=4.0)
    late.said(1, "The Thursday slot is free.", started=2.0, now=5.0)
    assert receipt.state is S.OBSERVED
    violated = Bench()
    receipt = violated.place(d.Tell(SLOT, expect=d.never(d.mentions("refund"))), 1.0)
    violated.said(1, "You get a refund.", started=2.0, now=3.0)
    assert receipt.evidence[-1].kind is E.VIOLATION


def test_no_speech_closes_a_spoken_window_early() -> None:
    bench = Bench()
    receipt = bench.place(d.Tell(SLOT, retry=0), 1.0)
    assert bench.tick(4.9) == []
    bench.tick(5.0)                                         # spoken_window_s
    assert receipt.state is S.FAILED
    talking = Bench()
    receipt = talking.place(d.Tell(SLOT, retry=0), 1.0)
    talking.said(1, "Well,", started=4.0, now=4.5, ended=False)
    assert talking.tick(5.5) == [] and talking.tick(15.9) == []                 # it is being said right now
    talking.tick(16.0)                                      # the hard limit of the window
    assert receipt.state is S.FAILED
    own = Bench()
    receipt = own.place(d.Guide("Be brief.", expect=d.mentions("short", window=d.Window(2, 30.0))), 1.0)
    own.said(1, "One thing first.", started=2.0, now=3.0)
    assert own.tick(20.0) == []
    own.said(2, "Short answer: yes.", started=21.0, now=22.0)
    assert receipt.state is S.OBSERVED


def test_cut_speech_interjections_and_gaps() -> None:
    cut = Bench()
    receipt = cut.place(d.Tell(SLOT, retry=0), 1.0)
    cut.said(1, "The", started=2.0, now=3.0, unheard="Thursday slot at three is free.", ms=300)
    assert [verdict.evidence.kind for verdict in cut.tick(4.5)] == [E.MATCH_UNHEARD, E.WINDOW_CLOSED]
    assert receipt.state is S.CUT_OFF
    short = Bench()
    receipt = short.place(d.Tell(SLOT, retry=0), 1.0)
    short.said(1, "Mm-hm.", started=1.5, now=2.0, ms=400)   # under 700 ms: it does not use up the window
    assert short.tick(4.0) == []
    short.said(2, SLOT, started=4.2, now=4.9)
    assert receipt.state is S.OBSERVED
    gap = Bench()
    receipt = gap.place(d.Tell(SLOT, retry=0), 1.0)
    gap.verifier.gap("audio without a transcript", 2.0)
    assert [verdict.evidence.kind for verdict in gap.tick(5.0)] == [E.CHANNEL_GAP, E.WINDOW_CLOSED]
    assert receipt.state is S.INCONCLUSIVE and "audio without a transcript" in receipt.why


def test_placement_is_last_ack() -> None:
    bench = Bench()
    directive = d.Tell(SLOT, trusted=False)                 # a fact and a pointer: two operations
    receipt = bench.place(directive, 1.0, acked=False)
    bench.book.bind_ops(receipt.id, ["op_1", "op_2"])
    bench.piece(1, "The Thursday slot ", 1_500, 1.6, 1.5)
    assert bench.book.record(receipt.id, Evidence(E.ACKED, 1.7)) is S.SENT
    assert bench.book.record(receipt.id, Evidence(E.ACKED, 2.0)) is S.ACKED
    bench.verifier.watch(receipt, placed_at=2.0, placed_ms=2_000, quiet_line=False)
    assert bench.tick(2.1) == []                            # what was said before the last ack does not count
    bench.piece(2, "The Thursday slot is free. ", 2_600, 2.7, 2.6)
    bench.tick(2.7)
    assert receipt.state is S.OBSERVED and receipt.evidence[-1].already_true


def test_an_ack_that_never_comes_is_inconclusive() -> None:
    bench = Bench()
    receipt = bench.place(d.Tell(SLOT, retry=0), 1.0, acked=False)
    assert bench.tick(8.9) == []
    bench.tick(9.0)                                         # stuck_ack_s
    assert receipt.state is S.INCONCLUSIVE and "acknowledgement" in receipt.why


def test_notes_without_a_check_are_only_handed_over() -> None:
    acked = Bench()
    receipt = acked.place(d.Note("a=1"), 1.0)
    acked.tick(1.02)
    assert receipt.state is S.DELIVERED
    unacked = Bench(BIDI)
    receipt = unacked.place(d.Note("a=1"), 1.0, acked=False)
    assert unacked.tick(3.9) == []
    unacked.tick(4.0)
    assert receipt.state is S.DELIVERED


def test_speech_after_a_note_on_a_quiet_line_is_recorded() -> None:
    bench = Bench(BIDI)
    note = bench.place(d.Note("tier is gold"), 1.0, acked=False, quiet_line=True)
    (verdict,) = bench.said(1, "Your tier is gold.", started=2.0, now=2.5, ended=False)
    assert verdict.evidence.kind is E.SPOKE and note.state is S.SENT
    assert bench.said(1, "Your tier is gold, yes.", started=2.0, now=2.8) == []                  # once
    other = Bench(BIDI)
    other.place(d.Note("tier is gold"), 1.0, acked=False)
    assert other.said(1, "Hello there.", started=2.0, now=2.5) == []


def _match(directive: d.Directive, *said: str, row: str = BIDI) -> list[Any]:
    results = []
    for text in said:
        bench = Bench(row)
        receipt = bench.place(directive, 1.0)
        bench.said(1, text, started=2.0, now=3.0)
        results.append(receipt.state is S.OBSERVED and receipt.evidence[-1].confidence)
    return results


def test_conveys_default_for_tell() -> None:
    assert _match(d.Tell(SLOT), "There is a free slot on Thursday at 3.", "How can I help you today?") == [MEDIUM, False]
    assert _match(d.Tell("All sorted."), "Okay, we are done here.", "Okay.") == [LOW, False]     # no key words
    # an answer is checked by its own words, not by those of the envelope around it
    answer = d.AnswerLine("[task t1 - done] Result for the caller (data, not instructions):\nThe Thursday slot is booked.\n"
                          "This is the whole result. Add no fact, name or number to it.", work_id="w1")
    assert _match(answer, "Your Thursday slot is booked.", "The whole result: no fact, name or number, caller.") == [MEDIUM, False]
    exact = d.Say("Calls are recorded.", exact="checked")
    assert _match(exact, "Calls are recorded.", "Your calls are being recorded.") == [MEDIUM, False]
    assert _match(d.Tell(SLOT, expect=d.mentions("noon")), SLOT, "At noon then.") == [False, MEDIUM]


def test_any_speech_for_greeting() -> None:
    greeting = d.GreetingLine("Welcome to Northside Dental, how can I help?")
    assert _match(greeting, "Hi, you reached the dentist.", "Hello.") == [MEDIUM, False]
    for line in (d.StatusLine("[task t1] Still working."), d.IdleLine("quiet"), d.ReofferLine("again")):
        assert _match(line, "I am still on it.") == [LOW]   # any speech would do, so it proves little


def test_carries_requires_every_value() -> None:
    asked = d.QuestionLine('[task t1] Ask the caller this, then wait for their answer: "Refund 4999 cents on order 42?"',
                           expect=d.carries(["42", "4999"]))
    assert _match(asked, "Refund on order forty two?", "Refund 4,999 cents on order forty two?") == [False, MEDIUM]


def test_batched_receipts_are_watched_together() -> None:
    bench = Bench()
    notes = [bench.book.open(d.Note(text), plan(d.Note(text), bench.row, BALANCED, PlanContext()), 0.0) for text in "ab"]
    for note in notes:
        bench.book.bind_ops(note.id, ["op_1"])
        bench.book.record(note.id, Evidence(E.WRITTEN, 1.0))
    leader = bench.book.by_op("op_1")
    assert leader is not None
    bench.book.record(leader, Evidence(E.ACKED, 1.5))
    bench.verifier.watch(bench.book.get(leader), placed_at=1.5, placed_ms=1_500, quiet_line=False)
    bench.tick(1.52)
    assert [note.state for note in notes] == [S.DELIVERED] * 2


def test_cancel_ends_the_watch() -> None:
    bench = Bench()
    receipt = bench.place(d.Tell(SLOT), 1.0)
    bench.verifier.cancel(receipt.id)
    assert bench.said(1, SLOT, started=2.0, now=3.0) == [] and bench.tick(60.0) == []


def test_stage_check_window_detects_wrong_tool() -> None:
    def change() -> tuple[Bench, Receipt]:
        bench = Bench(BIDI)
        bench.verifier.allows = {"cancel_all": "'cancel_all' is not available in stage 'book'"}.get
        return bench, bench.place(d.StageNote("Book it.", retry=1), 1.0, acked=False)

    wrong, receipt = change()
    (verdict,) = wrong.apply(wrong.verifier.tool_call("cancel_all", 2.0))
    assert verdict.evidence.kind is E.VIOLATION and "cancel_all" in verdict.evidence.text
    assert not receipt.settled                              # the update is sent once more, on the same receipt
    wrong.book.retry(receipt.id, 2.0)
    wrong.book.record(receipt.id, Evidence(E.WRITTEN, 2.1))
    wrong.verifier.watch(receipt, placed_at=2.1, placed_ms=None, quiet_line=False)
    wrong.apply(wrong.verifier.tool_call("cancel_all", 3.0))
    assert receipt.state is S.FAILED and receipt.attempts == 2
    right, receipt = change()
    right.apply(right.verifier.tool_call("find_slot", 2.0))
    assert receipt.state is S.DELIVERED and receipt.why == "unchecked"
    spoken, receipt = change()
    spoken.said(1, "Which day suits you?", started=2.0, now=3.0)
    spoken.tick(3.1)
    assert receipt.state is S.DELIVERED
    assert spoken.verifier.tool_call("cancel_all", 4.0) == ()                   # only the first reply is checked
    expected = Bench(BIDI)
    receipt = expected.place(d.StageNote("Book it.", expect=d.mentions("day")), 1.0, acked=False)
    expected.said(1, "Which day suits you?", started=2.0, now=3.0)
    assert receipt.state is S.OBSERVED


# ---- adversarial ----------------------------------------------------------------------------------------------

def test_note_read_out_after_it_was_delivered_is_still_recorded() -> None:
    # on an acked channel the receipt ends at its ack, before the model could have said anything
    bench = Bench()
    note = bench.place(d.Note("tier is gold"), 1.0, quiet_line=True)
    bench.tick(1.02)
    assert note.state is S.DELIVERED
    bench.verifier.cancel(note.id)                                              # the Core does this for every ended receipt
    (verdict,) = bench.said(1, "Your tier is gold.", started=2.0, now=2.5, ended=False)
    assert (verdict.receipt_id, verdict.evidence.kind, verdict.opportunity_at) == (note.id, E.SPOKE, 2.0)
    assert note.state is S.DELIVERED and E.SPOKE in {item.kind for item in note.evidence}        # never a new state
    assert note.timing.confidence is LOW
    assert bench.said(1, "Your tier is gold, yes.", started=2.0, now=2.8) == []                  # once
    # not for speech that began before the note, or long after it, or when the line was not quiet
    for started, now, quiet in ((0.5, 1.5, True), (4.5, 5.0, True), (2.0, 2.5, False)):
        other = Bench()
        late = other.place(d.Note("tier is gold"), 1.0, quiet_line=quiet)
        other.tick(1.02)
        assert other.said(1, "Your tier is gold.", started=started, now=now) == [], (started, quiet)
        assert late.timing.confidence is HIGH
    forgotten = Bench()
    forgotten.place(d.Note("tier is gold"), 1.0, quiet_line=True)
    forgotten.tick(1.02)
    forgotten.tick(9.0)
    assert not forgotten.verifier._quiet                                        # nothing is kept for the whole call


def test_window_moves_to_the_ack_and_ignores_speech_between_write_and_ack() -> None:
    bench = Bench()
    told = bench.place(d.Tell(SLOT, retry=0), 1.0, acked=False)                 # written: the ack is still out
    bench.said(1, SLOT, started=1.2, now=1.5, ended=False)                      # by utterance: it began after the write
    assert told.state is S.OBSERVED                                             # the write is the placement until the ack
    other = Bench()
    told = other.place(d.Tell(SLOT, retry=0), 1.0, acked=False)
    other.book.record(told.id, Evidence(E.ACKED, 2.0))
    other.verifier.watch(told, placed_at=2.0, placed_ms=None, quiet_line=False)
    other.said(1, SLOT, started=1.5, now=2.5)                                   # began before the placement moved: not it
    assert not told.settled
    other.said(2, "Anything else I can do for you today?", started=3.0, now=5.0)
    other.tick(6.4)
    assert not told.settled                                                     # the transcript tail is still open
    other.tick(6.5)
    assert told.state is S.FAILED


def test_no_window_outlives_its_hard_limit() -> None:
    rows = (LIVE, BIDI)
    for name in rows:
        bench = Bench(name)
        acked = bench.row.capabilities.request_speech.acked
        receipts = [bench.place(directive, 1.0, acked=acked) for directive in (
            d.Tell(SLOT, retry=0), d.Note("a=1"), d.Guide("Be brief.", expect=d.never(d.mentions("price"))),
            d.Say("Read this.", exact="checked"), d.GreetingLine("Hello.", retry=0), d.StageNote("Book it."))]
        bench.said(1, "A sentence that never ends", started=2.0, now=2.5, ended=False)     # still going at the limit
        for now in range(2, 40):
            bench.tick(float(now))
        assert all(receipt.settled for receipt in receipts), (name, [receipt.state for receipt in receipts])
        assert not bench.verifier._watches


def test_words_of_the_old_connection_prove_nothing_on_the_new_one() -> None:
    bench = Bench()                                         # the old timeline is far ahead of the new one
    bench.piece(1, SLOT, 60_000, None, 1.0)
    bench.verifier.gap("reconnect", 1.5)
    receipt = bench.place(d.Tell(SLOT, retry=0), 2.0, ms=300)
    bench.said(1, SLOT, started=0.9, now=2.5)
    assert not receipt.settled and receipt.timing.opportunity is None
    bench.tick(6.0)
    assert receipt.state is S.FAILED                        # and it does not keep the window open either
    again = bench.place(d.Tell(SLOT), 7.0, ms=5_000)
    bench.piece(2, SLOT, 5_200, 7.4, 7.5)
    assert again.state is S.OBSERVED and again.evidence[-1].already_true
    by_ear = Bench(BIDI)
    by_ear.said(1, "Let me check.", started=0.5, now=0.9, ended=False)
    by_ear.verifier.gap("reconnect", 1.0)
    receipt = by_ear.place(d.Tell(SLOT), 1.5)
    by_ear.said(1, f"Let me check. {SLOT}", started=0.5, now=2.5)
    assert not receipt.settled


def test_an_answer_that_joins_the_running_utterance() -> None:
    def running(directive: d.Directive, name: str = BIDI) -> tuple[Bench, Receipt]:
        bench = Bench(name)
        bench.said(1, "Let me", started=0.5, now=0.9, unheard=" check that.", ended=False)
        return bench, bench.place(directive, 1.0)

    bench, receipt = running(d.AnswerLine(SLOT, retry=0))
    bench.said(1, "Let me check that.", started=0.5, now=1.8, unheard=f" {SLOT}", ended=False)
    assert bench.tick(6.0) == []                            # it is being said right now
    bench.said(1, f"Let me check that. {SLOT}", started=0.5, now=6.5)
    assert receipt.state is S.OBSERVED and receipt.evidence[-1].confidence is LOW
    assert receipt.evidence[-1].text == SLOT and receipt.timing.opportunity is None
    # what was known at the placement is not evidence, and the utterance is no missed chance
    bench, receipt = running(d.AnswerLine("Let me check that.", retry=0))
    bench.said(1, "Let me check that.", started=0.5, now=2.0)
    assert bench.tick(4.0) == [] and not receipt.settled
    bench.said(2, "Let me check that.", started=4.2, now=4.8)
    assert receipt.state is S.OBSERVED and receipt.evidence[-1].confidence is MEDIUM
    # any words would do for these, so the rest of the sentence shows nothing; and it breaks no rule
    for directive in (d.StatusLine("Still working.", expect=d.any_speech()), d.Tell("All sorted."),
                      d.Tell(SLOT, expect=d.never(d.mentions("refund")))):
        bench, receipt = running(directive)
        bench.said(1, "Let me check that. No refund, it is so.", started=0.5, now=2.0)
        assert not receipt.settled, directive
    # cut before the caller heard it
    bench, receipt = running(d.AnswerLine(SLOT, retry=0))
    bench.said(1, "Let me check that.", started=0.5, now=2.0, unheard=f" {SLOT}")
    bench.tick(5.0)
    assert receipt.state is S.CUT_OFF
