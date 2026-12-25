"""Receipts: what each piece of evidence proves, retries, waiting, and receipts made on another thread."""

from __future__ import annotations

import asyncio
import itertools
import json
import threading
from collections.abc import Iterator
from dataclasses import asdict, replace

import pytest

from easyv2v.errors import EasyV2VError
from easyv2v.events import NoteSpoken, Problem
from easyv2v.profiles import BALANCED
from easyv2v.steering import directives as d
from easyv2v.steering.planner import PlanContext, plan
from easyv2v.steering.receipts import (
    Evidence,
    EvidenceKind,
    Receipt,
    ReceiptBook,
    ReceiptRecord,
    ReceiptState,
    derive,
)
from easyv2v.types import Floor
from tests.support import FakeRuntime
from tests.support.build import LIVE, make_clip, make_floor, make_row

pytestmark = pytest.mark.usefixtures("simple_text", "simple_wrappers")

E, S = EvidenceKind, ReceiptState
PROVEN = {S.ENFORCED, S.OBSERVED}
OPEN = {S.HELD, S.SENT, S.ACKED, S.PLAYING}
CLIP = make_clip()


class Desk:
    """A book with a runtime, and one line for each thing that can happen."""
    def __init__(self, name: str = LIVE) -> None:
        self.runtime = FakeRuntime()
        self.book = ReceiptBook(self.runtime)
        self.row = make_row(name)

    def open(self, directive: d.Directive, *, speaker: bool = False) -> Receipt:
        return self.book.open(directive, plan(directive, self.row, BALANCED, PlanContext(has_speaker=speaker)), self.runtime.now)

    def add(self, receipt: Receipt, *kinds: EvidenceKind, text: str = "") -> ReceiptState:
        for kind in kinds:
            found = self.book.record(receipt.id, Evidence(kind, self.runtime.now, text))
        return found


# ---- derive() -----------------------------------------------------------------------------------------
def _cases() -> Iterator[tuple[d.Kind, bool, bool, str, frozenset[EvidenceKind], ReceiptState | None]]:
    kinds = list(EvidenceKind)
    for kind, exact, checked, polarity in itertools.product(
            (d.Kind.TELL, d.Kind.SAY, d.Kind.SILENCE, d.Kind.CORRECT, d.Kind.NOTE), (True, False), (True, False),
            ("must", "must_not")):
        for bits in range(1 << len(kinds)):
            seen = frozenset(one for n, one in enumerate(kinds) if bits >> n & 1)
            yield kind, exact, checked, polarity, seen, None


def _state(kind: d.Kind, exact: bool, checked: bool, polarity: str, seen: frozenset[EvidenceKind],
           closed: ReceiptState | None) -> ReceiptState:
    return derive(kind, exact=exact, has_check=checked, polarity=polarity,
                  evidence=[Evidence(one, 1.0) for one in seen], closed_as=closed)


def test_receipt_soundness_enumeration() -> None:                               # T02
    proving = {S.OBSERVED: {E.MATCH_HEARD}, S.ENFORCED: {E.PLAYED, E.SILENCED}}
    count = 0
    for kind, exact, checked, polarity, seen, _ in _cases():
        if E.SPOKE in seen:
            continue                                        # the next test: it changes nothing
        for closed in (None, S.SUPERSEDED, S.CANCELLED, S.OBSERVED, S.ENFORCED):
            state = _state(kind, exact, checked, polarity, seen, closed)
            count += 1
            if state in PROVEN:
                assert proving[state] & seen, (kind, seen, closed)
                assert E.REJECTED not in seen and E.VIOLATION not in seen
            if state is S.OBSERVED:
                assert checked and polarity == "must"
            if state is S.ENFORCED and kind is not d.Kind.SILENCE:
                assert exact and E.PLAYED in seen           # silencing alone does not prove a correction
            if seen <= {E.WRITTEN, E.ACKED}:
                assert state not in PROVEN                  # an acknowledgement alone never proves
    assert count == 5 * 2 * 2 * 2 * 2 ** (len(EvidenceKind) - 1) * 5


def test_spoke_never_changes_the_state() -> None:
    for kind, exact, checked, polarity, seen, closed in _cases():
        if E.SPOKE in seen:
            assert _state(kind, exact, checked, polarity, seen, closed) is _state(
                kind, exact, checked, polarity, seen - {E.SPOKE}, closed)


def test_derive_enumeration_with_exact_flag() -> None:
    """Every row of the table in 5.5, in its order."""
    def get(*seen: EvidenceKind, kind: d.Kind = d.Kind.TELL, exact: bool = False, checked: bool = True,
            polarity: str = "must", closed: ReceiptState | None = None) -> ReceiptState:
        return _state(kind, exact, checked, polarity, frozenset(seen), closed)

    assert get(E.WRITTEN, E.REJECTED, E.VIOLATION) is S.REFUSED                                       # 1
    assert get(E.WRITTEN, E.VIOLATION, E.WINDOW_CLOSED, polarity="must_not") is S.FAILED              # 2
    assert get(E.SILENCED, kind=d.Kind.SILENCE, checked=False) is S.ENFORCED                          # 3
    assert get(E.SILENCED, kind=d.Kind.CORRECT, exact=True, checked=False) is S.HELD
    assert get(E.SILENCED, E.PLAYED, kind=d.Kind.CORRECT, exact=True, checked=False) is S.ENFORCED    # 4
    assert get(E.PLAYED, kind=d.Kind.SAY, exact=False) is S.HELD
    assert get(E.WRITTEN, E.CHANNEL_GAP, kind=d.Kind.SAY, exact=True, checked=False) is S.INCONCLUSIVE                 # 4a
    assert get(E.CHANNEL_GAP, E.PLAYED, kind=d.Kind.SAY, exact=True, checked=False) is S.ENFORCED
    assert get(E.WRITTEN, E.MATCH_HEARD, closed=S.CANCELLED) is S.OBSERVED                            # 5
    for closed in (S.SUPERSEDED, S.EXPIRED, S.CANCELLED):                                             # 6
        assert get(E.WRITTEN, E.ACKED, closed=closed) is closed
        assert get(E.WRITTEN, E.ACKED, E.WINDOW_CLOSED, closed=closed) is S.FAILED                    # not after the window
    assert get(E.WRITTEN, E.LINK_LOST) is S.LOST and get(E.WRITTEN, E.ACKED, E.LINK_LOST) is S.ACKED                   # 7
    assert get(E.WRITTEN, E.WINDOW_CLOSED, checked=False) is S.DELIVERED                              # 8
    assert get(E.WRITTEN, E.WINDOW_CLOSED, E.CHANNEL_GAP, E.MATCH_UNHEARD) is S.INCONCLUSIVE          # 9
    assert get(E.WRITTEN, E.WINDOW_CLOSED, polarity="must_not") is S.DELIVERED                        # 10
    assert get(E.WRITTEN, E.WINDOW_CLOSED, E.MATCH_UNHEARD) is S.CUT_OFF                              # 11
    assert get(E.WRITTEN, E.WINDOW_CLOSED) is S.FAILED                                                # 12
    assert [get(E.WRITTEN, E.ACKED), get(E.WRITTEN), get()] == [S.ACKED, S.SENT, S.HELD]              # 13
    assert get(E.WRITTEN, exact=True, kind=d.Kind.SAY, checked=False) is S.PLAYING


# ---- the book -----------------------------------------------------------------------------------------
def test_a_tell_from_issue_to_observed() -> None:
    desk = Desk()
    receipt = desk.open(d.Tell("The 3 pm slot is free."))
    desk.book.bind_ops(receipt.id, ["op_1", "op_2"])
    assert desk.book.by_op("op_2") == receipt.id and desk.book.by_op("op_9") is None
    assert (receipt.state, receipt.waiting_for, receipt.why) == (S.HELD, "a safe moment", "")
    desk.book.waiting_for = {receipt.id: "caller talking"}.get
    assert receipt.waiting_for == "caller talking"
    desk.runtime.advance(1.0)
    assert desk.add(receipt, E.WRITTEN) is S.SENT and receipt.waiting_for is None
    desk.runtime.advance(0.5)
    assert desk.add(receipt, E.ACKED) is S.SENT             # the second operation is not acknowledged yet
    assert desk.add(receipt, E.ACKED) is S.ACKED and not receipt.settled
    desk.runtime.advance(2.0)
    assert desk.add(receipt, E.MATCH_HEARD, text="the three pm slot is free") is S.OBSERVED
    assert receipt.proven and not receipt.unknown and "the three pm slot is free" in receipt.why
    assert receipt.timing.held_ms == pytest.approx(1_000) and receipt.timing.steer_latency_ms == pytest.approx(3_500)
    assert desk.book.open_receipts() == ()
    assert desk.add(receipt, E.VIOLATION) is S.OBSERVED and receipt.evidence[-1].kind is E.VIOLATION  # terminal is final


def test_refused_plan_settles_at_once() -> None:
    desk = Desk("gemini/gemini-live-duplex-1")
    receipt = desk.open(d.Tell("x"))
    assert receipt.state is S.REFUSED and receipt.why.startswith("EASYV2V_E403: ") and desk.book.open_receipts() == ()


def test_batched_receipts_share_their_acknowledgement() -> None:
    desk = Desk()
    notes = [desk.open(d.Note(text)) for text in "abc"]
    for note in notes:
        desk.book.bind_ops(note.id, ["op_1"])
        desk.add(note, E.WRITTEN)
    leader = desk.book.by_op("op_1")
    assert leader == notes[0].id
    assert desk.add(desk.book.get(leader), E.ACKED) is S.ACKED
    assert [note.state for note in notes] == [S.ACKED] * 3


def test_a_rejected_directive_is_not_in_force() -> None:
    for connected in (True, False):                         # with and without the store that keeps what is in force
        desk = Desk()
        note = desk.open(d.Guide("Offer no refunds.", lifetime="session"))
        desk.book.in_force = (lambda receipt_id: True) if connected else None
        desk.add(note, E.WRITTEN)
        assert note.in_force
        desk.add(note, E.REJECTED, text="too long")
        assert note.state is S.REFUSED and not note.in_force and not note.withdraw()


def test_retry_keeps_one_receipt() -> None:
    desk = Desk()
    fallback = d.Say(CLIP)
    receipt = desk.open(d.Tell("The slot is free.", retry=1, otherwise=fallback))
    settled: list[Receipt] = []
    receipt.on_settled(settled.append)
    assert desk.add(receipt, E.WRITTEN, E.ACKED, E.WINDOW_CLOSED) is S.FAILED
    assert not receipt.settled and not settled and not desk.runtime.issued      # one try is left
    desk.book.retry(receipt.id, desk.runtime.now)
    assert (receipt.state, receipt.attempts, len(receipt.evidence)) == (S.HELD, 2, 3)
    first_sent = receipt.timing.sent
    desk.runtime.advance(5.0)
    assert desk.add(receipt, E.WRITTEN) is S.SENT           # the evidence of the first attempt no longer decides
    assert receipt.timing.sent == first_sent
    assert desk.add(receipt, E.ACKED, E.MATCH_UNHEARD, E.WINDOW_CLOSED) is S.CUT_OFF
    assert receipt.settled and settled == [receipt] and "cut off" in receipt.why
    assert [one.directive for one in desk.runtime.issued] == [fallback]
    desk.book.retry(receipt.id, desk.runtime.now)
    assert receipt.attempts == 2                            # a settled one stays settled


def test_close_and_withdraw() -> None:
    desk = Desk()
    withdrawn: list[Receipt] = []
    desk.book.on_withdraw = withdrawn.append
    held, sent, told = desk.open(d.Guide("a")), desk.open(d.Guide("b")), desk.open(d.Tell("c"))
    assert held.withdraw() and (held.state, held.why) == (S.CANCELLED, "withdrawn: app") and not held.withdraw()
    desk.add(sent, E.WRITTEN, E.ACKED, E.WINDOW_CLOSED)
    assert sent.state is S.DELIVERED and sent.in_force and sent.unknown
    assert sent.withdraw("changed my mind") and sent.state is S.DELIVERED and not sent.in_force and not sent.withdraw()
    desk.add(told, E.WRITTEN)
    assert not told.in_force and not told.withdraw()        # a tell has no lifetime to end
    assert withdrawn == [held, sent]
    for state in (S.SUPERSEDED, S.EXPIRED, S.CANCELLED, S.REFUSED, S.DELIVERED):
        one = desk.open(d.Note("x"))
        desk.book.close(one.id, state, "because", 1.0)
        assert (one.state, one.why) == (state, "because")
        desk.book.close(one.id, S.CANCELLED, "again", 1.0)
        assert one.state is state
    for state in (*PROVEN, *OPEN):
        with pytest.raises(ValueError):
            desk.book.close(told.id, state, "no", 1.0)


def test_lifetime_from_the_store() -> None:
    desk = Desk()
    guide = desk.open(d.Guide("a"))
    held: set[str] = set()
    desk.book.in_force = held.__contains__
    assert not guide.in_force
    held.add(guide.id)
    assert guide.in_force


def test_spoken_note_is_reported() -> None:
    desk = Desk()
    note = desk.open(d.Note("a=1"))
    assert desk.add(note, E.WRITTEN, E.SPOKE) is S.SENT
    assert [type(event) for event in desk.runtime.emitted(NoteSpoken)] == [NoteSpoken] and note.record().confidence == "low"


def test_on_settled_callback_failure_is_contained() -> None:
    desk = Desk()
    receipt, seen = desk.open(d.Note("a")), list[Receipt]()

    def broken(_: Receipt) -> None:
        raise RuntimeError("the app's bug")

    receipt.on_settled(broken)
    receipt.on_settled(seen.append)
    desk.book.close(receipt.id, S.CANCELLED, "x", 1.0)
    assert seen == [receipt] and desk.runtime.emitted(Problem)
    receipt.on_settled(seen.append)
    assert len(seen) == 2                                   # at once, on a settled receipt


def test_link_loss_outcomes() -> None:
    """The table in 6.9, as far as the receipt book decides it."""
    desk = Desk()
    quiet = make_floor(Floor.QUIET, voice_quiet_s=5.0)
    desk.runtime.set_floor(quiet)
    held, playing, note, once, tell, answer, greeting = (desk.open(one) for one in (
        d.Tell("held"), d.Say(CLIP), d.Note("a"), d.Guide("b", lifetime="once"), d.Tell("c"), d.AnswerLine("d"),
        d.GreetingLine("e")))
    for one in (playing, note, once, tell, answer, greeting):
        desk.add(one, E.WRITTEN)
    desk.runtime.advance(1.0)
    desk.book.on_link_lost(desk.runtime.now)
    assert (held.state, playing.state) == (S.HELD, S.PLAYING)
    assert note.state is S.DELIVERED and "reseeded" in note.why and note.in_force
    assert once.state is S.LOST and greeting.state is S.LOST                    # the greeting is never replayed
    assert (tell.state, tell.attempts) == (answer.state, answer.attempts) == (S.HELD, 2)
    desk.add(tell, E.WRITTEN)
    desk.book.on_link_lost(desk.runtime.now)
    assert tell.state is S.LOST                             # requeued once only
    desk.add(answer, E.WRITTEN)
    desk.runtime.set_floor(replace(quiet, voice_audible=True, voice_quiet_s=0.0))
    spoken = desk.open(d.Tell("f"))
    desk.add(spoken, E.WRITTEN)
    desk.book.on_link_lost(desk.runtime.now)
    assert spoken.state is S.LOST                           # an onset followed: never sent a second time blindly


# ---- waiting ------------------------------------------------------------------------------------------
@pytest.mark.virtual_time
async def test_await_receipt_never_raises() -> None:
    desk = Desk()
    for kinds, wanted in (((E.WRITTEN, E.REJECTED), S.REFUSED), ((E.WRITTEN, E.VIOLATION), S.FAILED),
                          ((E.WRITTEN, E.WINDOW_CLOSED), S.DELIVERED)):
        receipt = desk.open(d.Note("a"))
        waiting = asyncio.ensure_future(_wait(receipt))
        await asyncio.sleep(0)
        desk.add(receipt, *kinds)
        assert await waiting is receipt and receipt.state is wanted and receipt.why
        assert await receipt is receipt                     # and again, once settled
        with pytest.raises(EasyV2VError, match="E409"):
            receipt.raise_if_failed()
    proven = desk.open(d.Say(CLIP))
    desk.add(proven, E.WRITTEN, E.PLAYED)
    (await proven).raise_if_failed()


async def _wait(receipt: Receipt) -> Receipt:
    return await receipt


@pytest.mark.virtual_time
async def test_receipt_totality_every_wait_times_out() -> None:
    desk = Desk()
    receipt = desk.open(d.Tell("x"))
    assert not await receipt.reached(S.SENT, timeout_s=1.0)                     # a bounded wait ends without the state
    waiting = [asyncio.ensure_future(receipt.reached(state, timeout_s=60.0)) for state in (S.SENT, S.ACKED, S.OBSERVED)]
    await asyncio.sleep(0)
    desk.add(receipt, E.WRITTEN)
    await asyncio.sleep(0)
    assert waiting[0].done() and waiting[0].result() and not waiting[1].done()
    desk.add(receipt, E.WINDOW_CLOSED)                      # FAILED, with a retry left: still open
    held = [desk.open(one) for one in (d.Note("a"), d.Guide("b"), d.Tell("c"), d.Say(CLIP), d.StageNote("e"))]
    desk.add(held[3], E.WRITTEN)
    waiters = [asyncio.ensure_future(_wait(one)) for one in (receipt, *held)]
    await asyncio.sleep(0)
    desk.book.settle_all(desk.runtime.now)                  # teardown: nothing may hang, in whatever state it is
    async with asyncio.timeout(1.0):
        ended = await asyncio.gather(*waiters)
        assert [await one for one in waiting] == [True, False, False]
    assert all(one.settled and one.why for one in ended) and desk.book.open_receipts() == ()
    assert {one.state for one in ended[1:]} == {S.CANCELLED} and ended[1].why == "session ended"


def test_receipt_record_roundtrip() -> None:
    desk = Desk()
    for directive, verb, text in ((d.Note("a=1"), "note", "a=1"), (d.Say(CLIP), "say", CLIP.text),
                                  (d.Say("x", exact="checked"), "say", "x"), (d.Silence("policy"), "silence", "policy"),
                                  (d.Correct(clip=CLIP), "correct", CLIP.text), (d.StageNote("s"), "stage", "s"),
                                  (d.AnswerLine("y", task_id="t3"), "answer", "y")):
        receipt = desk.open(directive)
        receipt.forced = True
        desk.runtime.advance(0.25)
        desk.add(receipt, E.WRITTEN)
        record = receipt.record()
        assert (record.id, record.verb, record.text, record.state, record.forced) == (receipt.id, verb, text, receipt.state, True)
        assert record.held_ms == pytest.approx(250) and record.task_id == directive.task_id
        assert record.route == str(receipt.plan.route) and record.basis == receipt.plan.basis
        assert ReceiptRecord(**json.loads(json.dumps(asdict(record)))) == record


# ---- receipts made on another thread ------------------------------------------------------------------
async def test_adopt_receipt_created_off_loop() -> None:
    desk, loop = Desk(), asyncio.get_running_loop()
    made: list[Receipt] = []
    outcome: list[bool] = []

    def tool() -> None:
        directive = d.Tell("x")
        receipt = Receipt("r77", directive, plan(directive, desk.row, BALANCED, PlanContext()), issued=desk.runtime.now)
        made.append(receipt)
        assert receipt.state is S.HELD and receipt.waiting_for
        loop.call_soon_threadsafe(desk.book.adopt, receipt, desk.runtime.now)
        reached = asyncio.run_coroutine_threadsafe(receipt.reached(S.SENT, timeout_s=5.0), loop)
        outcome.append(reached.result(5.0))

    worker = threading.Thread(target=tool)
    worker.start()
    while not made or not desk.book.open_receipts():
        await asyncio.sleep(0.001)
    assert desk.book.get("r77") is made[0]
    desk.book.adopt(made[0], desk.runtime.now)              # once only
    assert len(desk.book.open_receipts()) == 1
    desk.add(made[0], E.WRITTEN)
    while worker.is_alive():
        await asyncio.sleep(0.001)
    assert outcome == [True]


def test_withdrawn_before_it_was_adopted() -> None:
    desk = Desk()
    directive = d.Tell("x")
    receipt = Receipt("r5", directive, plan(directive, desk.row, BALANCED, PlanContext()))
    assert receipt.withdraw("too late")
    desk.book.adopt(receipt, 1.0)
    assert receipt.state is S.CANCELLED and desk.book.open_receipts() == ()


# ---- adversarial ----------------------------------------------------------------------------------------------

def test_late_ack_of_an_earlier_attempt_does_not_count_for_the_retry() -> None:
    for late in (E.ACKED, E.REJECTED):
        desk = Desk()
        tell = desk.open(d.Tell("The slot is free.", retry=1))
        desk.book.bind_ops(tell.id, ["op_1"])
        assert desk.add(tell, E.WRITTEN) is S.SENT
        desk.book.on_link_lost(desk.runtime.now)                                # requeued: nothing was said
        assert (tell.state, tell.attempts) == (S.HELD, 2)
        assert desk.book.by_op("op_1") is None                                  # the old operation is nobody's now
        assert desk.book.record(tell.id, Evidence(late, desk.runtime.now)) is S.HELD, late
        assert tell.state is S.HELD and late not in {item.kind for item in tell.evidence}
        desk.book.bind_ops(tell.id, ["op_2"])
        assert desk.add(tell, E.WRITTEN) is S.SENT
        assert desk.add(tell, E.ACKED) is S.ACKED                               # the new attempt's own ack does count


def test_retry_of_a_batch_leader_leaves_the_others_reachable() -> None:
    desk = Desk()
    tell, note, other = desk.open(d.Tell("The slot is free.", retry=1)), desk.open(d.Note("a")), desk.open(d.Note("b"))
    for one in (tell, note, other):
        desk.book.bind_ops(one.id, ["op_1"])
        desk.add(one, E.WRITTEN)
    assert desk.book.by_op("op_1") == tell.id
    desk.book.retry(tell.id, desk.runtime.now)
    leader = desk.book.by_op("op_1")
    assert leader == note.id                                                    # the ack still finds the notes
    desk.book.record(leader, Evidence(E.ACKED, desk.runtime.now))
    assert (tell.state, note.state, other.state) == (S.HELD, S.ACKED, S.ACKED)
    # a member that retries no longer hears of the shared operation
    desk = Desk()
    note, tell = desk.open(d.Note("a")), desk.open(d.Tell("The slot is free.", retry=1))
    for one in (note, tell):
        desk.book.bind_ops(one.id, ["op_1"])
        desk.add(one, E.WRITTEN)
    desk.book.retry(tell.id, desk.runtime.now)
    desk.book.bind_ops(tell.id, ["op_2"])
    desk.add(tell, E.WRITTEN)
    desk.book.record(note.id, Evidence(E.ACKED, desk.runtime.now))              # op_1's ack
    assert (note.state, tell.state) == (S.ACKED, S.SENT)


def test_evidence_after_the_end_never_reopens_a_receipt() -> None:
    rng_kinds = list(EvidenceKind)
    for directive in (d.Tell("x", retry=0), d.Note("n"), d.Say(CLIP), d.Guide("g")):
        for final in (S.CANCELLED, S.EXPIRED, S.SUPERSEDED):
            desk = Desk()
            receipt = desk.open(directive)
            desk.add(receipt, E.WRITTEN)
            desk.book.close(receipt.id, final, "ended", desk.runtime.now)
            ended = receipt.state
            for kind in rng_kinds:
                desk.book.record(receipt.id, Evidence(kind, desk.runtime.now))
                assert receipt.state is ended, (directive, final, kind)
