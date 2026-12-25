"""Questions to the caller: what counts as asked, and what counts as a yes."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from easyv2v.brains.protocol import Question, Reply
from easyv2v.bridge.approvals import Approvals
from easyv2v.bridge.ledger import TaskLedger
from easyv2v.events import QuestionAnswered, QuestionAsked, TaskChanged
from easyv2v.profiles import BridgePolicy
from easyv2v.steering.directives import QuestionLine, Say
from easyv2v.steering.receipts import ReceiptState
from easyv2v.types import TaskRecord, TaskStatus
from tests.support.build import BIDI, LIVE, make_clip, make_row
from tests.support.runtime import FakeReceipt, FakeRuntime

pytestmark = pytest.mark.usefixtures("stand_ins")
ASK = Question("Shall I refund 50 dollars?")


class Setup:
    def __init__(self, row: str = LIVE, **policy: Any) -> None:
        self.runtime = FakeRuntime(on_input=self._input)
        self.ledger = TaskLedger("c1")
        self.ledger.open("refund me", origin="handoff", provider_id="w1", stage_rev=0)
        self.ledger.set_status("t1", TaskStatus.RUNNING)
        self.approvals = Approvals(self.ledger, make_row(row), BridgePolicy(**policy), "en", self.runtime)
        self.receipts = 0

    def _input(self, item: Any) -> None:
        self.approvals.on_timer(item.name, self.runtime.now)

    async def ask(self, question: Question = ASK, values: tuple[str, ...] = ("50 dollars",),
                  task_id: str = "t1") -> asyncio.Task[Reply]:
        asked = asyncio.ensure_future(self.approvals.ask(task_id, question, values=values))
        await asyncio.sleep(0)
        return asked

    @property
    def receipt(self) -> FakeReceipt:
        return self.runtime.issued[-1]

    def heard(self, at: float | None = None) -> None:
        """The question was played and its values were in the transcript."""
        receipt = self.receipt.move(ReceiptState.OBSERVED)
        self.approvals.on_receipt(receipt, self.runtime.now if at is None else at, self.runtime.now)

    def not_heard(self, state: ReceiptState = ReceiptState.FAILED) -> None:
        self.approvals.on_receipt(self.receipt.move(state), None, self.runtime.now)

    def says(self, text: str, *, after: float = 1.0, lasting: float = 0.5, quiet: float = 0.0) -> bool:
        """The caller speaks: the utterance ends `quiet` seconds after the last voice in their audio."""
        self.runtime.advance(after)
        began = self.runtime.now
        taken = self.approvals.on_caller_words(text, began, began)
        self.runtime.advance(lasting + quiet)
        self.runtime.set_floor(self.runtime.floor(), caller_quiet_s=quiet)
        return self.approvals.on_utterance_end(text, began, self.runtime.now) and taken


CASES = [
    ("yes", "yes"), ("yes please go ahead", "yes"), ("no", "no"), ("no thanks", "no"), ("stop", "no"),
    ("yes, but Thursday", "unclear"), ("what?", "unclear"), ("yes, how much was it again?", "unclear"),
    ("make it Thursday", "unclear"),
]


async def test_question_flow_cases() -> None:
    for text, expected in CASES:
        s = Setup()
        asked = await s.ask(Question(ASK.text, clarify=0))
        s.heard()
        assert s.says(text), "the words belong to the question"
        assert await asked == Reply(expected, text), text      # type: ignore[arg-type]
        assert s.runtime.emitted(QuestionAnswered)[-1].kind == expected

    # an unclear reply is asked about again, `clarify` times
    s = Setup()
    asked = await s.ask()
    s.heard()
    s.says("hmm Thursday")
    assert len(s.runtime.issued) == 2 and not asked.done()
    s.heard()
    s.says("yes")
    assert (await asked).approved
    assert len(s.runtime.emitted(QuestionAsked)) == 1

    # silence for the whole window
    s = Setup()
    asked = await s.ask()
    s.heard()
    s.runtime.advance(19.9)
    assert not asked.done()
    s.runtime.advance(0.2)
    assert await asked == Reply("timeout")

    # a hang-up
    s = Setup()
    asked = await s.ask()
    s.approvals.close_all("closed", s.runtime.now)
    assert await asked == Reply("closed")

    # the fast yes: 200 ms after the last word, before the transcript of the question has arrived
    s = Setup()
    asked = await s.ask()
    s.runtime.advance(2.0)
    played = s.runtime.now
    s.says("yes", after=0.2)
    assert not asked.done()
    s.heard(at=played)
    assert (await asked).approved

    # the voice left the amount out: asked once more, then denied, whatever the caller said
    s = Setup()
    asked = await s.ask()
    s.says("yes")
    s.not_heard()
    assert len(s.runtime.issued) == 2 and not asked.done()
    s.says("yes")
    s.not_heard()
    assert await asked == Reply("timeout")


async def test_the_question_carries_every_value() -> None:
    s = Setup()
    asked = await s.ask(values=("50 dollars", "Friday"))
    line = s.receipt.directive
    assert isinstance(line, QuestionLine)
    assert str(ASK.text) in line.text and line.task_id == "t1" and line.expect is not None
    assert (line.task_rev, line.work_id) == (1, "w1")
    assert s.ledger.get("t1").status is TaskStatus.ASKING
    assert s.ledger.get("t1").asking == s.approvals.open_question == ASK.text
    s.approvals.close_all("closed", s.runtime.now)
    await asked
    assert s.ledger.get("t1").status is TaskStatus.RUNNING
    assert [event.task.status for event in s.runtime.emitted(TaskChanged)] == [TaskStatus.ASKING, TaskStatus.RUNNING]


async def test_an_open_function_call_is_not_used_for_the_question() -> None:
    s = Setup(BIDI)
    asked = await s.ask()
    assert s.receipt.directive.work_id is None
    asked.cancel()


async def test_reply_before_question_played_does_not_count() -> None:
    s = Setup()
    asked = await s.ask()
    s.says("yes")                                          # before the question was heard
    s.runtime.advance(1.0)
    s.heard()
    assert not asked.done()
    # the transcript claims a later start, but the caller's own audio was silent by then: the voice's "yes please"
    s.runtime.advance(1.0)
    s.runtime.set_floor(s.runtime.floor(), caller_quiet_s=10.0)
    s.approvals.on_utterance_end("yes please", s.runtime.now - 0.2, s.runtime.now)
    assert not asked.done()
    s.says("yes")
    assert (await asked).approved


async def test_question_superseded_by_revision_and_stage() -> None:
    # newer words
    s = Setup()
    asked = await s.ask()
    s.ledger.revise("t1", "make it Thursday")
    s.approvals.close_all("superseded", s.runtime.now)
    assert await asked == Reply("superseded")
    assert s.receipt.state is ReceiptState.CANCELLED       # it was still held, so it is never spoken
    assert s.ledger.get("t1").revision == 2 and s.ledger.get("t1").status is TaskStatus.RUNNING

    # the delivery engine dropped it, for instance because the stage moved
    s = Setup()
    asked = await s.ask()
    s.not_heard(ReceiptState.SUPERSEDED)
    assert await asked == Reply("superseded")

    # it waited behind another question while its task was revised
    s = Setup()
    first, second = await s.ask(), await s.ask(Question("And the bag?"), ())
    s.ledger.revise("t1", "neither")
    s.not_heard()
    assert [await first, await second] == [Reply("superseded")] * 2
    assert len(s.runtime.issued) == 1


async def test_questions_queue_and_a_cancelled_run_takes_its_question_along() -> None:
    s = Setup()
    first, second = await s.ask(), await s.ask(Question("And the bag?"), ())
    assert (len(s.runtime.issued), s.approvals.open_question) == (1, ASK.text)
    first.cancel()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert s.approvals.open_question == "And the bag?"
    s.heard()
    s.says("no")
    assert (await second).kind == "no"
    assert s.approvals.open_question is None
    assert not s.says("yes")                               # nothing is open: the words go on to the bridge


async def test_link_loss_and_refusal() -> None:
    s = Setup()
    asked = await s.ask()
    for _ in range(3):
        s.not_heard(ReceiptState.LOST)                     # asked again on the new link, without using up the one repeat
    s.not_heard(ReceiptState.REFUSED)
    assert s.receipt.directive.work_id is None             # the provider id was the likely cause
    s.not_heard(ReceiptState.REFUSED)
    assert await asked == Reply("timeout")
    assert len(s.runtime.issued) == 5


async def test_a_reply_that_began_in_time_may_be_finished() -> None:
    s = Setup()
    asked = await s.ask(Question(ASK.text, timeout_s=5.0))
    s.heard()
    assert s.says("yes", after=4.5, lasting=1.5)
    assert (await asked).approved


async def test_policy_window_and_open_question() -> None:
    s = Setup(question_timeout_s=8.0)
    asked = await s.ask(Question("Which day?", kind="open"), ())
    s.heard()
    s.says("Friday, if you can")
    assert await asked == Reply("text", "Friday, if you can")
    asked = await s.ask(Question("Which day?", kind="open"), ())
    s.heard()
    s.runtime.advance(8.1)
    assert await asked == Reply("timeout")


async def test_a_recorded_question() -> None:
    s = Setup()
    asked = await s.ask(Question(make_clip("Do you accept the terms?")), ())
    assert isinstance(s.receipt.directive, Say)
    s.receipt.move(ReceiptState.ENFORCED, effect=s.runtime.now)        # its receipt is not routed by the Core
    s.says("yes")
    assert (await asked).approved


async def test_the_listener_hears_of_the_pause_before_the_question_goes_out() -> None:
    s, seen = Setup(), list[tuple[TaskStatus, int]]()

    def listen(record: TaskRecord, now: float) -> None:
        seen.append((record.status, len(s.runtime.issued)))
    s.approvals.on_asking = listen
    asked = await s.ask()
    s.approvals.close_all("closed", s.runtime.now)
    await asked
    assert seen == [(TaskStatus.ASKING, 0), (TaskStatus.RUNNING, 1)]
    s.approvals.on_key("1", s.runtime.now)                 # keys are not answers in this version
