"""Questions to the caller: what counts as asked, and what counts as a yes."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from easyv2v.app import VoiceApp
from easyv2v.brains.protocol import BrainContext, BrainTask, Question, Reply
from easyv2v.bridge.approvals import Approvals
from easyv2v.bridge.ledger import TaskLedger
from easyv2v.events import QuestionAnswered, QuestionAsked, TaskChanged
from easyv2v.profiles import BridgePolicy
from easyv2v.steering.directives import QuestionLine, Say
from easyv2v.steering.receipts import ReceiptState
from easyv2v.testing.rehearse import rehearse
from easyv2v.testing.script import on_caller, on_tell
from easyv2v.tools import tool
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

    def says(self, text: str, *, after: float = 1.0, lasting: float = 0.5, quiet: float = 0.0, then: float = 1.0) -> bool:
        """The caller speaks: the utterance ends `quiet` seconds after the last voice in their audio. Then they are silent
        for `then` seconds: anything but a no is read when they have finished."""
        self.runtime.advance(after)
        began = self.runtime.now
        taken = self.approvals.on_caller_words(text, began, began)
        self.runtime.advance(lasting + quiet)
        self.runtime.set_floor(self.runtime.floor(), caller_quiet_s=quiet)
        taken = self.approvals.on_utterance_end(text, began, self.runtime.now) and taken
        self.silence(then, quiet)
        return taken

    def silence(self, seconds: float, before: float = 0.0) -> None:
        self.runtime.set_floor(self.runtime.floor(), caller_quiet_s=before + seconds)
        self.runtime.advance(seconds)


CASES = [
    ("yes", "yes"), ("yes please go ahead", "yes"), ("no", "no"), ("no thanks", "no"), ("stop", "no"),
    ("yes, but Thursday", "unclear"), ("what?", "unclear"), ("yes, how much was it again?", "unclear"),
    ("make it Thursday", "unclear"),
    # a yes that asks something, or that names what the question did not
    ("yes Thursday", "unclear"), ("yes fifty five dollars", "unclear"), ("yes to the other account", "unclear"),
    ("yes what's the price", "unclear"), ("yeah could you repeat that", "unclear"), ("go ahead Thursday", "unclear"),
    ("yes, fifty dollars", "yes"), ("yes that works", "yes"), ("yes of course", "yes"), ("sounds good, go ahead", "yes"),
    ("yes, refund the 50 dollars", "yes"),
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


@pytest.mark.parametrize("first,late,kind", [
    ("yeah", " no", "no"), ("yes", " cancel", "no"), ("yes", " wait", "unclear"), ("yeah hold", " on", "unclear"),
    ("yes", " Thursday instead", "unclear"), ("I think", " yes", "yes"), ("yes", " please", "yes"),
])
async def test_the_last_words_of_a_reply_come_after_its_sound_has_ended(first: str, late: str, kind: str) -> None:
    s = Setup()
    asked = await s.ask(Question(ASK.text, clarify=0))
    s.heard()
    s.says(first, then=0.3)
    assert not asked.done()                                # nothing runs on a yes that may go on
    began = s.runtime.now - 0.8
    assert s.approvals.on_caller_words(late, began, s.runtime.now)
    if kind != "no":                                       # that one has closed the question already
        assert s.approvals.on_utterance_end(first + late, began, s.runtime.now)    # the Core reports it again, whole
    s.silence(1.0, 0.3)
    assert await asked == Reply(kind, first + late)        # type: ignore[arg-type]


async def test_a_no_counts_at_once_and_a_yes_when_the_caller_has_been_quiet() -> None:
    s = Setup()
    asked = await s.ask()
    s.heard()
    s.says("no", then=0.0)
    assert (await asked).kind == "no"

    s = Setup()
    asked = await s.ask()
    s.heard()
    s.says("yes", then=0.6)
    assert not s.runtime.emitted(QuestionAnswered)
    s.silence(0.2, 0.6)
    assert (await asked).approved

    # the caller goes on after a pause, before the yes was taken
    s = Setup()
    asked = await s.ask(Question(ASK.text, clarify=0))
    s.heard()
    s.says("yes", then=0.4)
    began = s.runtime.now
    s.approvals.on_caller_words("no wait", began, began)
    s.runtime.advance(2.0)                                 # still talking
    assert not asked.done()
    s.approvals.on_utterance_end("no wait", began, s.runtime.now)
    assert await asked == Reply("no", "yes no wait")

    # a yes at the very end of the window is still a yes; one that never comes to an end is not
    for talking in (False, True):
        s = Setup()
        asked = await s.ask(Question(ASK.text, timeout_s=5.0))
        s.heard()
        s.says("yes", after=4.0, lasting=0.5, then=0.4)
        s.runtime.set_floor(s.runtime.floor(), caller_talking=talking, caller_quiet_s=0.4)
        for _ in range(10):
            s.runtime.advance(0.6)
            if not talking:
                s.silence(0.0, 1.0)
        assert (await asked).kind == ("timeout" if talking else "yes")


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


@pytest.mark.parametrize("like", ["openai/gpt-live-1.2", BIDI])
@pytest.mark.parametrize("reply,books", [("yes please", True), ("yeah no", False), ("yeah hold on", False), ("yes cancel", False),
                                         ("yes Thursday instead", False), ("yes let me ask my wife", False), ("yes at noon", False),
                                         ("yes, that suits me", True), ("Friday works for me", True)])
def test_the_tool_waits_for_the_whole_reply_in_a_real_session(like: str, reply: str, books: bool) -> None:
    """The last word is transcribed after the sound has ended."""
    booked: list[str] = []

    @tool(effect="irreversible", confirm="Shall I book {day}?")
    def book(day: str) -> str:
        """Book a day."""
        booked.append(day)
        return f"{day} is booked"

    async def agent(task: BrainTask, ctx: BrainContext) -> str:
        return str(await ctx.tools.call(book, day="Friday"))
    app = VoiceApp("You are a receptionist.", agent=agent, agent_can=["book"], journal=False)
    with rehearse(app, agent=agent, like=like, script=[on_caller("book").hands_off()]) as call:
        call.caller_says("please book me in")
        call.run_until(lambda rehearsal: rehearsal.voice_said("Shall I book Friday"), limit_s=30.0)
        call.run_for(1.0)
        call.caller_says(reply)
        call.run_for(5.0)
        assert booked == (["Friday"] if books else [])


@pytest.mark.parametrize("like", ["openai/gpt-live-1.2", BIDI])
@pytest.mark.parametrize("amount,spoken,refunds", [
    (50.0, "Shall I refund fifty dollars?", True), (49.9, "Shall I refund forty-nine dollars and ninety cents?", True),
    (49.99, "Shall I refund 49.99 dollars?", True), (49.9, "Shall I refund forty-nine dollars and nine cents?", False)])
def test_a_float_amount_can_be_confirmed(like: str, amount: float, spoken: str, refunds: bool) -> None:
    refunded: list[float] = []

    @tool(effect="irreversible", confirm="Shall I refund {amount} dollars?")
    def refund(amount: float) -> str:
        """Refund an amount."""
        refunded.append(amount)
        return "refunded"

    async def agent(task: BrainTask, ctx: BrainContext) -> str:
        return str(await ctx.tools.call(refund, amount=amount))
    app = VoiceApp("You are a clerk.", agent=agent, agent_can=["refund"], journal=False)
    script = [on_caller("refund").hands_off(), on_tell("Shall I").says(spoken).always()]
    with rehearse(app, agent=agent, like=like, script=script) as call:
        call.caller_says("please refund me")
        call.run_until(lambda rehearsal: rehearsal.voice_said("Shall I refund"), limit_s=30.0)
        call.run_for(1.0)
        call.caller_says("yes please")
        call.run_for(5.0)
        assert refunded == ([amount] if refunds else [])


async def test_a_reply_is_read_with_the_values_of_a_recorded_question() -> None:
    for text, kind in (("yes, Friday", "yes"), ("yes, Thursday", "unclear")):
        s = Setup()
        asked = await s.ask(Question(make_clip("Do you want it?"), clarify=0), ("Friday",))
        s.receipt.move(ReceiptState.ENFORCED, effect=s.runtime.now)
        s.says(text)
        assert (await asked).kind == kind, text
