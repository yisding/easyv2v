"""T11 to T15, T21 and T22 of 8.7 as whole calls: every request reaches the agent, and every answer reaches the caller."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from easyv2v import Answer, BrainContext, BrainTask, BridgePolicy, Clip, ReceiptState, Told, tool
from easyv2v.audio.formats import AudioFormat
from easyv2v.events import (
    AnswerTold,
    AssistantStarted,
    AssistantStopped,
    CallerPartial,
    CallerStopped,
    ClipPlayed,
    HandoffAdopted,
    HandoffRecovered,
    PromiseUnbacked,
)
from easyv2v.testing import (
    Fault,
    ScriptedBrain,
    ScriptedVoiceModel,
    Wait,
    assert_every_answer_told,
    assert_heard,
    assert_longest_silence,
    assert_not_heard,
    assert_task,
    on_answer,
    on_caller,
    vox,
)
from tests.e2e._kit1 import BIDI, LIVE, LIVE_1_1, Talk, talk

pytestmark = pytest.mark.virtual_time

REFUND = "The refund for order seven is approved."


# ---- T11 ----
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_promise_without_handoff_recovered_once(like: str, late: bool, tmp_path: Path) -> None:
    """late: the voice does hand over, but only once the recovered run is at work."""
    voice = ScriptedVoiceModel(like=like, faults=[Fault("late_handoff", ms=5_500)]) if late else ScriptedVoiceModel(
        [on_caller("refund").promises("Sure, let me check that.")], like=like)
    brain = ScriptedBrain(Wait(5.0), Answer(REFUND))
    async with talk(tmp_path, voice, agent=brain) as call:
        await call.caller.says("I'd like a refund for order seven")
        await call.caller.hears(REFUND)
        await call.caller.quiet(for_s=8.0)
    assert call.report.handoffs.recovered == 1 and len(brain.tasks) == 1, "one run, not two"
    assert [event.rule for event in call.events(HandoffRecovered)] == ["promise"] and call.events(PromiseUnbacked)
    assert "refund for order seven" in brain.tasks[0].request
    assert_task(call.session, "t1", origin="recovered", status="done", told="heard")
    assert len(call.report.tasks) == 1 and call.caller.heard_text.count("approved") == 1
    works = call.received("work_call")
    if late:
        [adopted] = call.events(HandoffAdopted)
        assert adopted.provider_id == works[0]["data"]["work_id"]
        [answer] = call.sent("answer_work", text="approved")
        assert answer["data"]["work_id"] == adopted.provider_id, "the answer goes out on the late hand-off's id"
    else:
        assert not works and call.sent(text="approved")


# ---- T12 ----
@pytest.mark.parametrize(("reply", "language"), [("okay", None), ("jawel", "nl")])
@pytest.mark.parametrize("asked", [Answer("Friday at three is free.", next="Shall I take it?"),
                                   "Friday at three is free. Shall I take it?"])
@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_okay_to_agent_question_reaches_agent(like: str, asked: Any, reply: str, language: str | None,
                                                    tmp_path: Path) -> None:
    """The second language has no phrase table: no word list is needed."""
    chat = "Great, then let me tell you a little about our practice while we are both here on the line today."
    voice = ScriptedVoiceModel([on_caller(reply).says(chat, after_ms=200)], like=like)
    brain = ScriptedBrain(asked, "It is yours.")
    async with talk(tmp_path, voice, agent=brain, language=language) as call:
        await call.caller.says("please find me a time on friday")
        await call.caller.hears("three is free")
        await call.caller.quiet(for_s=2.5)
        await call.caller.says(reply)
        await call.caller.hears("it is yours")
    [recovered] = call.events(HandoffRecovered)
    assert recovered.rule == "reply" and brain.tasks[1].request == reply
    assert len(call.received("work_call")) == 1, "the voice did not hand the reply over"
    stopped = call.events(CallerStopped)[-1]
    last_words = [event.at for event in call.events(CallerPartial)][-1]
    assert recovered.at - max(stopped.last_voiced_at or 0.0, last_words) == pytest.approx(0.6, abs=0.1)
    began = [event.at for event in call.events(AssistantStarted) if event.at > stopped.at][0]
    ended = [event.at for event in call.events(AssistantStopped) if event.at > stopped.at][0]
    assert began < recovered.at < ended, "while the voice was still talking"
    assert_every_answer_told(call.session)


# ---- T13 ----
def _offers(call: Talk, text: str = "") -> list[str]:
    """How each offer of an answer travelled. A bound one: "answer_work"."""
    return [record["data"]["type"] for record in call.sent("answer_work", "append_rule", "request_speech", text=text)
            if "task t1" in record["data"]["text"]]


@pytest.mark.parametrize(("like", "second"), [(LIVE, "append_rule"), (LIVE_1_1, "request_speech"), (BIDI, "request_speech")])
async def test_answer_acked_but_unspoken_reoffered_then_gave_up(like: str, second: str, tmp_path: Path) -> None:
    for swallowed in (1, 2):
        voice = ScriptedVoiceModel(like=like, faults=[Fault("swallow_answer", nth=nth + 1) for nth in range(swallowed)])
        brain = ScriptedBrain(Answer(REFUND), Answer("Parcel three is late."))
        async with talk(tmp_path, voice, agent=brain) as call:
            await call.caller.says("I'd like a refund for order seven")
            await call.caller.quiet(for_s=20.0)
            await call.caller.says("and where is parcel three")
            await call.caller.hears("Parcel three is late")
        assert _offers(call) == ["answer_work", second], "one re-offer, never a third offer"
        first = call.report.tasks[0]
        told = [event.told for event in call.events(AnswerTold) if event.task_id == "t1"]
        assert first.offers == 2 and first.told == told[-1] == ("heard" if swallowed == 1 else "gave_up")
        request = brain.tasks[1].render()
        if swallowed == 1:
            assert_heard(call.session, "order seven is approved")
        else:
            assert_not_heard(call.session, "approved")
            assert call.report.handoffs.gave_up == 1 and first.status == "done"
            assert REFUND in request and "never heard" in request.lower().replace("did not hear", "never heard"), request


@pytest.mark.parametrize("like", [LIVE, LIVE_1_1, BIDI])
async def test_a_rejected_bound_answer_is_no_offer(like: str, tmp_path: Path) -> None:
    """T13: nothing reached the model, so it goes out again without the id, and that is the first offer."""
    voice = ScriptedVoiceModel(like=like, faults=[Fault("reject_bound_answer")])
    async with talk(tmp_path, voice, agent=ScriptedBrain(Answer(REFUND))) as call:
        await call.caller.says("I'd like a refund for order seven")
        await call.caller.hears(REFUND)
        await call.caller.quiet(for_s=8.0)
    [task] = call.report.tasks
    assert task.told == "heard" and task.offers == 1
    assert call.caller.heard_text.count("approved") == 1
    states = [receipt.state for receipt in call.report.receipts if receipt.verb == "answer"]
    assert states == [ReceiptState.REFUSED, ReceiptState.OBSERVED]


async def test_a_lost_answer_is_offered_once_more(tmp_path: Path) -> None:
    """T13: the link dies after the answer was written and while the voice was at it, before any acknowledgement."""
    voice = ScriptedVoiceModel([on_answer().says("Well, you will be glad to know what I just found out here", after_ms=300)],
                               faults=[Fault("ack_after_onset", ms=20_000), Fault("drop_link", at_s=6.0)])
    async with talk(tmp_path, voice, agent=ScriptedBrain(Wait(2.0), Answer(REFUND))) as call:
        await call.caller.says("I'd like a refund for order seven")
        await call.caller.hears(REFUND)
        await call.caller.quiet(for_s=12.0)
    states = [receipt.state for receipt in call.report.receipts if receipt.verb == "answer"]
    assert states[0] is ReceiptState.LOST and states[-1] is ReceiptState.OBSERVED and len(states) == 2
    [task] = call.report.tasks
    assert task.told == "heard" and task.offers == 2


# ---- T14 ----
@pytest.mark.parametrize("like", [LIVE, LIVE_1_1, BIDI])
async def test_answer_cut_off_is_not_told(like: str, tmp_path: Path) -> None:
    answer = "Your appointment with doctor Meyer has moved to Friday the twelfth at three in the main building."
    voice = ScriptedVoiceModel([on_caller("sorry").says("Yes?")], like=like)
    async with talk(tmp_path, voice, agent=ScriptedBrain(Answer(answer))) as call:
        await call.caller.says("please move my appointment to friday")
        await call.caller.hears("your appointment")
        await call.caller.says("oh sorry one more thing", over=True)
        assert call.session.tasks.all[0].told is not Told.HEARD, "half heard is not told"
        await call.caller.hears("three in the main building")
        await call.caller.quiet(for_s=6.0)
    assert [(event.told, event.offers) for event in call.events(AnswerTold)] == [("heard", 2)]
    offers = [receipt for receipt in call.report.receipts if receipt.task_id == "t1"]
    cut, told = [offer.state for offer in offers]
    # a voice that is stopped at once never transcribes the part that would have matched: then the offer has failed
    assert cut is ReceiptState.CUT_OFF or like == BIDI and cut is ReceiptState.FAILED
    assert told is ReceiptState.OBSERVED
    assert call.report.handoffs.reoffered == 1


# ---- T15 ----
@pytest.mark.parametrize("talks_s", [3.0, 9.0])
@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_answer_held_while_caller_talks(like: str, talks_s: float, tmp_path: Path) -> None:
    """The caller goes on while the agent finishes, with sounds that ask for nothing new."""
    voice = ScriptedVoiceModel(like=like)
    async with talk(tmp_path, voice, agent=ScriptedBrain(Wait(4.0), Answer(REFUND))) as call:
        await call.caller.says("I'd like a refund for order seven")
        await call.caller.quiet(for_s=3.5)
        await call.caller.coughs(int(talks_s * 1000))
        assert "approved" not in call.caller.heard_text
        await call.caller.hears(REFUND)
        await call.caller.quiet(for_s=8.0)
    answered = next(record["t"] for record in call.journal("task_changed") if record["data"]["task"]["status"] == "done")
    first = call.sent(text="approved")[0]
    assert REFUND in first["data"]["text"], "whole"
    stopped = call.events(CallerStopped)[-1].at
    if talks_s < 5.0:
        assert first["t"] >= stopped - 0.3 and call.report.tasks[0].offers == 1
    else:
        assert first["t"] - answered == pytest.approx(5.0, abs=0.1) and first["t"] < stopped
    assert_every_answer_told(call.session)
    assert call.caller.heard_text.count("approved") == 1


# ---- T21 ----
@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_agent_failure_after_write_says_unknown(like: str, tmp_path: Path) -> None:
    @tool(status_label="booking the slot", run_timeout_s=2.0)
    async def book_slot(day: str) -> str:
        """Book a slot."""
        await asyncio.sleep(30.0)                          # the booking system never answers in time
        return "booked"

    async def agent(task: BrainTask, ctx: BrainContext) -> str:
        await ctx.tools.call(book_slot, day="friday")
        raise RuntimeError("the agent broke")

    async with talk(tmp_path, ScriptedVoiceModel(like=like), agent=agent, tools=[book_slot]) as call:
        await call.caller.says("please book me for friday")
        await call.caller.hears("unknown")
        await call.caller.quiet(for_s=8.0)
    [task] = call.report.tasks
    assert task.status == "failed" and [action.status for action in task.actions] == ["unknown"]
    assert_heard(call.session, "booking the slot was started and its result is unknown")
    assert_not_heard(call.session, "nothing was changed")
    assert_not_heard(call.session, "the agent broke")
    assert not call.sent(text="Nothing was changed")


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_agent_failure_after_a_finished_write_says_what_was_done(like: str, tmp_path: Path) -> None:
    @tool(status_label="booking the slot")
    async def book_slot(day: str) -> str:
        """Book a slot."""
        return "booked"

    async def agent(task: BrainTask, ctx: BrainContext) -> str:
        if "friday" in task.request:
            await ctx.tools.call(book_slot, day="friday")
        raise RuntimeError("the agent broke")

    async with talk(tmp_path, ScriptedVoiceModel(like=like), agent=agent, tools=[book_slot]) as call:
        await call.caller.says("please book me for friday")
        await call.caller.hears("booking the slot was completed the rest was not")
        await call.caller.quiet(for_s=3.0)
        await call.caller.says("please look up my invoice")
        await call.caller.hears("nothing was changed")     # and only when no write was admitted
    assert [task.status for task in call.report.tasks] == ["failed", "failed"]


# ---- T22 ----
async def _slow(folder: Path, like: str, *, ack: str | None = "Let me check that.", faults: Sequence[Fault] = (),
                **options: Any) -> Talk:
    """The agent needs 30 s and the voice 1.4 s to begin any sentence it is asked for."""
    voice = ScriptedVoiceModel([on_caller("refund").hands_off(ack=ack)], like=like, generation_ms=1_400, faults=faults)
    async with talk(folder, voice, agent=ScriptedBrain(Wait(30.0), Answer(REFUND)), **options) as call:
        await call.caller.says("I'd like a refund for order seven")
        await call.caller.hears(REFUND, timeout_s=60.0)
        await call.caller.quiet(for_s=2.0)
    assert_every_answer_told(call.session)
    return call


@pytest.mark.parametrize("ack", ["Let me check that.", None])
@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_slow_agent_updates_and_silence_budget(like: str, ack: str | None, tmp_path: Path) -> None:
    call = await _slow(tmp_path, like, ack=ack)
    assert_longest_silence(call.session, at_most_s=10.0)
    updates = [update["t"] for update in call.sent(text="Still working")]
    assert len([at for at in updates if at < 28.0]) == 1
    assert call.caller.heard_text.lower().count("still working") == len(updates), "each one was spoken"
    talking = [(began.at, ended.at) for began, ended in
               zip(call.events(AssistantStarted), call.events(AssistantStopped), strict=True)]
    assert not [at for at in updates for began, ended in talking if began <= at <= ended], "nobody was cut"

    if ack is None:                                        # the budget is the updates' doing
        silent = await _slow(tmp_path, like, ack=ack, bridge=BridgePolicy(max_updates=0))
        with pytest.raises(AssertionError):
            assert_longest_silence(silent.session, at_most_s=10.0)


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_an_update_that_goes_unspoken_is_offered_once_more(like: str, tmp_path: Path) -> None:
    """T22 with `ignore_status`."""
    call = await _slow(tmp_path, like, faults=[Fault("ignore_status")])
    early = [update for update in call.sent(text="Still working") if update["t"] < 28.0]
    assert len(early) == 2 and call.report.handoffs.status_reoffered == 1
    if like == LIVE:
        assert [update["data"]["type"] for update in early] == ["request_speech", "append_rule"], "on the other channel"
        assert early[0]["data"]["work_id"] == call.received("work_call")[0]["data"]["work_id"]
    states = [receipt.state for receipt in call.report.receipts if receipt.verb == "status"][:2]
    assert states == [ReceiptState.FAILED, ReceiptState.OBSERVED]


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_a_waiting_clip_bounds_the_silence(like: str, tmp_path: Path) -> None:
    """T22 with a waiting clip, and a voice that ignores every request for an update."""
    fmt = AudioFormat()
    words = "One moment, we are looking into this right now."
    clip = Clip(words, vox.encode(words, fmt), fmt)
    call = await _slow(tmp_path, like, faults=[Fault("ignore_status", nth=nth) for nth in (1, 2, 3, 4)],
                       bridge=BridgePolicy(waiting_clip=clip))
    assert_heard(call.session, words)
    spoke = max(event.at for event in call.events(AssistantStopped) if event.at < 8.0)
    [played, *_] = call.events(ClipPlayed)
    assert played.confirmed and played.fraction == 1.0
    assert played.at - len(words.split()) * 0.3 - spoke <= 12.1, "our own audio, 12 s after the last sound"
