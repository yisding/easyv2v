"""T05, T06, T07, T09 and T24 of 8.7 as whole calls: when notes leave, what an ignored line ends as, what a hold costs."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from easyv2v import Monitor, ReceiptState
from easyv2v.events import AssistantStarted, AssistantStopped, DirectiveState, ReplyTimed, TaskChanged
from easyv2v.testing import (
    Fault,
    ScriptedBrain,
    ScriptedVoiceModel,
    Wait,
    assert_every_answer_told,
    assert_heard,
    assert_not_heard,
    assert_receipt,
    on_caller,
    on_tell,
)
from tests.e2e._kit1 import BIDI, DUPLEX, LIVE, LIVE_1_1, talk

pytestmark = pytest.mark.virtual_time

REQUESTS = ("please look up order one", "now find invoice two", "then check parcel three", "also see booking four",
            "next show ticket five")
ANSWERS = ("Order one is paid.", "Invoice two is open.", "Parcel three is late.", "Booking four is confirmed.",
           "Ticket five is closed.")


# ---- T05 ----
@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_note_at_turn_end_does_not_suppress_handoff(like: str, tmp_path: Path) -> None:
    def voice() -> ScriptedVoiceModel:                     # it does not hand over when a note lands near the end of a turn
        return ScriptedVoiceModel(like=like, quirks=["note_at_turn_end_suppresses_handoff"])

    async with talk(tmp_path, voice(), agent=ScriptedBrain(*ANSWERS)) as call:
        for request, answer, offset_s in zip(REQUESTS, ANSWERS, (-0.2, -0.1, 0.0, 0.1, 0.25), strict=True):
            saying = asyncio.create_task(call.caller.says(request))
            await asyncio.sleep(len(request.split()) * 0.3 + offset_s)
            call.session.steer.note(f"The time is {offset_s}.")
            await saying
            await call.caller.hears(answer)
            await call.caller.quiet(for_s=2.0)
    assert [task.origin for task in call.report.tasks] == ["handoff"] * 5, "the voice itself handed over every request"
    assert call.report.handoffs.recovered == 0
    assert_every_answer_told(call.session)

    notes = call.sent("append_fact", text="The time is")
    assert len(notes) == 5
    turns = [record["seq"] for record in call.journal("caller_started")]
    commits = [min(record["seq"] for record in [*call.received("work_call"), *call.journal("assistant_started")]
                   if record["seq"] > began) for began in turns]
    for note, commit in zip(notes, commits, strict=True):
        assert note["seq"] > commit, "a note left before the voice had committed to the turn"

    async with talk(tmp_path, voice(), agent=ScriptedBrain(*ANSWERS)) as naive:                    # the same, not timed
        await naive.caller.says(REQUESTS[0])
        naive.session.steer.note("The time is now.", when="now")
        await naive.caller.quiet(for_s=1.5)
        assert not naive.report.tasks, "this voice really loses the hand-off"


# ---- T06 ----
@pytest.mark.parametrize("like", [LIVE, LIVE_1_1])
async def test_note_after_handoff_keeps_the_acknowledgement(like: str, tmp_path: Path) -> None:
    for when, kept in (("soon", True), ("now", False)):
        async with talk(tmp_path, ScriptedVoiceModel(like=like), agent=ScriptedBrain(Wait(4.0), ANSWERS[0])) as call:
            loop = asyncio.get_running_loop()

            def note(event: TaskChanged, when: str = when) -> None:
                if event.task.revision == 1 and event.task.status == "settling":
                    loop.call_later(0.05, lambda: call.session.steer.note("tier: premium", when=when))    # type: ignore[arg-type]
            call.session.subscribe(TaskChanged, note)
            await call.caller.says(REQUESTS[0])
            await call.caller.hears(ANSWERS[0])
        [work], [sent] = call.received("work_call"), call.sent("append_fact", text="tier: premium")
        if kept:
            assert_heard(call.session, "let me check that")
            assert sent["t"] - work["t"] > 1.0, "the note waited until the acknowledgement had begun"
            assert_receipt(call.session, "note", "delivered")
        else:
            assert_not_heard(call.session, "let me check")
            assert sent["t"] - work["t"] < 0.1


# ---- T07 ----
@pytest.mark.parametrize("by", ["tell", "turn"])
@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_quiet_line_note_waits_and_rides_along(like: str, by: str, tmp_path: Path) -> None:
    async with talk(tmp_path, ScriptedVoiceModel(like=like), agent=ScriptedBrain(*ANSWERS)) as call:
        await call.caller.says(REQUESTS[0])
        await call.caller.hears(ANSWERS[0])
        await call.caller.quiet(for_s=3.0)
        note = call.session.steer.note("The parking garage closes at nine.")
        if like == BIDI:                                   # a quiet line is a good moment there
            assert note.state is ReceiptState.SENT
        else:
            await call.caller.quiet(for_s=20.0)            # far beyond the 5 s cap of a note
            assert note.state is ReceiptState.HELD and note.waiting_for
        if by == "tell":
            told = call.session.steer.tell("Doctor Meyer is in today.")
            assert (await told).proven
        else:
            await call.caller.says(REQUESTS[1])
            await call.caller.hears(ANSWERS[1])
        assert (await note).state is ReceiptState.DELIVERED and not note.forced
    assert_not_heard(call.session, "parking garage")
    [sent] = call.sent("append_fact", text="parking garage")
    if like == LIVE and by == "tell":
        [tell] = call.sent("append_rule", text="Doctor Meyer")
        assert sent["t"] == tell["t"] and sent["seq"] < tell["seq"], "in the same step, the note first"
    elif like == LIVE:
        assert sent["seq"] > call.received("work_call")[1]["seq"], "only once the voice had committed to the next turn"


async def test_the_voice_reads_a_note_on_a_quiet_line_aloud(tmp_path: Path) -> None:
    """The control of T07: what the hold protects against."""
    async with talk(tmp_path, ScriptedVoiceModel()) as call:
        await call.caller.quiet(for_s=2.0)
        call.session.steer.note("The parking garage closes at nine.", when="now")
        await call.caller.hears("parking garage")


# ---- T09 ----
@pytest.mark.parametrize("like", [LIVE, LIVE_1_1])
async def test_acked_tell_ignored_ends_failed(like: str, tmp_path: Path) -> None:
    voice = ScriptedVoiceModel([on_tell("3 pm").ignores().always()], like=like)
    async with talk(tmp_path, voice) as call:
        receipt = await call.session.steer.tell("The 3 pm slot just opened.")
        await call.caller.quiet(for_s=10.0)                # and nothing changes its mind later
    assert receipt.state is ReceiptState.FAILED and receipt.attempts == 2 and not receipt.proven and receipt.why
    states = [event.record.state for event in call.events(DirectiveState) if event.record.id == receipt.id]
    assert states.count(ReceiptState.ACKED) == 2 and not {ReceiptState.OBSERVED, ReceiptState.ENFORCED} & set(states)
    asked = call.sent(text="3 pm")
    acked = {record["data"]["op_id"] for record in call.received("op_acked")}
    assert len(asked) == 2 and {record["data"]["op_id"] for record in asked} <= acked
    assert call.caller.heard_text == "" and call.report.steers["failed"] == 1


# ---- T24 ----
@pytest.mark.parametrize("muted", [False, True])
@pytest.mark.parametrize("like", [LIVE, BIDI, DUPLEX])
async def test_armed_hold_adds_at_most_hold_ms_once(like: str, muted: bool, tmp_path: Path) -> None:
    line = "The first thing to know is this. The second thing is that. And the third thing is all the rest of it."
    voice = ScriptedVoiceModel([on_caller().says(line).always()], like=like,
                               faults=[Fault("mute_transcript", nth=2)] if muted else [])
    seen: list[str] = []
    guard = Monitor(lambda speech: seen.append(speech.text), name="guard", mode="hold",
                    arm_if=lambda view: bool(view.facts.get("risky")))
    async with talk(tmp_path, voice, monitors=[guard], facts={"risky": False}) as call:
        for risky in (False, True, False):
            call.session.facts["risky"] = risky
            await call.caller.says("hello there")
            await call.caller.hears("all the rest of it")
            await call.caller.quiet(for_s=2.0)
    off, armed, off_again = [event.added_hold_ms for event in call.events(ReplyTimed)]
    assert off == off_again == 0.0, "an unarmed hold costs nothing, before and after"
    assert 0.0 < armed <= 1100.0, "once for the whole reply of three sentences"
    if muted:
        assert armed >= 1000.0 and call.report.latency.released_unchecked_ms > 0, "no transcript: the full hold, then it plays"
    assert call.report.latency.added_hold.within(1100) and seen
    lasted = [stopped.at - started.at for started, stopped in
              zip(call.events(AssistantStarted), call.events(AssistantStopped), strict=True)]
    assert lasted[1] == pytest.approx(lasted[0], abs=0.2), "paid once, before the first word: no gaps inside the reply"
