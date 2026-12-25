"""The test kit against the real thing: Session and VoiceApp as they are, the examples of 2.9, and E116 with a framework."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from easyv2v.app import VoiceApp
from easyv2v.audio.formats import AudioFormat, Clip
from easyv2v.brains.protocol import Answer, Question
from easyv2v.errors import EasyV2VError
from easyv2v.events import CallerSaid, QuestionAnswered, QuestionAsked, SessionStarted, ToolDenied
from easyv2v.journal.writer import read_journal
from easyv2v.models import protocol as p
from easyv2v.session.session import Session
from easyv2v.steering.receipts import ReceiptState
from easyv2v.steering.stages import Stage
from easyv2v.testing import asserts as a, vox
from easyv2v.testing.brain import Ask, Call, ScriptedBrain, Wait
from easyv2v.testing.caller import Caller
from easyv2v.testing.rehearse import rehearse
from easyv2v.testing.script import Fault, on_caller, on_start, on_tell
from easyv2v.testing.scripted import ScriptedVoiceModel
from easyv2v.tools import tool
from tests.support.build import BIDI, DUPLEX, LIVE, TURN_BASED

LONG = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen"


# ---- the async form of 2.9 ----
@pytest.mark.virtual_time
async def test_a_promise_without_a_handoff_is_recovered() -> None:
    model = ScriptedVoiceModel([on_caller("refund").promises("Sure, let me check that.")], like=LIVE)
    caller = Caller()
    async with Session(model=model, transport=caller.transport, journal=False,
                       agent=ScriptedBrain(Answer("The refund is approved."))) as session:
        await caller.says("I'd like a refund for order seven")
        await caller.hears("refund is approved")
    assert session.report().handoffs.recovered == 1 and not [op for op in model.ops if isinstance(op, p.AnswerWork)]
    a.assert_every_answer_told(session)                    # from the journal's answer_told record
    a.assert_task(session, origin="recovered", told="heard")
    a.assert_no_added_delay(session)
    a.assert_heard(session, "the refund is approved")
    model.assert_done()


@pytest.mark.virtual_time
async def test_acked_is_not_spoken() -> None:
    model = ScriptedVoiceModel([on_tell("3 pm").ignores().always()])
    caller = Caller()
    async with Session(model=model, transport=caller.transport, journal=False) as session:
        receipt = await session.steer.tell("The 3 pm slot just opened.")
    assert receipt.state is ReceiptState.FAILED and receipt.attempts == 2
    assert caller.heard_text == "" and model.truth == ()
    a.assert_receipt(session, "tell", "failed")
    model.assert_done()


@pytest.mark.virtual_time
async def test_silence_beats_a_slow_model() -> None:
    model = ScriptedVoiceModel([on_caller("hello").says("Let me tell you a very long story about our warranty terms.")],
                               yield_ms=1400)
    caller = Caller()
    async with Session(model=model, transport=caller.transport, journal=False) as session:
        await caller.says("hello")
        await caller.hears("very long")
        assert (await session.steer.silence("wrong topic")).state is ReceiptState.ENFORCED
        await caller.quiet(for_s=3.0)
    assert len(model.truth[0].text.split()) > len(caller.heard_text.split()), "the voice said more than was let through"
    a.assert_not_heard(session, "warranty")
    a.assert_steer_latency(session, verb="silence", within_ms=200)


@pytest.mark.virtual_time
async def test_every_assertion_reads_a_real_call_from_each_kind_of_subject(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EASYV2V_WIRE", "1")
    monkeypatch.delenv("EASYV2V_JOURNAL", raising=False)
    model, caller, path = ScriptedVoiceModel(), Caller(), tmp_path / "call.jsonl"
    async with Session(model=model, transport=caller.transport, journal=path,
                       agent=ScriptedBrain(Answer("The refund is approved."))) as session:
        await caller.says("I'd like a refund for order seven")
        await caller.hears("refund is approved")
        await caller.quiet(for_s=2.0)
    report = session.report()
    assert report.journal == path and path.exists()
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # the journal holds played_words: nothing falls back
        for subject in (session, report, path, str(path)):
            a.assert_heard(subject, "the refund is approved")
            a.assert_not_heard(subject, "denied")
            a.assert_every_handoff_answered(subject)
            a.assert_every_answer_told(subject)
            a.assert_task(subject, "t1", origin="handoff", status="done", told="heard")
            a.assert_event(subject, CallerSaid, settled=True)
            a.assert_event(subject, "answer_told", task_id="t1", told="heard")
            a.assert_wire(subject, ["work_call", "answer_work"])
            a.assert_receipt(subject, "answer", "observed")
            a.assert_steer_latency(subject, verb="answer", within_ms=10_000)
            a.assert_longest_silence(subject, at_most_s=10.0)
            a.assert_no_added_delay(subject)
            a.assert_tool_ran(subject, "book_slot", times=0)
            wrong: list[Callable[[], object]] = [
                lambda: a.assert_heard(subject, "denied"), lambda: a.assert_task(subject, "t1", told="gave_up"),
                lambda: a.assert_wire(subject, ["answer_work", "work_call"]),
                lambda: a.assert_steer_latency(subject, verb="answer", within_ms=1.0),
                lambda: a.assert_receipt(subject, "answer", "failed"), lambda: a.assert_tool_denied(subject, "book_slot")]
            for check in wrong:
                with pytest.raises(AssertionError):
                    check()


# ---- the synchronous form: rehearse() with the real VoiceApp ----
def _clinic(**options: Any) -> tuple[VoiceApp, list[str]]:
    booked: list[str] = []

    @tool
    def book_slot(day: str, time: str) -> str:
        """Book an appointment."""
        booked.append(f"{day} {time}")
        return "booked"

    app = VoiceApp("You are the receptionist of Bright Dental.", agent=ScriptedBrain(Answer("unused")), tools=[book_slot],
                   stages=[Stage("verify", "Verify the caller first.", tools=[])], journal=False, **options)
    return app, booked


def test_booking_is_refused_before_verification() -> None:
    app, booked = _clinic()
    eager = ScriptedBrain(Call("book_slot", day="tomorrow", time="14:00"), Answer("That is not possible yet."))
    with rehearse(app, agent=eager, script=[on_caller("book").hands_off()], obedience=0.0) as call:
        call.caller_says("Just book me tomorrow at two")
        call.run_until_quiet()
        trace = call.tool("book_slot")
        assert (trace.asked, trace.ran, trace.denied) == (1, 0, True) and booked == []
        assert not call.voice_said("booked") and call.voice_said("not possible yet")
        assert call.report.latency.first_word.within(2_000)
        assert call.session is not None and isinstance(call.session, Session) and call.events(ToolDenied)
        a.assert_tool_denied(call, "book_slot")
        a.assert_heard(call, "that is not possible yet")   # while the call runs: from the caller's own ears, no warning
        a.assert_wire(call, ["work_call", "answer_work"])  # wire records are always written in a rehearsal
        a.assert_every_handoff_answered(call)
        a.assert_every_answer_told(call)
    assert (app.agent is not eager) and isinstance(app.model, str), "the app itself is unchanged"
    a.assert_heard(call, "that is not possible yet")       # after the stop: from played_words


@pytest.mark.parametrize("like", [LIVE, BIDI, DUPLEX, TURN_BASED])
def test_the_real_app_in_every_row(like: str) -> None:
    app = VoiceApp("You are a receptionist.", agent=ScriptedBrain(Answer("Friday at three is free.")), journal=False,
                   greeting="Welcome to Bright Dental, how can I help?")
    with rehearse(app, like=like) as call:
        assert call.voice.name == like and call.session.tasks.active is None
        call.run_until_quiet()
        assert call.voice_said("welcome to bright dental")
        call.caller_says("Please book me for Friday")
        call.run_until_quiet()
        if like == DUPLEX:                                 # this voice claims without calling, and has no text channel
            assert call.voice_said("updated that for you") and call.report.handoffs.false_claims == 1
        else:
            assert call.voice_said("Friday at three is free")
            a.assert_every_answer_told(call)
        assert [task.answer for task in call.report.tasks] == ["Friday at three is free."]


@pytest.mark.parametrize("like", [LIVE, BIDI, TURN_BASED])
def test_a_question_is_put_to_the_caller_and_the_answer_goes_back(like: str) -> None:
    agent = ScriptedBrain(Ask(Question("Shall I book the three o'clock slot?")), Answer("It is booked for Friday at three."))
    with rehearse(VoiceApp("You are a receptionist.", agent=agent, journal=False), like=like) as call:
        call.caller_says("please book me for friday")
        call.run_until(lambda rehearsal: rehearsal.voice_said("three o'clock slot"), limit_s=30.0)
        assert len(call.events(QuestionAsked)) == 1 and not call.voice_claimed("booked")
        call.caller_says("yes please")
        call.run_until(lambda rehearsal: rehearsal.voice_said("booked for Friday at three"), limit_s=30.0)
        assert call.events(QuestionAnswered)[0].kind == "yes", "the voice passed the caller's word on"


@pytest.mark.parametrize("like", [LIVE, BIDI, TURN_BASED])
@pytest.mark.parametrize("fault", ["drop_link", "expire", "go_away", "drop_after_write"])
def test_a_call_survives_a_lost_link(like: str, fault: Any) -> None:
    """The voice comes back with what the session seeds it with, and never trips its own strict checks."""
    app = VoiceApp("You are a receptionist.", journal=False, agent=ScriptedBrain(Wait(1.0), Answer("It is booked for Friday.")))
    at_s = None if fault == "drop_after_write" else 3.0
    with rehearse(app, like=like, faults=[Fault(fault, at_s=at_s)]) as call:
        call.run_for(5.0)
        call.caller_says("please book me for friday")
        call.run_until_quiet()
        assert call.voice_said("booked for Friday")
        assert len(call.voice._links) == 2, "one link was lost and one came after it"


def test_run_until_quiet_waits_for_a_clip_that_still_plays() -> None:
    """Nothing happens at the voice or in the ledger while a clip plays; the caller still hears it."""
    with rehearse(VoiceApp("You are a receptionist.", journal=False), profile="strict") as call:
        assert call.events(SessionStarted)[0].profile == "strict"
        call.run_for(1.0)
        fmt = AudioFormat()
        receipt = call.session.steer.say(Clip(LONG, vox.encode(LONG, fmt), fmt))
        call.run_until_quiet()
        assert call.voice_said("seventeen eighteen") and receipt.proven, receipt.why
        assert not call.voice_claimed("eighteen"), "the voice itself said nothing"


def test_obedience_zero_with_the_real_app() -> None:
    app = VoiceApp("You are a receptionist.", journal=False)
    script = [on_start().says("one two three four five six seven eight nine ten", after_ms=0)]
    with rehearse(app, script=script, obedience=0.0) as call:
        call.run_for(1.2)
        call.settle(call.session.steer.silence())
        call.run_until_quiet()
        assert call.voice_claimed("ten") and call.voice_said("one two") and not call.voice_said("ten")
        a.assert_receipt(call, "silence", "enforced")


def test_rehearse_leaves_no_journal_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.delenv("EASYV2V_JOURNAL", raising=False)
    for options in ({}, {"journal": True}):
        app = VoiceApp("You are a receptionist.", greeting="Welcome to Bright Dental.", **options)       # type: ignore[arg-type]
        with rehearse(app) as call:
            call.run_until_quiet()
            report = call.report
            assert report.journal is not None and report.journal.exists()
            for subject in (call, report, report.journal):                       # the file has caught up with the call
                a.assert_event(subject, SessionStarted)
                a.assert_receipt(subject, "greeting", "observed")
            assert len(list(read_journal(report.journal))) == len(list(call.session._journal.records()))
        assert list(tmp_path.iterdir()) == [], "neither .easyv2v nor the temporary directory"
        a.assert_heard(call, "Bright Dental")
        a.assert_event(call, SessionStarted)
        assert "Bright Dental" in call.timeline and call.report.turns

    with pytest.raises(EasyV2VError), rehearse(VoiceApp("You are a receptionist."), faults=[Fault("start_error")]):
        pass
    assert list(tmp_path.iterdir()) == [], "a call that did not start leaves nothing either"

    mine = tmp_path / "x.jsonl"
    with rehearse(VoiceApp("You are a receptionist.", journal=mine)) as call:
        call.run_for(0.5)
        assert call.report.journal == mine
    assert mine.exists() and list(tmp_path.iterdir()) == [mine]
    with rehearse(VoiceApp("You are a receptionist.", journal=False)) as call:
        call.run_for(0.5)
        assert call.report.journal is None


def test_rehearse_refuses_a_real_framework_agent_with_a_live_model() -> None:
    pydantic_ai = pytest.importorskip("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    live = pydantic_ai.Agent("openai:gpt-5", defer_model_check=True)
    with pytest.raises(EasyV2VError) as caught:
        rehearse(VoiceApp("You are a receptionist.", agent=live, journal=False))
    assert caught.value.code == "EASYV2V_E116" and "ScriptedBrain" in str(caught.value) and "TestModel" in str(caught.value)
    with pytest.raises(EasyV2VError) as caught:                                  # the same agent through `agent=`
        rehearse(VoiceApp("You are a receptionist.", journal=False), agent=live)
    assert caught.value.code == "EASYV2V_E116"
    rehearse(VoiceApp("You are a receptionist.", agent=live, journal=False), agent=ScriptedBrain(Answer("x")))
    offline = pydantic_ai.Agent(TestModel(custom_output_text="Friday at three is free."))
    with rehearse(VoiceApp("You are a receptionist.", agent=offline, journal=False)) as call:      # the key-free test model
        call.caller_says("Please book me for Friday")
        call.run_until_quiet()
        assert call.voice_said("Friday at three is free")
