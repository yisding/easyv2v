"""The real session over the real adapters: every call here crosses a fake provider server frame by frame.

`over()` fails a test when the server turned down a frame, on any connection of the call."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

import pytest

from easyv2v import Answer, Clip, Progress, ReceiptState, Stage, ToolRule, mentions, tool
from easyv2v.audio.formats import AudioFormat
from easyv2v.events import (
    GreetingMissed,
    LinkLost,
    LinkRestored,
    StageChanged,
    StageNotApplied,
    ToolDenied,
    ToolFinished,
)
from easyv2v.testing import (
    Call,
    Fault,
    ScriptedBrain,
    Wait,
    assert_every_answer_told,
    assert_heard,
    assert_not_heard,
    assert_task,
    assert_tool_ran,
    on_answer,
    on_caller,
    on_tell,
    vox,
)
from tests.e2e._kit3 import FakeCall, over
from tests.fakes.gemini_bidi_server import FakeBidiServer
from tests.fakes.gemini_li_server import FakeLiveInteractionsServer
from tests.fakes.gpt_live_server import GPTLiveServer

pytestmark = pytest.mark.virtual_time


async def spoken(text: str) -> Clip:
    fmt = AudioFormat()
    return Clip(text, vox.encode(text, fmt), fmt)


def contents(frames: list[Mapping[str, Any]]) -> list[str]:
    """The texts of GPT-Live appends."""
    return [str(frame["content"]) for frame in frames]


def results(call: FakeCall) -> list[list[Mapping[str, Any]]]:
    """Per toolResponse message of a Bidi call, its answers."""
    return [frame["toolResponse"]["functionResponses"] for frame in call.frames("toolResponse")]


def two_stages(booked: list[str], **second: Any) -> dict[str, Any]:
    """Session options: `book_slot` is closed until the fact `verified` moves the call to the stage `schedule`."""
    @tool
    def book_slot(day: str) -> str:
        """Book an appointment."""
        booked.append(day)
        return "booked"
    return {"tools": [book_slot],
            "stages": [Stage("verify", "Verify the caller first.",
                             exits={"schedule": lambda view: bool(view.facts.get("verified"))}),
                       Stage("schedule", "Offer the earliest slot first.", tools=[book_slot], **second)]}


# ---- GPT-Live --------------------------------------------------------------------------------------------------
async def test_gpt_live_delegated_answer_with_a_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    async def desk(request: str) -> str:
        asked.append(request)
        await asyncio.sleep(3.0)
        return "Saturday at three is free." if "saturday" in request else "Friday at three is free."
    async with over(GPTLiveServer(), monkeypatch, agent=desk) as call:
        await call.caller.says("is friday at three free")
        await call.caller.quiet(for_s=1.5)
        await call.caller.says("actually make it saturday", over=True)
        await call.caller.hears("saturday at three is free")
        await call.caller.quiet(for_s=8.0)
    assert len(asked) == 2 and 'This replaces your earlier request: "is friday at three free"' in asked[1]
    assert_task(call.session, "t1", revision=2, status="done", told="heard")
    assert len(call.session.report().tasks) == 1
    assert_not_heard(call.session, "friday at three is free")
    assert call.heard.count("Saturday") == 1
    answers = call.frames("session.commentary.append")
    assert [frame["delegation_id"] for frame in answers] == ["del_fake2"], "one answer, on the newest hand-off"
    closed = [frame for frame in call.frames("session.thinking.append") if frame["delegation_id"] == "del_fake1"]
    assert "revised" in contents(closed)[-1] and "Friday at three is free" not in json.dumps(call.frames())


async def test_gpt_live_missed_handoff_is_recovered(monkeypatch: pytest.MonkeyPatch) -> None:
    server = GPTLiveServer([on_caller("refund").promises("Sure, let me check that.")])
    async with over(server, monkeypatch, agent=ScriptedBrain(Answer("The refund is approved."))) as call:
        await call.caller.says("I'd like a refund for order seven")
        await call.caller.hears("refund is approved")
        await call.caller.quiet(for_s=2.0)
    assert server.call.work_ids == [], "the voice never handed over"
    assert call.session.report().handoffs.recovered == 1
    assert_task(call.session, "t1", origin="recovered", status="done", told="heard")
    fact, rule = call.frames("session.thinking.append")[-1], call.frames("session.instructions.append")[-1]
    assert "The refund is approved." in fact["content"] and "The refund is approved." not in rule["content"], \
        "the agent's words never travel as a rule"


async def test_gpt_live_stage_change(monkeypatch: pytest.MonkeyPatch) -> None:
    booked: list[str] = []
    desk = ScriptedBrain(Call("book_slot", day="friday"), Answer("I need your name first."),
                         Call("book_slot", day="friday"), Answer("Friday is booked for you."))
    async with over(GPTLiveServer(), monkeypatch, agent=desk, **two_stages(booked)) as call:
        await call.caller.says("please book me for friday")
        await call.caller.hears("need your name first")
        assert booked == [] and [event.name for event in call.of(ToolDenied)] == ["book_slot"]
        call.session.facts["verified"] = True
        await call.caller.quiet(for_s=2.0)
        await call.caller.says("this is Dana so please book friday now")
        await call.caller.hears("friday is booked")
        await call.caller.quiet(for_s=2.0)
    assert [event.after for event in call.of(StageChanged)] == ["verify", "schedule"] and booked == ["friday"]
    notes = [text for text in contents(call.frames("session.instructions.append")) if "Stage: schedule" in text]
    assert len(notes) == 1 and "This replaces all earlier stage guidance. Offer the earliest slot first." in notes[0]
    states = {receipt.state for receipt in call.session.report().receipts if receipt.verb == "stage"}
    assert states == {ReceiptState.DELIVERED}, "acknowledged guidance is delivered, never more"
    assert_every_answer_told(call.session)


async def test_gpt_live_clip_is_enforced_while_the_voice_talks(monkeypatch: pytest.MonkeyPatch) -> None:
    server = GPTLiveServer([on_caller("hello").says(" ".join(["we have many fine offers for you today"] * 4))])
    async with over(server, monkeypatch) as call:
        await call.caller.says("hello")
        await call.caller.hears("many fine offers")
        receipt = await call.session.steer.say(await spoken("This call is recorded for quality"), when="now")
        assert receipt.state is ReceiptState.ENFORCED and receipt.proven
        await call.caller.quiet(for_s=8.0)
    assert_heard(call.session, "This call is recorded for quality")       # in a row: no word of the voice in between
    assert len(call.heard.split()) < len(server.call.truth[0].text.split()) + 7, "part of the voice's words was not let through"


async def test_gpt_live_link_drop_while_an_answer_is_worked_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hand-off died with its connection: the agent's run goes on and its answer goes out without the old id."""
    server = GPTLiveServer(faults=[Fault("drop_link", at_s=6.0)])
    desk = ScriptedBrain(Wait(5.0), Answer("Friday at three is free."))
    async with over(server, monkeypatch, agent=desk, greeting="Welcome to Bright Dental, how can I help?") as call:
        await call.caller.hears("how can I help")
        await call.caller.says("is friday free")
        await call.caller.hears("friday at three is free")
        await call.caller.quiet(for_s=3.0)
    assert len(server.calls) == 2 and len(call.of(LinkLost)) == 1
    assert [event.how for event in call.of(LinkRestored)] == ["reseed"]
    assert len(desk.tasks) == 1, "the agent never notices"
    assert_task(call.session, "t1", revision=1, status="done", told="heard")
    assert call.frames("session.commentary.append")[1:] == [], "only the greeting: the answer has no id to be bound to"
    seed = server.calls[1].session["input"]
    assert "is friday free" in json.dumps(seed) and "Do not greet." in seed[-1]["content"][0]["text"]
    assert call.heard.count("Welcome") == 1


async def test_gpt_live_held_progress_note_forgets_a_dead_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """A note about a task, held while the caller talks, outlives the connection its hand-off came from."""
    async def desk(request: str) -> AsyncIterator[Progress | Answer]:
        await asyncio.sleep(1.5)
        yield Progress("asking the clinic")
        await asyncio.sleep(12.0)
        yield Answer("Friday at three is free.")
    server = GPTLiveServer(faults=[Fault("drop_link", at_s=4.5)])
    async with over(server, monkeypatch, agent=desk) as call:
        await call.caller.says("is friday free")
        await call.caller.quiet(for_s=1.2)
        await call.caller.coughs(3_000)                        # the note waits for a quiet line, and the link drops
        await call.caller.hears("friday at three is free")
    assert len(call.of(LinkLost)) == 1
    notes = [text for text in contents(call.frames("session.thinking.append")) if "asking the clinic" in text]
    assert len(notes) == 1, "it was sent, and to the new connection"


async def test_gpt_live_words_of_an_old_connection_prove_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every connection counts its milliseconds from 0. The voice never says the answer: what it said by itself, on the
    connection before, must not count as the answer heard."""
    server = GPTLiveServer([on_caller("hello").says("friday at three is free I think"), on_answer().ignores().always(),
                            on_tell().ignores().always()])
    async with over(server, monkeypatch, agent=ScriptedBrain(Answer("Friday at three is free."))) as call:
        await call.caller.quiet(for_s=2.0)
        await call.caller.says("hello")
        await call.caller.hears("I think")
        await call.session.rebase()
        await call.caller.says("is friday free")
        await call.caller.quiet(for_s=30.0)
    assert [event.how for event in call.of(LinkRestored)] == ["rebase"]
    assert call.heard.count("friday at three is free") == 1 and "Friday at three is free" not in call.heard
    assert_task(call.session, "t1", status="done", told="gave_up")


async def test_gpt_live_link_drop_while_the_voice_talks(monkeypatch: pytest.MonkeyPatch) -> None:
    line = "we are open from nine to five on every working day of the week"
    server = GPTLiveServer([on_caller("open").says(line), on_caller("saturday").says("no we are closed then")],
                           faults=[Fault("drop_link", at_s=4.0)])
    async with over(server, monkeypatch) as call:
        await call.caller.says("when are you open")
        await call.caller.quiet(for_s=6.0)
        said = server.calls[0].truth[0].text
        assert 0 < len(said.split()) < len(line.split()), "the line was lost in the middle of the sentence"
        await call.caller.says("and on saturday")
        await call.caller.hears("closed then")
    assert [event.how for event in call.of(LinkRestored)] == ["reseed"]
    told = json.dumps(server.calls[1].session["input"])
    assert "we are open from" in told and "day of the week" not in told, "the new session knows what was heard, no more"


@pytest.mark.parametrize("early", [False, True])
async def test_gpt_live_planned_rollover(early: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second session is up before the first one ends. early: it speaks while it waits for a pause of the caller."""
    waiting = [Fault("speak_before_switch"), Fault("slow_start", nth=2, ms=1_000)] if early else []
    server = GPTLiveServer(faults=[Fault("go_away", ms=100_000), *waiting])
    desk = ScriptedBrain(Answer("Friday at three is free."), Answer("Monday at nine is free."))
    async with over(server, monkeypatch, agent=desk, greeting="Welcome to Bright Dental, how can I help?") as call:
        await call.caller.hears("how can I help")
        await call.caller.says("is friday free")
        await call.caller.hears("friday at three is free")
        while len(server.calls) < 2:
            await call.caller.quiet(for_s=0.1)
        if early:
            await call.caller.coughs(1_400)
            assert call.of(LinkRestored) == [] and server.call.ms > 0, "it is up, and waits"
        await call.caller.quiet(for_s=10.0)
        assert [event.how for event in call.of(LinkRestored)] == ["rollover"] and call.of(LinkLost) == []
        assert call.of(LinkRestored)[0].gap_ms == 0
        await call.caller.says("and is monday free")
        await call.caller.hears("monday at nine is free")
        await call.caller.quiet(for_s=2.0)
        assert len(server.calls) == 2
    first, second = server.calls
    assert first.received[-1]["type"] == "session.close"
    assert "Friday at three is free" in json.dumps(second.session["input"])
    assert call.heard.count("Welcome") == 1 and call.of(GreetingMissed) == []
    assert early is ("Are you still there?" in [item.text for item in second.truth]), "what must not be heard was said"
    assert_not_heard(call.session, "Are you still there")
    assert_every_answer_told(call.session)


async def test_gpt_live_start_ack_that_never_comes_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    server = GPTLiveServer([on_caller("hello").says("good morning")], faults=[Fault("slow_start", ms=60_000)])
    async with over(server, monkeypatch) as call:
        await call.caller.says("hello")
        await call.caller.hears("good morning")
    assert len(server.calls) == 2


# ---- gemini-live-1 on Bidi ---------------------------------------------------------------------------------------
async def test_bidi_delegate_call_gets_a_receipt_then_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    async with over(FakeBidiServer(), monkeypatch, agent=ScriptedBrain(Wait(4.0), Answer("Friday at three is free.")),
                    behaviour={"vad_prefix_ms": 300}) as call:
        await call.caller.says("is friday free")
        await call.caller.hears("friday at three is free")
        await call.caller.quiet(for_s=3.0)
    setup = call.frames("setup")[0]["setup"]
    assert [item["behavior"] for item in setup["tools"][0]["functionDeclarations"]] == ["BLOCKING"]
    assert setup["realtimeInputConfig"]["automaticActivityDetection"]["prefixPaddingMs"] == 300
    (answers,) = results(call)
    assert [answer["response"]["status"] for answer in answers] == ["working"]
    assert "scheduling" not in json.dumps(call.frames()) and "willContinue" not in json.dumps(call.frames())
    told = [frame["realtimeInput"]["text"] for frame in call.frames("realtimeInput")]
    assert len(told) == 1 and "Friday at three is free." in told[0], "the answer follows once, as a turn of its own"
    assert_task(call.session, "t1", status="done", told="heard")


async def test_bidi_quick_answer_is_the_result_of_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    async with over(FakeBidiServer(), monkeypatch, agent=ScriptedBrain(Wait(0.5), Answer("Friday at three is free."))) as call:
        await call.caller.says("is friday free")
        await call.caller.hears("friday at three is free")
        await call.caller.quiet(for_s=3.0)
    (answers,) = results(call)
    assert answers[0]["response"]["status"] == "done"
    assert call.frames("realtimeInput") == [], "the caller has heard it: it is not offered again"
    assert_task(call.session, "t1", status="done", told="heard")


async def test_bidi_words_that_come_after_their_generation_count_as_heard(monkeypatch: pytest.MonkeyPatch) -> None:
    async with over(FakeBidiServer(late_words=9), monkeypatch) as call:
        await call.caller.quiet(for_s=1.0)
        told = call.session.steer.tell("The clinic opens at nine.")
        await call.caller.quiet(for_s=8.0)
    assert call.heard == "The clinic opens at nine." and told.proven, told.reason
    assert [turn.text.strip() for turn in call.session.report().turns] == ["The clinic opens at nine."]


async def test_bidi_sibling_results_leave_in_one_message(monkeypatch: pytest.MonkeyPatch) -> None:
    @tool(effect="read")
    async def find_slots() -> str:
        """Free slots."""
        return "nine and eleven"

    @tool(effect="read")
    async def clinic_hours() -> str:
        """Opening hours."""
        await asyncio.sleep(1.0)
        return "nine to five"
    server = FakeBidiServer([on_caller("free").calls("find_slots").calls("clinic_hours")])
    async with over(server, monkeypatch, tools=[find_slots, clinic_hours]) as call:
        await call.caller.says("what is free and when are you open")
        await call.caller.hears("nine to five")
        await call.caller.quiet(for_s=2.0)
    (answers,) = results(call)
    assert [(answer["name"], answer["response"]["status"]) for answer in answers] == [
        ("find_slots", "done"), ("clinic_hours", "done")]
    assert_tool_ran(call.session, "find_slots")
    assert_tool_ran(call.session, "clinic_hours")


@pytest.mark.parametrize("ignored", [False, True])
async def test_bidi_stage_change_checks_the_next_reply(ignored: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """ignored: the model goes on as if there had been no contextUpdate, and calls a tool that the new stage lacks."""
    ran: list[str] = []

    @tool
    def book_slot() -> str:
        """Book an appointment."""
        ran.append("book_slot")
        return "booked"

    @tool(effect="read")
    def opening_hours() -> str:
        """Opening hours."""
        return "nine to five"
    server = FakeBidiServer([on_caller("friday").calls("book_slot"), on_caller("thanks").says("you are welcome")],
                            ignore_context_update=ignored)
    if not ignored:                                        # an obedient voice calls only what it still has
        server.rules([on_caller("friday").says("I can only tell you our opening hours now"),
                      on_caller("thanks").says("you are welcome")])
    stages = [Stage("schedule", "Offer slots.", tools=[book_slot, opening_hours], exits=["wrap_up"]),
              Stage("wrap_up", "Only talk about the opening hours.", tools=[opening_hours], expect=mentions("opening hours"))]
    async with over(server, monkeypatch, tools=[book_slot, opening_hours], stages=stages) as call:
        await call.caller.quiet(for_s=1.0)
        assert call.session.stages.go("wrap_up").moved
        await call.caller.quiet(for_s=1.0)
        (update,) = call.frames("contextUpdate")
        assert "Only talk about the opening hours." in json.dumps(update)
        declared = update["contextUpdate"]["tools"]["tools"][0]["functionDeclarations"]
        assert [item["name"] for item in declared] == ["opening_hours"]
        notes = [frame for frame in call.frames("clientContent") if "Stage: wrap_up" in json.dumps(frame)]
        assert len(notes) == 1 and notes[0]["clientContent"]["turnComplete"] is False
        await call.caller.says("then friday please")
        await call.caller.quiet(for_s=6.0)
        await call.caller.says("thanks a lot")
        await call.caller.quiet(for_s=6.0)
    stage = [receipt for receipt in call.session.report().receipts if receipt.verb == "stage"]
    if ignored:
        assert ran == [] and [event.name for event in call.of(ToolDenied)] == ["book_slot"]
        assert [event.stage for event in call.of(StageNotApplied)] == ["wrap_up"]
        assert len(call.frames("contextUpdate")) == 2, "sent once more, and only once"
        assert ReceiptState.OBSERVED not in {receipt.state for receipt in stage}
    else:
        assert call.of(StageNotApplied) == [] and len(call.frames("contextUpdate")) == 1
        assert stage[-1].state is ReceiptState.OBSERVED, stage[-1].why


async def test_bidi_go_away_rollover(monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeBidiServer(faults=[Fault("go_away", at_s=16.0, ms=20_000)])
    desk = ScriptedBrain(Wait(3.0), Answer("Friday at three is free."), Wait(3.0), Answer("Monday at nine is free."))
    async with over(server, monkeypatch, agent=desk, greeting="Welcome to Bright Dental, how can I help?") as call:
        await call.caller.hears("how can I help")
        await call.caller.says("is friday free")
        await call.caller.hears("friday at three is free")
        await call.caller.quiet(for_s=12.0)
        assert [event.how for event in call.of(LinkRestored)] == ["resume"] and call.of(LinkLost) == []
        await call.caller.says("and is monday free")
        await call.caller.hears("monday at nine is free")
        await call.caller.quiet(for_s=2.0)
    first, second = call.frames("setup")
    assert first["setup"]["sessionResumption"] == {} and second["setup"]["sessionResumption"]["handle"] in server.handles
    after = [next(iter(frame)) for frame in call.frames()[call.frames().index(second) + 1:]]
    assert after.index("contextUpdate") < after.index("toolResponse"), "a handle brings back the old setup: the current one is sent"
    assert call.heard.count("Welcome") == 1
    assert_every_answer_told(call.session)


async def test_bidi_refused_message_is_not_sent_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """The one call here with a refusal: the server closes with 1007 on a message of ours."""
    server = FakeBidiServer(faults=[Fault("reject_op")])
    async with over(server, monkeypatch, refusals=1) as call:
        await call.caller.quiet(for_s=1.0)
        receipt = await call.session.steer.tell("The three o'clock slot just opened.")
        assert receipt.state is ReceiptState.REFUSED and not receipt.proven
        await call.caller.quiet(for_s=5.0)
        assert len(server.calls) == 2, "one new connection"
        assert (await call.session.steer.tell("Friday is free too.")).proven
    assert json.dumps(call.frames()).count("The three o'clock slot just opened.") == 1


# ---- gemini-live-duplex-1 on Live Interactions -------------------------------------------------------------------
@pytest.mark.parametrize("speaker", [None, spoken])
async def test_duplex_runs_the_agent_from_the_transcript(speaker: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    server = FakeLiveInteractionsServer([on_caller("friday").claims("I have updated that for you")], batches=True)
    desk = ScriptedBrain(Call("book_slot", day="friday"), Answer("Friday at three is still free."))
    async with over(server, monkeypatch, agent=desk, speaker=speaker, tool_rules={"book_slot": ToolRule()}) as call:
        await call.caller.says("please book me for friday")
        await call.caller.quiet(for_s=12.0)
    assert call.frames("function_result") == [], "the voice claimed it and called nothing"
    assert len(desk.tasks) == 1 and "please book me for friday" in desk.tasks[0].request
    assert_task(call.session, "t1", origin="transcript", told="gave_up" if speaker is None else "heard")
    assert [event.name for event in call.of(ToolDenied)] == ["book_slot"] and call.of(ToolFinished) == []
    assert ("Friday at three is still free" in call.heard) is (speaker is not None)
    assert call.session.report().handoffs.false_claims == 1


async def test_duplex_answer_goes_back_on_an_open_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call that does come is adopted by the task of the same words, and is the way back."""
    desk = ScriptedBrain(Wait(0.5), Answer("Friday at three is free."))
    async with over(FakeLiveInteractionsServer(), monkeypatch, agent=desk) as call:
        await call.caller.says("is friday free")
        await call.caller.hears("friday at three is free")
        await call.caller.quiet(for_s=2.0)
    assert len(desk.tasks) == 1 and len(call.session.report().tasks) == 1
    (result,) = call.frames("function_result")
    assert result["is_error"] is False and "Friday at three is free." in json.dumps(result["result"])
    assert_every_answer_told(call.session)


async def test_duplex_refuses_every_text_verb(monkeypatch: pytest.MonkeyPatch) -> None:
    async with over(FakeLiveInteractionsServer(), monkeypatch) as call:
        await call.caller.quiet(for_s=1.0)
        steer, before = call.session.steer, len(call.frames())
        receipts = [steer.note("The caller is a member."), steer.guide("Speak slowly."), steer.tell("The slot is free."),
                    steer.say("Read this.", exact="checked"), steer.correct("Refunds need a manager.")]
        for receipt in receipts:
            await receipt
            assert receipt.state is ReceiptState.REFUSED and "E403" in receipt.why, receipt.why
        assert (await steer.say(await spoken("This call is recorded"))).proven, "our own audio needs no text channel"
        assert len(call.frames()) == before, "nothing was tried on the wire"
    assert_heard(call.session, "This call is recorded")


@pytest.mark.parametrize("broken", [False, True])
async def test_duplex_reconnects(broken: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """After requires_reconnection the same interaction is joined again. broken: after a 1007 a new one is made."""
    server = FakeLiveInteractionsServer([on_caller("hello").says("good morning"), on_caller("there").says("yes I am here")],
                                        faults=[] if broken else [Fault("go_away", at_s=6.0, ms=500)])
    async with over(server, monkeypatch, refusals=int(broken)) as call:
        await call.caller.says("hello")
        await call.caller.hears("good morning")
        await call.caller.quiet(for_s=2.0)
        if broken:
            await server.sock.close(1007, "fake: the interaction is broken")
        await call.caller.quiet(for_s=4.0)
        await call.caller.says("are you there")
        await call.caller.hears("yes I am here")
        starts = [frame for frame in call.frames("interaction.create", "interaction.connect")]
    if broken:
        assert [frame["event_type"] for frame in starts] == ["interaction.create"] * 2 and len(server.interactions) == 2
        assert starts[1]["input_mode"] == "silent" and "good morning" in json.dumps(starts[1]["input"])
    else:
        assert starts[0]["event_type"] == "interaction.create" and starts[1:], "it was joined again"
        assert {(frame["event_type"], frame["id"]) for frame in starts[1:]} == {("interaction.connect", *server.interactions)}
