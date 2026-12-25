"""Greeting, goodbye, teardown, slow consumers: T44, T45, T46, T48."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from easyv2v import Answer, Clip, Receipt, ReceiptState, Session, SessionReport, tool
from easyv2v.events import AssistantText, Event, GreetingMissed, SessionEnded
from easyv2v.testing import (
    Call as Use,
    Caller,
    Fault,
    ScriptedBrain,
    ScriptedVoiceModel,
    on_caller,
    on_tell,
    vox,
)
from easyv2v.transports import MemoryTransport
from easyv2v.transports.protocol import CallerAudio
from tests.e2e._kit2 import BIDI, LIVE, Call, calling, clip, story

pytestmark = pytest.mark.virtual_time

GREETING = "Welcome to the shop, how can I help?"


async def _speaker(text: str) -> Clip:
    return clip(text)


async def _settled(receipt: Receipt) -> Receipt:
    return await receipt


# ---- T44 ----
@pytest.mark.parametrize("speaks", [True, False], ids=["speaker", "no_speaker"])
@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_greeting_retry_then_clip_fallback(like: str, speaks: bool, tmp_path: Path) -> None:
    """Asked twice, 3 s apart, the voice stays silent. Then our own audio greets, if there is any."""
    model = ScriptedVoiceModel([on_tell("welcome").ignores().always()], like=like)
    async with calling(tmp_path, model, greeting=GREETING, speaker=_speaker if speaks else None) as call:
        if speaks:
            assert 5.5 <= call.at(await call.caller.hears("welcome")) <= 7.5
        await call.caller.quiet(for_s=10.0)
    asked = [record["t"] for record in call.sent("request_speech") if "Welcome to the shop" in str(record["data"])]
    assert len(asked) == 2 and 2.9 <= asked[1] - asked[0] <= 3.3
    assert call.caller.heard_text == (GREETING if speaks else "")
    missed = call.events(GreetingMissed)
    assert [event.attempts for event in missed] == ([] if speaks else [2])


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_greeting_retry_then_clip_fallback_is_cancelled_by_the_caller(like: str, tmp_path: Path) -> None:
    model = ScriptedVoiceModel([on_tell("welcome").ignores(), on_caller("open").says("We are open until five.")], like=like)
    async with calling(tmp_path, model, greeting=GREETING, speaker=_speaker) as call:
        await call.caller.quiet(for_s=1.0)
        await call.caller.says("are you open")
        await call.caller.hears("open until five")
        await call.caller.quiet(for_s=10.0)
    assert call.caller.heard_text == "We are open until five."
    assert len([record for record in call.sent() if "Welcome to the shop" in str(record["data"])]) == 1
    assert call.events(GreetingMissed) == []


# ---- T45 ----
@pytest.mark.parametrize("like", [LIVE, BIDI])
@pytest.mark.parametrize("recorded", [False, True], ids=["voice", "clip"])
async def test_end_call_waits_for_goodbye_heard(like: str, recorded: bool, tmp_path: Path) -> None:
    goodbye = "Thank you for calling the shop, have a lovely day and goodbye."
    async with calling(tmp_path, ScriptedVoiceModel(like=like), Caller(phone=True)) as call:
        await call.caller.quiet(for_s=1.0)
        call.session.end_call(after=clip(goodbye) if recorded else goodbye, reason="done")
        last_word_at = call.at(await call.caller.hears("and goodbye"))
        report = await call.session.wait_closed()
    line = call.caller.transport
    assert isinstance(line, MemoryTransport) and [name for name, _ in line.performed] == ["hangup"]
    assert call.caller.heard_text == goodbye and report.reason
    ended_at = call.events(SessionEnded)[0].at
    assert 0.59 <= ended_at - last_word_at <= 2.0, "the word itself (0.3 s) and 0.3 s"


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_end_call_waits_for_goodbye_heard_and_the_caller_can_stop_it(like: str, tmp_path: Path) -> None:
    model = ScriptedVoiceModel([on_caller("one more").says("Of course, what else?")], like=like)
    async with calling(tmp_path, model, Caller(phone=True), idle=None) as call:
        await call.caller.quiet(for_s=1.0)
        call.session.end_call(after="Thank you for calling the shop, have a lovely day and goodbye.")
        await call.caller.hears("calling the")
        await call.caller.says("one more thing please", over=True)
        await call.caller.hears("what else")
        await call.caller.quiet(for_s=15.0)
        line = call.caller.transport
        assert isinstance(line, MemoryTransport) and line.performed == [] and not line.closed
        assert not call.events(SessionEnded)


async def test_end_call_waits_for_goodbye_heard_for_12_s_at_most(tmp_path: Path) -> None:
    model = ScriptedVoiceModel([on_tell("goodbye").ignores().always()], like=LIVE)
    async with calling(tmp_path, model, Caller(phone=True)) as call:
        await call.caller.quiet(for_s=1.0)
        asked_at = call.now
        call.session.end_call(after="Goodbye for now, my friend.")
        await call.session.wait_closed()
    line = call.caller.transport
    assert isinstance(line, MemoryTransport) and [name for name, _ in line.performed] == ["hangup"]
    assert 11.9 <= call.events(SessionEnded)[0].at - asked_at <= 13.0 and call.caller.heard_text == ""


# ---- T46 ----
async def test_stop_from_inside_tool_during_clip_during_connect(tmp_path: Path) -> None:
    """In a tool: the stop returns there, and so does everybody who waits for the call."""
    reports: list[SessionReport] = []
    order: list[str] = []
    sessions: list[Session] = []

    @tool
    async def leave() -> str:
        """End everything."""
        reports.append(await sessions[0].stop())
        order.append("tool")
        return "gone"

    model = ScriptedVoiceModel(like=LIVE)
    async with calling(tmp_path, model, agent=ScriptedBrain(Use("leave"), Answer("Never said.")), tools=[leave]) as call:
        sessions.append(call.session)
        held = call.session.steer.note("The shop closes at five.")
        waiters = [asyncio.ensure_future(_settled(held)), asyncio.ensure_future(call.session.wait_closed())]
        await call.caller.says("please book me for friday")
        spoken_at = call.now
        await asyncio.wait_for(asyncio.gather(*waiters), 30.0)
        await call.until(lambda: order, "the tool goes on", limit_s=5.0)
        assert call.now - spoken_at <= 10.0
        late = call.session.steer.tell("Too late.")
        assert late.state is ReceiptState.REFUSED and "E408" in str(late.plan.refusal)
    assert len(reports) == 1 and call.report.tasks[0].status.value in ("done", "stopped", "failed")
    assert all(receipt.state not in (ReceiptState.HELD, ReceiptState.SENT, ReceiptState.ACKED) for receipt in call.report.receipts)
    assert len(call.events(SessionEnded)) == 1


async def test_stop_from_inside_tool_during_clip_during_connect_during_a_clip(tmp_path: Path) -> None:
    async with calling(tmp_path, ScriptedVoiceModel(like=LIVE)) as call:
        long = call.session.steer.say(clip(story(44), "long"), when="now")
        await call.caller.hears("three four")
        stopped_at = call.now
        short = call.session.steer.say(clip("Never played."))
        stopping = [asyncio.ensure_future(call.session.stop()) for _ in range(2)]
        await asyncio.wait_for(asyncio.gather(_settled(long), _settled(short), *stopping), 30.0)
        assert call.now - stopped_at <= 12.0, "10 s for the recording, and then the rest"
    assert not long.proven and not short.proven and "Never played" not in call.caller.heard_text
    assert "twenty" in call.caller.heard_text, "a graceful stop lets it be heard for 10 s"


async def test_stop_from_inside_tool_during_clip_during_connect_by_force_during_a_clip(tmp_path: Path) -> None:
    async with calling(tmp_path, ScriptedVoiceModel(like=LIVE)) as call:
        receipt = call.session.steer.say(clip(story(30), "long"), when="now")
        await call.caller.hears("three four")
        stopped_at = call.now
        await call.session.stop(force=True)
        assert call.now - stopped_at <= 1.0 and receipt.settled and not receipt.proven


async def test_stop_from_inside_tool_during_clip_during_connect_during_the_connect(tmp_path: Path) -> None:
    before = asyncio.all_tasks()
    session = Session(model=ScriptedVoiceModel(like=LIVE, faults=[Fault("slow_start", ms=8_000)]), transport=Caller().transport,
                      journal=tmp_path / "call.jsonl")
    starting = asyncio.ensure_future(session.start())
    await asyncio.sleep(1.0)
    zero, held = asyncio.get_running_loop().time(), session.steer.note("The shop closes at five.")
    await asyncio.wait_for(session.stop(), 5.0)
    await asyncio.wait_for(_settled(held), 1.0)
    await asyncio.wait([starting], timeout=5.0)
    assert starting.done() and asyncio.get_running_loop().time() - zero <= 5.0
    starting.exception() if not starting.cancelled() else None
    await asyncio.sleep(0.1)
    assert asyncio.all_tasks() - before <= {starting}


# ---- T48 ----
async def _story_call(folder: Path, consumer: str) -> tuple[list[tuple[float, bytes]], int]:
    """Plays one story and returns every stretch of audio with its time, and how many events the consumer had read."""
    read = 0
    async with calling(folder, ScriptedVoiceModel([on_caller("tell me").says(story(44))], like=LIVE)) as call:
        async def slowly(_: Event) -> None:
            nonlocal read
            read += 1
            await asyncio.sleep(20.0)

        if consumer == "handler":
            call.session.subscribe(AssistantText, slowly)
        elif consumer == "iterator":
            call.session.events(maxsize=4)                 # nobody ever reads it
        zero = asyncio.get_running_loop().time()
        await call.caller.says("tell me everything")
        await call.caller.hears("whiskey")
        await call.caller.quiet(for_s=1.0)
        line = call.caller.transport
        assert isinstance(line, MemoryTransport)
        runs = [(round(run.at - zero, 6), pcm) for run, pcm, _ in line.played_runs()]
    return runs, read


@pytest.mark.parametrize("consumer", ["handler", "iterator"])
async def test_slow_subscriber_and_stalled_uplink(consumer: str, tmp_path: Path) -> None:
    plain, _ = await _story_call(tmp_path, "")
    slow, read = await _story_call(tmp_path, consumer)
    assert slow == plain and len(plain[0][1]) > 0, "the same samples at the same times"
    assert consumer == "iterator" or 1 <= read <= 2


async def test_slow_subscriber_and_stalled_uplink_when_the_caller_audio_stops(tmp_path: Path) -> None:
    """The network eats 8 s of the caller's audio in the middle of a sentence. The voice gets silence in its place:
    assert_done() fails on an input gap of 5 s, and the turn ends as after any pause."""
    model = ScriptedVoiceModel([on_caller("tell me").says("Which one do you mean?")], like=LIVE)
    async with calling(tmp_path, model) as call:
        await _half_a_sentence(call, "tell me about everything you have")
        await call.caller.hears("which one do you mean")
        await call.caller.quiet(for_s=8.0)
    said = [turn.text for turn in call.report.turns if turn.who == "caller"]
    assert said and said[0].startswith("tell me")


async def _half_a_sentence(call: Call, text: str) -> None:
    line = call.caller.transport
    assert isinstance(line, MemoryTransport)
    await line.opened.wait()
    pcm, size = vox.encode(text, line.input_format), line.input_format.bytes_for(20)
    for at in range(0, len(pcm) * 2 // 3, size):
        await asyncio.sleep(0.02)
        line.feed(CallerAudio(pcm[at:at + size]))

