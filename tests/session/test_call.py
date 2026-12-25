"""Greeting, idle line, limits and goodbye (6.11)."""

from __future__ import annotations

import asyncio

import pytest

from easyv2v.events import DeadAir, GreetingMissed, SessionEnded
from easyv2v.models import protocol as p
from easyv2v.profiles import IdlePolicy, Limits
from easyv2v.steering.directives import GreetingLine, IdleLine, Say, Tell
from easyv2v.steering.receipts import Receipt, ReceiptState
from easyv2v.steering.stages import Stage
from tests.session.kit import EPOCH_S, Call, calling, make_call, speaker
from tests.support import make_clip

pytestmark = pytest.mark.virtual_time

HELLO = "Hello, this is Bright Dental."
PHONE = {"phone": True}


def receipts(call: Call, kind: type) -> list[Receipt]:
    return [item for item in call.core.parts.receipts._receipts.values() if type(item.directive) is kind]


async def test_greeting_deadline_retry_fallback() -> None:
    async with calling(greeting=HELLO, speaker=speaker) as call:         # never a sound: our own audio in the end
        assert len(call.ops(p.RequestSpeech)) == 1
        await asyncio.sleep(2.95)
        assert len(call.ops(p.RequestSpeech)) == 2                        # one retry at 3 s
        await asyncio.sleep(3.0)
        assert len(call.ops(p.RequestSpeech)) == 2
        await asyncio.sleep(2.5)
        assert call.played == HELLO and not call.got(GreetingMissed)
        assert receipts(call, Say)[0].state is ReceiptState.ENFORCED
    async with calling(greeting=HELLO) as call:                           # and without speaker=: the event
        await asyncio.sleep(6.1)
        assert [event.attempts for event in call.got(GreetingMissed)] == [2]
        assert receipts(call, GreetingLine)[0].settled
    async with calling(greeting=HELLO) as call:                           # any words of three or more will do
        await asyncio.sleep(1.0)
        call.voice.say("Bright Dental how can I help")
        await asyncio.sleep(8.0)
        assert len(call.ops(p.RequestSpeech)) == 1 and not call.got(GreetingMissed)
        assert receipts(call, GreetingLine)[0].state is ReceiptState.OBSERVED


async def test_a_short_greeting_is_heard_by_its_own_length() -> None:
    async with calling(greeting="Hello there.") as call:
        await asyncio.sleep(0.5)
        call.voice.say("hello there")
        await asyncio.sleep(4.0)
        greeting, = receipts(call, GreetingLine)
        assert greeting.proven and len(call.ops(p.RequestSpeech)) == 1


async def test_a_greeting_that_waits_for_other_speech_is_not_forgotten() -> None:
    for greets in (True, False):
        call = make_call(greeting=HELLO)
        call.session.steer.tell("Mind the wet floor.")                    # as an on_session handler does
        await call.session.start()
        call.voice.begin()
        await asyncio.sleep(0.5)
        call.voice.say("mind the wet floor in the hall today please")
        await asyncio.sleep(1.0)
        greeting, = receipts(call, GreetingLine)
        assert greeting.state is ReceiptState.HELD
        left = await call.until(lambda: greeting.timing.sent is not None)
        await asyncio.sleep(2.5)                                          # the 3 s count from here
        assert greeting.record().attempts == 1
        if greets:
            call.voice.say("Bright Dental how can I help")
        await asyncio.sleep(left + 6.5 - call.now)
        assert greeting.proven is greets and [event.attempts for event in call.got(GreetingMissed)] == ([] if greets else [2])
        await call.session.stop(force=True)
        call.voice.end()


async def test_a_session_that_starts_late_on_the_clock_is_not_idle() -> None:
    await asyncio.sleep(100.0)
    call = make_call(idle=IdlePolicy(after_s=8.0), limits=Limits(idle_close_s=20.0), transport_options=PHONE)
    await call.session.start()
    call.voice.begin()
    await asyncio.sleep(3.0)
    assert not receipts(call, IdleLine) and not call.got(DeadAir) and not call.transport.performed
    assert not call.core.closing
    await call.session.stop(force=True)
    call.voice.end()


async def test_caller_speaking_first_cancels_the_greeting() -> None:
    async with calling(greeting=HELLO, speaker=speaker) as call:
        await asyncio.sleep(1.0)
        await call.caller.says("hello is anyone there")
        await asyncio.sleep(8.0)
        assert len(call.ops(p.RequestSpeech)) == 1 and not receipts(call, Say) and not call.got(GreetingMissed)


async def test_clip_greeting_is_played_by_us_and_seeded() -> None:
    clip = make_clip("this call is recorded")
    async with calling(greeting=clip) as call:
        await asyncio.sleep(3.0)
        assert call.played == "this call is recorded" and call.session.view.heard(clip)
        assert "this call is recorded" in call.session.view.transcript()
        assert not call.ops(p.RequestSpeech)


async def test_duplex_greeting_is_in_the_start_prompt() -> None:
    async with calling("gemini/gemini-live-duplex-1", greeting=HELLO) as call:
        assert "Bright Dental" in call.link.setup.instructions
        assert not call.ops(object)
        await asyncio.sleep(call.row.behaviour.greeting_deadline_s.value + 0.1)
        assert [event.attempts for event in call.got(GreetingMissed)] == [1]          # nothing can be sent again


async def test_idle_policy_caps() -> None:
    stage = Stage("verify", idle_prompt="Ask for the name again.")
    async with calling(idle=IdlePolicy(after_s=5.0, max_prompts=2), transport_options=PHONE, stages=[stage]) as call:
        await asyncio.sleep(5.0)
        first, = receipts(call, IdleLine)
        assert isinstance(first.directive, IdleLine) and "Ask for the name again." in first.directive.text
        call.voice.say("are you still there")
        await asyncio.sleep(2.0)
        await call.caller.says("yes one moment")                          # the count begins again
        await asyncio.sleep(5.5)
        assert len(receipts(call, IdleLine)) == 2
        await asyncio.sleep(5.0)
        assert len(receipts(call, IdleLine)) == 3 and not receipts(call, Tell)
        await asyncio.sleep(5.0)
        goodbye, = receipts(call, Tell)                                   # two prompts without an answer: goodbye
        assert isinstance(goodbye.directive, Tell) and goodbye.directive.key == "goodbye"
        call.voice.say("goodbye then")
        report = await call.session.wait_closed()
        assert report.reason == "idle" and call.transport.performed == [("hangup", {})]


async def test_idle_is_quiet_while_the_agent_works_or_the_caller_talks() -> None:
    async with calling(idle=IdlePolicy(after_s=5.0)) as call:
        call.caller.starts()
        await asyncio.sleep(12.0)
        assert not receipts(call, IdleLine)


async def test_limits_close_a_call_nobody_uses() -> None:
    async with calling(limits=Limits(call_s=3600.0, idle_close_s=20.0)) as call:
        await call.session.wait_closed()
        assert call.now - EPOCH_S == pytest.approx(20.0, abs=1.0)
        assert call.got(SessionEnded)[0].reason == "idle"
    async with calling(limits=Limits(call_s=30.0, idle_close_s=None)) as call:
        started = call.now
        await call.session.wait_closed()
        assert call.now - started == pytest.approx(30.0, abs=1.0)
        assert call.got(SessionEnded)[0].reason == "call_limit"


async def test_end_call_waits_for_heard() -> None:
    async with calling(transport_options=PHONE) as call:
        call.session.end_call(after="Goodbye, and thank you!", reason="done")
        await asyncio.sleep(1.0)
        assert not call.transport.closed
        call.voice.say("goodbye and thank you")
        spoken = call.now + 1.2
        report = await call.session.wait_closed()
        assert call.transport.performed == [("hangup", {})]
        assert call.played == "goodbye and thank you"
        assert spoken + 0.3 <= call.now <= spoken + 1.5
        assert report.reason == "done"
    async with calling(transport_options=PHONE) as call:                  # never said: 12 s
        started = call.now
        call.session.end_call(after="Goodbye!")
        await call.until(lambda: call.transport.closed)
        assert call.now - started == pytest.approx(12.0, abs=0.1)
    async with calling(transport_options=PHONE) as call:                  # said late, after its check had given up
        call.session.end_call(after="Goodbye!")
        await asyncio.sleep(6.0)
        call.voice.say("goodbye and thank you")
        await asyncio.sleep(1.2)
        assert not call.transport.closed
        await call.until(lambda: call.transport.closed, within=2.0)
        assert call.played == "goodbye and thank you"
    async with calling(transport_options=PHONE) as call:                  # a caller who goes on talking stops it
        call.session.end_call(after="Goodbye!")
        await asyncio.sleep(0.5)
        call.voice.say("goodbye")
        await asyncio.sleep(0.2)
        await call.caller.says("oh and one more question")
        await asyncio.sleep(15.0)
        assert not call.transport.closed
    async with calling(transport_options=PHONE) as call:                  # "bye" does not
        call.session.end_call(after=make_clip("goodbye then"))
        await asyncio.sleep(0.3)
        await call.caller.says("bye bye")
        await call.until(lambda: call.transport.closed, within=13.0)


async def test_farewell_backstop_on_phones() -> None:
    for phone in (True, False):
        async with calling(transport_options={"phone": phone}) as call:
            await call.caller.says("thanks goodbye")
            await asyncio.sleep(0.8)
            call.voice.say("goodbye")
            await asyncio.sleep(3.0)
            assert not call.transport.closed
            await asyncio.sleep(2.0)
            assert call.transport.closed is phone
