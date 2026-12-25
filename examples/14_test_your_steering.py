"""Test what you enforce, offline: the real app and engine, a scripted voice and caller, and a virtual clock.

    python -m pytest examples/14_test_your_steering.py                         # no key
    python examples/14_test_your_steering.py --scripted                        # the same tests, without pytest
    export OPENAI_API_KEY=... && python examples/14_test_your_steering.py      # talk to the app: needs easyv2v[local,aec]

These tests prove that steering was delivered and enforced. They never prove that a real model complies.
"""

import sys

from easyv2v import Answer, ReceiptState, Stage, ToolRule, VoiceApp
from easyv2v.testing import (
    Call,
    ScriptedBrain,
    assert_every_answer_told,
    assert_no_added_delay,
    on_caller,
    on_tell,
    rehearse,
)


async def desk(request: str) -> str:
    """Your agent. The tests put a scripted one in its place."""
    return "The desk is closed today."


app = VoiceApp("You are the receptionist for Bright Dental.", agent=desk, agent_can=["book an appointment"],
               tool_rules={"book_slot": ToolRule(confirm="Shall I book {day}?")},
               stages=[Stage("verify", "Ask for the caller's name first.", exits=["schedule"]),
                       Stage("schedule", "Offer the earliest slot.", tools=["book_slot"])])


def test_booking_is_refused_before_verification() -> None:
    eager = ScriptedBrain(Call("book_slot", day="tomorrow"), Answer("That is not possible yet."))
    # obedience=0.0: the voice ignores every instruction. What still holds is enforced
    with rehearse(app, agent=eager, script=[on_caller("book").hands_off()], obedience=0.0) as call:
        call.caller_says("Just book me tomorrow at two")
        call.run_until_quiet()
        assert call.tool("book_slot").denied and call.tool("book_slot").ran == 0
        assert not call.voice_said("booked")
        assert call.report.latency.first_word.within(2_000)


def test_a_promise_without_a_handoff_is_recovered() -> None:
    agent = ScriptedBrain(Answer("The refund is approved."))
    with rehearse(app, agent=agent, script=[on_caller("refund").promises("Sure, let me check that.")]) as call:
        call.caller_says("I would like a refund for order seven")
        call.run_until_quiet()
        assert call.voice_said("refund is approved")
        assert call.report.handoffs.recovered == 1
        assert_every_answer_told(call)
        assert_no_added_delay(call)                        # recovery cost the ordinary turn nothing


def test_acknowledged_is_not_spoken() -> None:
    with rehearse(app, script=[on_tell("3 pm").ignores().always()]) as call:
        receipt = call.settle(call.session.steer.tell("The 3 pm slot just opened."))
        assert receipt.state is ReceiptState.FAILED and receipt.attempts == 2


if __name__ == "__main__":
    if "--scripted" in sys.argv:
        for name, test in list(globals().items()):
            if name.startswith("test_"):
                test()
                print("passed:", name)
    else:
        app.run("local")
