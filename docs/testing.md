# Testing

**How do I test steering with no key and no microphone?**

With `rehearse()`: your real app and the real engine, with a scripted voice, a scripted caller and a clock that jumps. **A scripted
voice proves that your steering was delivered and enforced. It never proves that a real model complies.**

```python
# test_desk.py
from easyv2v import Answer, ReceiptState, Stage, ToolRule, VoiceApp
from easyv2v.testing import Call, ScriptedBrain, assert_every_answer_told, on_caller, on_tell, rehearse


async def desk(request: str) -> str:
    return "The desk is closed today."


app = VoiceApp("You are the receptionist for Bright Dental.", agent=desk, agent_can=["book an appointment"],
               tool_rules={"book_slot": ToolRule(confirm="Shall I book {day}?")},
               stages=[Stage("verify", "Ask for the caller's name first.", exits=["schedule"]),
                       Stage("schedule", "Offer the earliest slot.", tools=["book_slot"])])


def test_booking_is_refused_before_verification() -> None:
    eager = ScriptedBrain(Call("book_slot", day="tomorrow"), Answer("That is not possible yet."))
    with rehearse(app, agent=eager, script=[on_caller("book").hands_off()], obedience=0.0) as call:
        call.caller_says("Just book me tomorrow at two")
        call.run_until_quiet()
        assert call.tool("book_slot").denied and call.tool("book_slot").ran == 0


def test_a_promise_without_a_handoff_is_recovered() -> None:
    agent = ScriptedBrain(Answer("The refund is approved."))
    with rehearse(app, agent=agent, script=[on_caller("refund").promises("Sure, let me check that.")]) as call:
        call.caller_says("I would like a refund for order seven")
        call.run_until_quiet()
        assert call.voice_said("refund is approved")
        assert call.report.handoffs.recovered == 1
        assert_every_answer_told(call)


def test_a_line_that_the_voice_ignores_is_reported() -> None:
    with rehearse(app, script=[on_tell("3 pm").ignores().always()]) as call:
        receipt = call.settle(call.session.steer.tell("The 3 pm slot just opened."))
        assert receipt.state is ReceiptState.FAILED
```

Use it in a plain function, not in an `async def`: it runs its own loop. If your agent calls a live text model, pass a scripted one as
`agent=`; otherwise `rehearse()` refuses to start (E116).

## The most useful test

Run each rule once with `obedience=0.0`. The voice then ignores every instruction. What still holds is enforced by your code. What no
longer holds was only a request, and a real model may ignore it as well.

## Script the voice

| When | Then |
|---|---|
| `on_start()`, `on_caller("refund")`, `on_tell("3 pm")`, `on_guide()`, `on_note()`, `on_answer()`, `on_stop_order()`, `on_silence(8)`, `at(12.5)` | `.says("...")`, `.hands_off()`, `.promises("...")`, `.claims("...")`, `.ignores()` |

A rule works once; add `.always()` to repeat it. Without a rule the scripted voice behaves sensibly. By default it imitates your app's
model, with the faults that people have reported; `like="gemini/gemini-live-1"` imitates another one. `faults=[Fault("late_ack")]` adds
faults of the connection.

## Drive the caller, read the result

| On `call` | |
|---|---|
| `caller_says("...")`, `caller_says("...", over=True)`, `caller_hums()` | speak, talk over the voice, say "mm-hm" |
| `run_until_quiet()`, `run_for(3)`, `run_until(lambda call: ...)` | let time pass |
| `voice_said("booked")`, `voice_claimed("booked")` | what the caller heard; what the voice generated, heard or not |
| `tool("book_slot")` | `.asked`, `.ran`, `.denied`, `.reasons` |
| `settle(receipt)`, `events(StageChanged)`, `report`, `timeline()` | everything else |

`easyv2v.testing` also has assertions such as `assert_tool_denied`, `assert_steer_latency` and `assert_no_added_delay`. They accept a
`call` or a saved report.

In an async test, mark it `@pytest.mark.virtual_time` and use `Caller` with your own `Session`; the marker comes with the package.
[Example 11](../examples/11_own_session.py) shows the pair.

## A real model

`run_scenario(fn, n=20, grade=...)` runs one scenario many times and returns the pass rate with a 95% interval. Use it with your own key:
one good call says little about a voice model. The [probes](models.md#run-the-probes) measure what the engine assumes. None has been
run yet.
