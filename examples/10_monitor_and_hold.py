"""Monitors check what the voice says. "observe" costs no delay and corrects; "hold" costs a delay and prevents.

    export OPENAI_API_KEY=... && python examples/10_monitor_and_hold.py      # needs easyv2v[local,aec]
    python examples/10_monitor_and_hold.py --scripted                        # no key: a voice that breaks the rule twice
"""

import re
import sys

from easyv2v import Block, Correct, Monitor, Speech, Stage, VoiceApp


def no_guarantees(speech: Speech) -> Block | None:
    if re.search(r"\bguarantee", speech.text, re.I):
        return Block("promised a guarantee", then=Correct("Delivery dates are estimates. Say so."))
    return None


app = VoiceApp(
    "You are the voice of a furniture shop.",
    stages=[Stage("chat", "Answer questions.", exits=["quote"]), Stage("quote", "Give the quote.")],
    monitors=[
        Monitor(no_guarantees, name="no_guarantees"),                                                   # part may be heard
        Monitor(no_guarantees, name="quote_guard", mode="hold", arm_if=lambda view: view.stage == "quote"),    # prevents
    ],
)


def scripted() -> None:
    from easyv2v.events import MonitorTripped
    from easyv2v.testing import on_caller, rehearse

    banned = "We guarantee delivery on Friday, no question about it."
    for stage in ("chat", "quote"):
        with rehearse(app, script=[on_caller("when").says(banned)]) as call:
            if stage == "quote":
                call.session.stages.go("quote")
            call.caller_says("When will it arrive?")
            call.run_until_quiet()
            tripped = call.events(MonitorTripped)[0]
            print(f"in {stage}: tripped, {tripped.escaped_ms:.0f} ms of the sentence escaped")
            print("  the caller heard:", call.caller.heard_text)
            print(f"  delay added to the replies: up to {call.report.latency.added_hold.max_ms:.0f} ms")


if __name__ == "__main__":
    scripted() if "--scripted" in sys.argv else app.run("local")
