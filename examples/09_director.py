"""Directors watch the call off the audio path and steer it: a plain rule, and an agent that reviews.

    export OPENAI_API_KEY=... && python examples/09_director.py      # needs easyv2v[local,aec]
    python examples/09_director.py --scripted                        # no key: a scripted voice and caller
"""

import json
import sys

from easyv2v import Action, ConversationView, DirectorPolicy, GoToStage, Guide, Stage, VoiceApp, agent_director


def pace(view: ConversationView) -> Action | None:
    """Rules are a director too. A plain function, sync or async; no model needed."""
    if len(view.turns) > 12:
        return Guide("Start wrapping up politely.", key="wrap_up")
    if view.stage == "help" and "furious" in view.last_caller.lower():
        return GoToStage("escalate", reason="caller upset")
    return None                                            # the normal answer


async def reviewer(request: str) -> str:
    """Stands in for a text agent of yours, from any framework. It gets the call so far and replies with one action."""
    if "chest pain" in request.split("Caller:")[-1]:
        return json.dumps({"action": "tell", "text": "For chest pain, please call the emergency number now."})
    return json.dumps({"action": "none"})


app = VoiceApp(
    "You are the receptionist for a clinic.",
    stages=[Stage("help", "Answer questions about the clinic.", exits=["escalate"]),
            Stage("escalate", "Apologise and say a person will call back.")],
    directors=[pace, agent_director(reviewer, "Flag missed safety questions. Usually do nothing.",
                                    policy=DirectorPolicy(min_interval_s=5))],
)


def scripted() -> None:
    from easyv2v.events import DirectorActed, StageChanged
    from easyv2v.testing import on_caller, rehearse

    with rehearse(app, script=[on_caller("opening hours").says("We are open nine to five."),
                               on_caller("chest pain").says("I see."), on_caller("furious").says("I am sorry.")]) as call:
        for line in ("What are your opening hours?", "I also have chest pain", "I am furious about the long wait"):
            call.caller_says(line)
            call.run_until_quiet()
        for event in call.events(DirectorActed):
            print(f"{event.director}: {', '.join(event.actions)}")
        print("stages:", " -> ".join(event.after for event in call.events(StageChanged)))
        for receipt in call.report.receipts:
            if receipt.verb == "tell":
                print("the reviewer's line:", receipt.state)
        print(f"delay added to replies: {call.report.latency.added_hold.max_ms} ms")


if __name__ == "__main__":
    scripted() if "--scripted" in sys.argv else app.run("local")
