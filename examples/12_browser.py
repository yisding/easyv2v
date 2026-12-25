"""Serve the voice to web pages: one Session per visitor. The visitor interrupts by talking.

    export OPENAI_API_KEY=... && python examples/12_browser.py      # then open http://127.0.0.1:8765
    python examples/12_browser.py --scripted                        # no key, no server: a scripted voice and visitor

To let others in, bind another address and set a token: app.run("browser", host="0.0.0.0", token="..."), then open
the page with ?token=... behind HTTPS, because browsers give a page the microphone only there.
"""

import sys

from easyv2v import Session, VoiceApp

app = VoiceApp("You are the guide of a science museum.", greeting="Welcome to the museum. What would you like to see?")


@app.on_session
async def each_visitor(session: Session) -> None:
    """Runs for every call while the voice connects. The greeting waits for it, for at most 1.5 s."""
    session.facts.set("open today", "the planetarium and the dinosaur hall", share=True)


def scripted() -> None:
    from easyv2v.events import BargeIn
    from easyv2v.testing import on_caller, rehearse

    story = "The dinosaur hall has twelve skeletons, and the oldest of them was found by a farmer near the river."
    with rehearse(app, script=[on_caller("dinosaurs").says(story), on_caller("planetarium").says("It opens at noon.")]) as call:
        call.run_until_quiet()
        call.caller_says("Tell me about the dinosaurs")
        call.run_until(lambda call: call.voice_said("skeletons"))
        call.caller_says("And when does the planetarium open?", over=True)
        call.run_until_quiet()
        print("shared with the voice:", dict(call.session.view.facts))
        print("interruptions:", sum(event.phase == "committed" for event in call.events(BargeIn)))
        print(call.session.view.transcript())


if __name__ == "__main__":
    scripted() if "--scripted" in sys.argv else app.run("browser")
