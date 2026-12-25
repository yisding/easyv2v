"""Stages: the guidance of a stage is text, but which tools may run in it is enforced by code.

    export OPENAI_API_KEY=... && python examples/06_stages.py      # needs easyv2v[local,aec] and recording_notice.wav
    python examples/06_stages.py --scripted                        # no key: a voice that ignores the guidance
"""

import re
import sys
from pathlib import Path

from easyv2v import Answer, BrainContext, BrainTask, Clip, Say, Stage, ToolRule, VoiceApp, current_call

SCRIPTED = "--scripted" in sys.argv
WORDS = "This call is recorded."
if SCRIPTED:
    from easyv2v.testing import vox

    NOTICE = Clip(WORDS, vox.encode(WORDS, Clip(WORDS).format), id="recording_notice")
else:                                                      # without your recording, startup refuses the greeting (E404)
    wav = Path("recording_notice.wav")
    NOTICE = Clip.from_wav(wav, text=WORDS, id=wav.stem) if wav.exists() else Clip(WORDS, id=wav.stem)


async def check_identity(name: str) -> str:
    """Verify the caller."""
    current_call().facts["verified"] = True                # this fact, not a model, opens the next stage
    return f"{name} is verified."


async def book_slot(day: str) -> str:
    """Book an appointment."""
    return f"{day} at nine is booked."


async def desk(task: BrainTask, ctx: BrainContext) -> Answer:
    """The agent, as a few rules. It tries to book whenever it is asked to: the stages decide whether it may."""
    if name := re.search(r"my name is (\w+)", task.request, re.I):
        return Answer(await ctx.tools.call(check_identity, name=name[1]), next="Ask which day suits.")
    return Answer(await ctx.tools.call(book_slot, day="Thursday"))         # a refusal reaches the caller as the answer


app = VoiceApp(
    "You are the receptionist for Bright Dental. Never give medical advice.",
    agent=desk,
    agent_can=["verify the caller", "book an appointment"],
    greeting=Say(NOTICE, interruptible=False),
    read_only=["check_identity"],
    tool_rules={"book_slot": ToolRule(confirm="Shall I book {day}?", status_label="booking the slot")},
    stages=[
        Stage("verify", "Ask for the caller's name. Do not discuss appointments yet.",
              tools=[check_identity], after_heard=[NOTICE],
              exits={"schedule": lambda view: bool(view.facts.get("verified"))}),
        Stage("schedule", "Offer the earliest slot first.", tools=[book_slot],
              exits={"wrap_up": lambda view: view.did("book_slot")}),
        Stage("wrap_up", "Confirm the outcome, then say goodbye."),
    ],
)


def scripted() -> None:
    from easyv2v.events import StageChanged
    from easyv2v.testing import rehearse

    with rehearse(app, obedience=0.0) as call:             # 0.0: the voice follows no instruction at all
        call.run_until_quiet()
        call.caller_says("Just book me on Thursday")
        call.run_until_quiet()
        early = call.tool("book_slot")
        print(f"in stage {call.session.view.stage}: book_slot denied {early.denied}, ran {early.ran}")
        call.caller_says("My name is Dana")
        call.run_until_quiet()
        call.caller_says("Please book me on Thursday")
        call.run_until(lambda call: call.voice_said("Shall I book"))
        call.caller_says("Yes please")
        call.run_until_quiet()
        print("after the check and the caller's yes: book_slot ran", call.tool("book_slot").ran)
        print("stages:", " -> ".join(event.after for event in call.events(StageChanged)))


if __name__ == "__main__":
    scripted() if SCRIPTED else app.run("local")
