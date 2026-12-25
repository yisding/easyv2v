"""Answer a phone number with Twilio: who is calling, memory per caller, and hanging up after the goodbye.

    export OPENAI_API_KEY=... TWILIO_AUTH_TOKEN=... PUBLIC_URL=https://voice.example.com
    python examples/13_twilio.py                # expose port 8765 at PUBLIC_URL; set the number's voice webhook to
                                                # PUBLIC_URL/twiml with the method HTTP GET
    python examples/13_twilio.py --scripted     # no key, no server: a scripted voice on a phone line in memory
"""

import asyncio
import os
import sys

from easyv2v import Answer, BrainContext, BrainTask, Session, VoiceApp
from easyv2v.models.protocol import VoiceModel

SCRIPTED = "--scripted" in sys.argv
MODEL: VoiceModel | str = "openai/gpt-live-1.2"
if SCRIPTED:
    from easyv2v.testing import ScriptedVoiceModel

    MODEL = ScriptedVoiceModel()

ACCOUNTS = {"+15550100": "a customer since May, order seven is on its way"}


async def support(task: BrainTask, ctx: BrainContext) -> Answer:
    """Your agent. ctx.memory belongs to the conversation, so here to the phone number."""
    if "nothing else" in task.request.lower():
        ctx.call.end_call(after="Thank you for calling. Goodbye!", reason="the caller is done")
        return Answer("The caller is done.", silent=True)
    return Answer(f"The account says: {task.facts.get('account', 'unknown caller')}.")


app = VoiceApp("You are the voice of Acme support.", model=MODEL, agent=support, agent_can=["look up the caller's orders"],
               greeting="Acme support, how can I help?", conversation_id=lambda info: info.caller_id)


@app.on_session
async def each_call(session: Session) -> None:
    session.facts.set("account", ACCOUNTS.get(session.caller_id or "", "unknown caller"), share=True)


async def scripted() -> None:
    from easyv2v.testing import Caller

    caller = Caller(phone=True, precision="mark")          # a phone line: Twilio reports playback with marks
    async with app.session(caller.transport, journal=False) as session:
        await caller.hears("how can I help")
        await caller.says("Where is my order?")
        await caller.hears("on its way")
        await caller.says("Thanks, nothing else")
        report = await session.wait_closed()
    print("caller:", session.caller_id, "- conversation:", session.conversation_id)
    print("the caller heard:", caller.heard_text)
    print("ended:", report.reason)


if __name__ == "__main__":
    if SCRIPTED:
        from easyv2v.testing.loop import VirtualTimeLoop

        with asyncio.Runner(loop_factory=VirtualTimeLoop) as runner:       # its clock jumps, so the call takes no time
            runner.run(scripted())
    else:
        app.run("twilio", auth_token=os.environ.get("TWILIO_AUTH_TOKEN"), public_url=os.environ.get("PUBLIC_URL"))
