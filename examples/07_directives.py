"""Steer a live call, and learn from the receipt whether it worked.

    export OPENAI_API_KEY=... && python examples/07_directives.py      # needs easyv2v[local,aec]
    python examples/07_directives.py --scripted                        # no key: a voice that ignores one directive
"""

import sys

from easyv2v import ReceiptState, Session, VoiceApp, mentions, never
from easyv2v.events import CallerSaid

app = VoiceApp("You are the receptionist for Bright Dental.", greeting="Hello, this is Bright Dental. How can I help?")


@app.on_session
async def steer_live(s: Session) -> None:
    async for event in s.events():                         # steer after the caller's first words, not over the greeting
        if isinstance(event, CallerSaid):
            break
    s.steer.note("The caller is a premium member.", key="tier")            # a fact; normally not spoken
    s.steer.guide("Speak more slowly.", key="pace", lifetime="session")    # behaviour from now on

    for line, expect in (("The three o'clock slot just opened.", mentions("three")),
                         ("Parking is free this week.", mentions("parking"))):
        r = await s.steer.tell(line, expect=expect)                        # say this, in your own words
        match r.state:
            case ReceiptState.OBSERVED:
                print(f"tell: the caller heard it, {r.timing.steer_latency_ms:.0f} ms after we asked")
            case ReceiptState.FAILED:
                print("tell: failed,", r.why)
            case _:                                                        # cut off, inconclusive, expired, refused, ...
                print(f"tell: {r.state},", r.why)

    fix = s.steer.correct("Refunds need a manager. Apologise and say so.", expect=never(mentions("refund is approved")))
    print("correct:", fix.plan.strength.name, fix.plan.latency.cls)        # known before anything happens
    await fix
    print("proven:", fix.proven, "state:", fix.state)                      # `never` can be violated, but not proven


def scripted() -> None:
    from easyv2v.testing import on_caller, on_tell, rehearse

    with rehearse(app, script=[on_caller("today").says("Let me see."), on_tell("Parking").ignores().always()]) as call:
        call.run_until_quiet()
        call.caller_says("Do you have a slot today?")
        call.run_until(lambda call: any(receipt.verb == "correct" and receipt.state == "delivered" for receipt in call.report.receipts))
        for receipt in call.report.receipts:
            print(f"{receipt.verb:<8} {receipt.state}")


if __name__ == "__main__":
    scripted() if "--scripted" in sys.argv else app.run("local")
