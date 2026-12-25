"""The smallest voice app: a persona, a briefing and a greeting. No agent and no tools.

    export OPENAI_API_KEY=... && python examples/01_quickstart.py      # talk to it: needs easyv2v[local,aec]
    python examples/01_quickstart.py --scripted                        # no key: a scripted voice and caller
"""

import sys

from easyv2v import VoiceApp

app = VoiceApp("You are a warm, brief receptionist for Bright Dental.",
               briefing="Open 9 to 5 on weekdays. New patients welcome. 12 High Street.",
               greeting="Hello, this is Bright Dental. How can I help?")


def scripted() -> None:
    from easyv2v.testing import on_caller, rehearse

    with rehearse(app, script=[on_caller("open").says("We are open nine to five on weekdays.")]) as call:
        call.run_until_quiet()
        call.caller_says("When are you open?")
        call.run_until_quiet()
        report = call.report
        print("greeting:", next(receipt.state for receipt in report.receipts if receipt.verb == "greeting"))
        print(call.session.view.transcript())
        print("handed to an agent:", report.handoffs.delegated)


if __name__ == "__main__":
    scripted() if "--scripted" in sys.argv else app.run("local")
