"""Exact words. A clip is guaranteed, because our player plays it. A line that the model reads is only checked.

    export OPENAI_API_KEY=... && python examples/08_exact_line.py      # needs easyv2v[local,aec] and deposit.wav
    python examples/08_exact_line.py --scripted                        # no key: a voice that misreads the code
"""

import sys

from easyv2v import Clip, ReceiptState, Session, VoiceApp

SCRIPTED = "--scripted" in sys.argv
WORDS = "Your deposit is non-refundable after 24 hours."


def deposit() -> Clip:
    if SCRIPTED:
        from easyv2v.testing import vox

        return Clip(WORDS, vox.encode(WORDS, Clip(WORDS).format), id="deposit")
    return Clip.from_wav("deposit.wav", text=WORDS, id="deposit")          # your recording


app = VoiceApp("You are the voice of a hotel.")


@app.on_session
async def disclose(s: Session) -> None:
    r = await s.steer.say(deposit(), interruptible=False)                  # our audio through our player
    print("the clip:", r.state, "-", r.why)

    weaker = await s.steer.say("Your code is 4 7 1 9.", exact="checked")   # the model reads it; the transcript is compared
    print("the reading:", weaker.state, "-", weaker.why)
    if weaker.state is not ReceiptState.OBSERVED:
        print("not word-exact: send the code as a text message instead")


def scripted() -> None:
    from easyv2v.testing import on_tell, rehearse

    with rehearse(app, script=[on_tell("Your code is").says("Your code is 4 7 9 1.").always()]) as call:
        call.run_until_quiet()
        print("the caller heard:", call.caller.heard_text)
        for receipt in call.report.receipts:
            print(f"{receipt.verb} {receipt.strength}: {receipt.state}")


if __name__ == "__main__":
    scripted() if SCRIPTED else app.run("local")
