# Telephony

**How do I answer phone calls through Twilio?**

`app.run("twilio")` serves a webhook and an audio stream. Twilio calls them; you need a Twilio number and a public HTTPS address.

> This transport was tested against recorded message formats only. It has never been on a real phone line.

```python
# phone.py
import os

from easyv2v import Answer, BrainContext, BrainTask, VoiceApp


async def support(task: BrainTask, ctx: BrainContext) -> Answer:
    if "nothing else" in task.request.lower():
        ctx.call.end_call(after="Thank you for calling. Goodbye!", reason="the caller is done")
        return Answer("The caller is done.", silent=True)
    return Answer("Order seven is on its way.")


app = VoiceApp("You are the voice of Acme support.", agent=support, agent_can=["look up the caller's orders"],
               greeting="Acme support, how can I help?",
               conversation_id=lambda info: info.caller_id)          # the agent's memory belongs to the number

if __name__ == "__main__":
    app.run("twilio", auth_token=os.environ["TWILIO_AUTH_TOKEN"], public_url=os.environ["PUBLIC_URL"])
```

## Set it up

1. Make port 8765 reachable at an HTTPS address, with a reverse proxy or a tunnel. Its address is `PUBLIC_URL`.
2. In Twilio, set the number's voice webhook to `PUBLIC_URL/twiml` with the method **HTTP GET**. Twilio's default is POST, which gets
   a 405 here, and the call fails.
3. Set `OPENAI_API_KEY`, `TWILIO_AUTH_TOKEN` and `PUBLIC_URL`, start the program, and call.

`GET /health` answers for your load balancer. `public_url=` can be left out when your proxy passes the public `Host` header on.

## Who may connect

- With `auth_token=`, the signature of each webhook request is checked. The audio stream needs a token that works once, within 60 s.
- Without it, pass `token="..."` and put it into the webhook address: `PUBLIC_URL/twiml?token=...`.
- With neither, `run("twilio")` does not start (E204), also when it listens on this machine only: the proxy or tunnel in front of it
  lets everybody in.
- Binding to anything but this machine needs `token=` in either case (E204). With a proxy on the same machine, stay on 127.0.0.1.
- At most 10 calls at a time; set `max_calls=` to change it. More are turned away. A connection that says nothing can hold a place
  for up to 10 s.

A caller who withholds the number has the caller id `None`, and with the example above a memory of their own for that call.
A caller's number is what the phone network reports. It can be forged, so do not treat it as proof of identity.

## What is different on the phone

- Audio is 8 kHz mu-law. GPT-Live takes it as it is; Gemini audio is converted. Install the extra `audio` for a better resampler.
- What the caller heard is proven by the marks that Twilio sends back. They tell that a chunk was played, not that anyone listened.
- After 8 s in which nobody says anything, the voice asks whether the caller is still there. After two such questions the call ends.
  `idle=IdlePolicy(after_s=..., max_prompts=...)` changes this, and `idle=None` turns it off.
- `end_call(after="...")` hangs up once the caller has heard the goodbye, and after a few seconds in any case.
- Keys arrive as `KeyPress` events. Approval by keypad is not supported.
- A call ends after an hour, whatever happens (`Limits(call_s=...)`).
