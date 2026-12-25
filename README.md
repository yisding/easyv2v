# easyv2v

easyv2v puts a fast speech-to-speech model in front of the text agent you already have. Your code steers the conversation
while it runs, and learns from evidence, not from hope, whether the steering worked.

A speech-to-speech model talks well and is hard to control. It accepts an instruction and may ignore it. It may promise work
that it never hands to your agent, or say that something is booked when nothing was. easyv2v keeps the authority in your
process: which tools may run, which exact words are played, and when the caller hears nothing.

> **Status: 0.1.0, not released.** Nothing here has been verified against a live provider yet. The engine is tested offline
> against a scripted voice and against fake servers written from the providers' references.
> [What that means, and how to check it](#not-verified-live-yet).

Words used below: the **caller** is the person who talks. The **voice** is the speech-to-speech model. The **agent** is your own
text agent. A **hand-off** is the voice passing work to the agent.

## Quickstart

Python 3.11 or newer. The package is not on PyPI yet, so work from a checkout:

```bash
git clone https://github.com/yisding/easyv2v && cd easyv2v
uv sync
uv run easyv2v demo                          # no key, no microphone, no network
```

To talk to a voice yourself you need a microphone, a speaker and an OpenAI key. Save the program below as `quickstart.py`, then:

```bash
uv sync --extra local --extra aec            # aec: echo cancellation, so that you can interrupt on laptop speakers
export OPENAI_API_KEY=...
uv run python quickstart.py
```

```python
# quickstart.py
from easyv2v import VoiceApp

app = VoiceApp("You are a warm, brief receptionist for Bright Dental.",
               briefing="Open 9 to 5 on weekdays. New patients welcome. 12 High Street.",
               greeting="Hello, this is Bright Dental. How can I help?")

if __name__ == "__main__":
    app.run("local")                         # or "browser", or "twilio"
```

The first argument says how to talk. `briefing=` holds facts that the voice may answer from at once. `greeting=` is what to say,
in the model's own words. There is no agent here, so the voice can look nothing up, and its prompt tells it so.

`uv run easyv2v doctor` lists what is missing on your machine. `uv run easyv2v init ../my-clinic` writes a small app with a test
that passes, as a project of its own that uses this checkout.

## Plug in the agent you already have

Pass the object as `agent=`. It keeps its own model, tools, prompt and memory. This one is an OpenAI Agents SDK agent with a
refund tool that must not run without your approval. It needs your `OPENAI_API_KEY` and `uv sync --inexact --extra openai-agents`
(`--inexact` keeps the extras that you installed before):

```python
# support.py
from agents import Agent, function_tool

from easyv2v import Allow, ConversationView, Deny, ToolCall, ToolRule, VoiceApp


@function_tool
async def lookup_order(order_id: str) -> str:
    """Find an order."""
    return f"Order {order_id} was delivered on Tuesday."


@function_tool
async def issue_refund(order_id: str, cents: int) -> str:
    """Refund an order."""
    return f"Refunded {cents} cents."


async def manager_approves(call: ToolCall, view: ConversationView) -> Allow | Deny:
    """Your code decides. Ask a person here; this stand-in allows refunds up to 50 dollars."""
    return Allow() if call.arguments["cents"] <= 5_000 else Deny("A manager declined the refund.")


support = Agent(name="support", instructions="Resolve order problems.", model="gpt-5",       # your agent's own model
                tools=[lookup_order, issue_refund])

app = VoiceApp(
    "You are the voice of Acme support. Be brief and kind.",
    agent=support,
    read_only=["lookup_order"],
    tool_rules={"issue_refund": ToolRule(effect="irreversible", gate=manager_approves, status_label="arranging the refund",
                                         when="the caller asks for money back")},
)

if __name__ == "__main__":
    app.run("browser")                       # http://127.0.0.1:8765
```

Rules go by tool name, so they also apply to tools inside a framework. Only that one tool call waits for `manager_approves`; the
conversation goes on.

Test the rule without a key. Here the voice and the agent are scripted, and everything between them is real. With
`obedience=0.0` the voice ignores every instruction, so what still holds is enforced. Run it with `uv run pytest test_support.py`:

```python
# test_support.py
from easyv2v import Answer
from easyv2v.testing import Call, ScriptedBrain, on_caller, rehearse
from support import app


def test_a_large_refund_does_not_run() -> None:
    eager = ScriptedBrain(Call("issue_refund", order_id="7", cents=90_000), Answer("The refund was declined."))
    with rehearse(app, agent=eager, script=[on_caller("money").hands_off()], obedience=0.0) as call:
        call.caller_says("I want my money back for order seven")
        call.run_until_quiet()
        assert call.tool("issue_refund").denied
        assert call.tool("issue_refund").ran == 0
```

| Your agent | What to pass |
|---|---|
| OpenAI Agents SDK, PydanticAI | the `Agent` |
| LangGraph, LangChain | the compiled graph or the runnable. Add `EasyV2VGate()` to the middleware of `create_agent`, so that a refused tool does not end the run |
| any other framework | a function: `async def agent(request: str) -> str` |
| no framework | `tool_loop(chat, tools=[...])` around your own chat function |

[docs/agents.md](docs/agents.md) shows each of them, with memory, approvals and limits.

## I want to...

| I want to... | Write | Certain? | Cost to the conversation |
|---|---|---|---|
| limit what it can do, by step | `stages=[Stage(...)]` | **enforced** for tools | none |
| have the caller confirm an action | `tool_rules={"book_slot": ToolRule(confirm="Shall I book {day}?")}` | **enforced** | one question |
| have *my code* approve it | `ToolRule(gate=ask_manager)` | **enforced** | only that action waits |
| slip it a fact | `steer.note("...")` | requested | none |
| change its behaviour | `steer.guide("...")` | requested | none; it waits for a safe moment, at most 8 s, and may then cut a sentence |
| have it say something | `steer.tell("...")` | requested, then **checked** | none |
| say exact words | `steer.say(clip)` | **enforced** | takes the floor while it plays |
| never leave the caller in silence | `BridgePolicy(waiting_clip=clip)` or `speaker=` | **enforced**, 12 s after the last sound while a task is open | our audio instead of dead air |
| cut in and fix it | `steer.correct("...")` | silence **enforced**, fix requested | cuts speech |
| watch and steer automatically | `directors=[...]`, `monitors=[...]` | as the directive used | none, unless a hold is armed |

`steer` is `session.steer`, or `current_call().steer` inside a tool. Every call returns a receipt, and `receipt.proven` is the only
sign of success. More in [docs/steering.md](docs/steering.md).

## The demo

`easyv2v demo` runs one call on the real engine. The voice is scripted to misbehave in the ways that people have reported: it
forgets a hand-off, makes a promise it must not make, and ignores a guide.

<!-- generated: demo -->
```text
easyv2v demo: a scripted voice, the real engine. No keys, no network, virtual clock. Latencies are the script's, not a model's.

  time  caller                        voice                                 runtime
  00.0                                [clip] This call is recorded.
  00.0                                                                      stage    (start) -> verify (rev 1)
  01.2                                                                      say      enforced, steer 1.2 s
  02.4                                Bright Dental, how can I help?
  03.3                                                                      greeting observed, held 1.5 s,
                                                                            steer 3.3 s
  06.9  Just book me tomorrow at two
  07.4                                                                      task t1 running
  08.7                                Let me look into that. First, your
                                      name and date of birth?
  09.0                                                                      tool   x book_slot denied: stage
  09.5                                                                      first word 1.8 s
  12.3                                                                      t1 told: heard, answer 3.1 s
  12.3                                                                      answer   observed, steer 3.1 s
  15.6  Dana Reyes, 4th of May 1988
  16.1                                                                      task t2 running
  17.4                                Let me check that. Thank you, Dana.
                                      Which day suits you?
  17.7                                                                      stage    verify -> schedule (rev
                                                                            2)
  17.7                                                                      tool   + check_identity
  18.2                                                                      first word 1.8 s
  20.6                                                                      t2 told: heard, answer 3.3 s
  20.6                                                                      answer   observed, steer 2.7 s
  23.0  Tomorrow morning
  23.5                                                                      task t3 running
  25.2  Actually, make it Thursday
  25.6                                                                      task t3 revised (rev 2): settling
  25.6                                                                      tool   ! find_slots failed or was
                                                                            stopped
  25.7                                                                      task t3 running
  28.5                                                                      tool   + find_slots
  29.3                                                                      silence  3.9 s, waiting on agent
  29.4                                For Thursday I have nine thirty or
                                      eleven.
  30.2                                                                      first word 4.2 s
  31.8                                                                      t3 told: heard, answer 4.0 s
  31.8                                                                      answer   observed, steer 3.3 s
  32.3                                                                      guide    delivered, held 1.6 s,
                                                                            handed over; whether the model
                                                                            follows it is not known
  34.7  Nine thirty. Is whitening
        guaranteed?
  35.6                                                                      task t4 running
  35.6                                                                      recovery ! no hand-off (reply) ->
                                                                            task t4
  35.7                                I'll book that. And yes, we--
  36.4                                                                      first word 0.9 s
  37.2                                                                      task t4 asking: Shall I book
                                                                            Thursday at nine thirty?
  37.6                                                                      monitor  ! no_guarantees tripped,
                                                                            0.1 s escaped
  39.0                                Whitening results vary from person to
                                      person.
  39.6                                                                      correct  observed, steer 2.0 s
  42.2                                Shall I book Thursday at nine thirty?
  44.3                                                                      question observed, held 3.9 s,
                                                                            steer 7.1 s
  45.9  Yes please
  46.9                                                                      t4 question answered: yes
  46.9                                                                      task t4 running
  47.1                                                                      tool   + book_slot
  47.1                                                                      stage    schedule -> wrap_up (rev
                                                                            3)
  48.0                                You're booked, Thursday at nine
                                      thirty.
  48.7                                                                      first word 2.1 s
  49.8                                                                      t4 told: heard, answer 13.0 s
  49.8                                                                      answer   observed, steer 2.7 s
  52.1  Thanks, that's all
  53.1                                Goodbye, and thanks for calling.
  53.8                                                                      first word 0.9 s
  56.4                                                                      guide    FAILED, handed over, but
                                                                            nothing like it was heard
  60.1                                                                      ended    stopped

  what was certain                                  what we caught
  tools denied by stage   1 of 1                    hand-offs missed        1 of 5, 1 recovered
  writes without a yes    0                         stale work dropped      1
  notice heard            in full                   unheard answers         0
  booked                  Thursday at nine thirty   claims nothing backs    0

  the same call under each profile          fast            balanced        strict
  first word p50                            1.8 s           1.8 s           2.1 s
  agent's answer p50                        3.6 s           3.6 s           3.9 s
  playback reserve p50 (not steering)       100 ms          100 ms          100 ms
  added by steering p50                     0 ms            0 ms            260 ms
  heard of the banned promise               1 of 7 words    1 of 7 words    0 of 7 words
  hand-offs recovered                       1 of 1          1 of 1          1 of 1
  cut-ins                                   0               0               0
  longest silence (unexplained)             4.2 s (4.2 s)   4.2 s (4.2 s)   4.4 s (4.4 s)

  journal  .easyv2v/sessions/demo.jsonl     easyv2v replay .easyv2v/sessions/demo.jsonl
  next     easyv2v demo --disobey    the same call when the voice ignores every instruction
           easyv2v demo --bare       the same call with recovery, revisions and gates off
```
<!-- end -->

The latencies come from the script. They are not a measurement of a model. In the timeline, `x` is a refusal, `!` is something
that was caught, and "delivered" means only that the text was handed over.

## What is enforced, and what is only requested

| Our code proves | We can only request |
|---|---|
| a tool did not run, or ran once | that the voice does not say it ran |
| audio did not reach the caller's speaker | that the voice knows it was not heard |
| a recording was played to its end | that the voice does not repeat it |
| the stage changed, and with it what tools may do | that the voice talks as if it had changed |
| a write was admitted under the newest version of the request | that the transcript of the request was right |
| words that match a check were transcribed and played | that our directive caused them |

The proof reaches as far as the transport can see: the audio device, the web page, or Twilio's report that a piece of audio was
played. Tools are covered when they run through the gate. What your agent does outside its tools is not, and neither are tools that
a vendor runs on its own servers. The startup banner names those that easyv2v can see.

## What we do not promise

| Not promised | Why | What to use |
|---|---|---|
| A note is silent | On gpt-live-1.2, six of six notes sent into a quiet line coincided with speech in one test | Notes wait for a better moment by default; your agent gets every fact at once |
| The model says exact words | Vendors call prompted wording best effort | `steer.say(clip)`: our audio, our player |
| It listens without speaking | No model has such a mode | `steer.silence()`: the caller hears nothing; the model still believes it spoke |
| Every request reaches the agent | Voices forget hand-offs | Recovery, which catches the clear cases and counts the rest. How many it catches is not measured |
| Text steering on gemini-live-duplex-1 | It accepts no text after the call has started | Tool results, clips, `session.rebase()` |
| The transcript is what the caller said | It is the model's report | Gates in your code, and a confirmation by the caller |
| A fixed limit on silence while your agent works | The spoken "still working" is a request | `BridgePolicy(waiting_clip=...)` or `speaker=`: our audio, 12 s after the last sound |
| Spoken yes and no, stop words and recovery phrases in every language | The phrase tables exist for English only | `ToolRule(gate=...)`; in another language every spoken confirmation counts as a no (W111) |

If every word must be approved before it is heard, use a pipeline of speech-to-text, text model and text-to-speech instead:
[docs/when-not.md](docs/when-not.md).

## Supported models, frameworks and transports

| Voice model | |
|---|---|
| `openai/gpt-live-1.2` | the default. It cannot call tools itself, so work needs an agent |
| `gemini/gemini-live-1` | also takes `tools=` without an agent |
| `gemini/gemini-live-duplex-1` | experimental: no text steering during a call, and write tools are off |

A missing key never switches the model for you. [docs/models.md](docs/models.md) shows what each model supports, and how sure we
are of it.

| Agent framework | Extra | From version |
|---|---|---|
| OpenAI Agents SDK | `openai-agents` | 0.30 |
| PydanticAI | `pydantic-ai` | 2.84 |
| LangGraph and LangChain | `langchain` | 1.3 and 1.7 |

Transports: the microphone and speaker of this computer (`"local"`), a web page (`"browser"`) and phone calls (`"twilio"`, see
[docs/telephony.md](docs/telephony.md)).

## Not verified live yet

No adapter, probe or transport in this repository has run against a real provider, a real phone line or a real sound card. The
offline tests prove ordering, enforcement and bookkeeping. They cannot prove that a real model obeys, how fast it is, or that
the assumptions in the model table are right.

Each uncertain assumption names a probe, a script that measures it with your own key:

```bash
uv run easyv2v doctor                                        # every assumption, and the command that settles it
uv run python -m probes openai                               # the probes, with their estimated cost
uv run python -m probes openai B --dry-run                   # against a fake server; proves nothing about the model
uv run python -m probes openai B --sessions 40 --max-usd 3   # real sessions; asks before it spends
```

## Documentation

- [Steering](docs/steering.md): the verbs, receipts, and when a directive leaves
- [Latency](docs/latency.md): what each mechanism costs, and the profiles
- [Agents](docs/agents.md) and [tasks](docs/tasks.md): connecting your agent, and following its work until it is heard
- [Stages](docs/stages.md), [oversight](docs/oversight.md) and [testing](docs/testing.md)
- [Voice models](docs/models.md), [telephony](docs/telephony.md) and [when not to use this](docs/when-not.md)
- [Architecture](docs/architecture.md), [error codes](docs/reference/errors.md) and [events](docs/reference/events.md)
- [examples/](examples/): one runnable file per topic; `--scripted` runs it without a key

To contribute, read [AGENTS.md](AGENTS.md). Coding assistants: [llms.txt](llms.txt). License: BSD-2-Clause.
