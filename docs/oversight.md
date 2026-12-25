# Oversight

**How can my code watch a call and step in?**

| | Sees | Runs | Can |
|---|---|---|---|
| **Director** | the whole conversation, after the caller has stopped talking | beside the call | return a directive, a stage change, `StopWork()` or `EndCall()` |
| **Monitor** | the current utterance, piece by piece | on each piece of transcript | block it, or return the same actions |

Neither delays the voice, unless you put a monitor in hold mode.

```python
# watch.py
import re

from easyv2v import Action, Block, ConversationView, Correct, GoToStage, Guide, Monitor, Speech, Stage, VoiceApp


def pace(view: ConversationView) -> Action | None:
    """A director. Returning None is the normal answer."""
    if view.stage == "help" and "furious" in view.last_caller.lower():
        return GoToStage("escalate", reason="the caller is upset")
    return Guide("Start wrapping up politely.", key="wrap_up") if len(view.turns) > 12 else None


def no_guarantees(speech: Speech) -> Block | None:
    """A monitor."""
    if re.search(r"\bguarantee", speech.text, re.I):
        return Block("promised a guarantee", then=Correct("Delivery dates are estimates. Say so."))
    return None


app = VoiceApp(
    "You are the voice of a furniture shop.",
    stages=[Stage("help", "Answer questions.", exits=["escalate", "quote"]),
            Stage("quote", "Give the quote."),
            Stage("escalate", "Apologise, and say that a person will call back.")],
    directors=[pace],
    monitors=[Monitor(no_guarantees, name="no_guarantees"),
              Monitor(no_guarantees, name="quote_guard", mode="hold", arm_if=lambda view: view.stage == "quote")],
)
```

## Directors

A director is a function or an object with `review(view)`, sync or async. A review starts 0.6 s after the caller stops, in parallel
with the voice's reply. So a director normally shapes the reply **after** this one. If the caller speaks again in the meantime, a line
to be spoken is dropped, and so is most of what no longer fits the stage; each drop is a `SteerDropped` event.

`agent_director(agent, "Flag missed safety questions. Usually do nothing.")` lets a text agent of yours review the call. It gets the
conversation, and answers with one action as JSON: note, guide, tell or go to a stage. It may use no tools. Because a model wrote
its text, a guide from it reaches the voice as a fact, not as an instruction.

Limits per director, in `DirectorPolicy`: one review at a time and at least 2 s apart, one spoken line in 8 s, four guides in force.

## Monitors

| Mode | Cost | What the caller hears of a bad sentence |
|---|---|---|
| `"observe"`, the default | none | its beginning. `MonitorTripped.escaped_ms` says how much |
| `"hold"` | up to 1.1 s before each utterance, while armed | at most the words before it, for speech whose transcript comes in time |

`Block` stops the sound at once and refuses writes until the correction is over (10 s at most); both are enforced. `then=` is an ordinary
directive with its own receipt.

Hold mode is armed just in time: while `arm_if(view)` is true, in a `Stage(hold=True)`, and for two utterances after the monitor
tripped. **What a hold does not catch:** in the balanced profile, audio whose transcript or check came too late is played unchecked;
`on_timeout="drop"` or `profile="strict"` drops it. A hold on a model that sends no transcript protects nothing. The `fast` profile has no
hold, so the monitor only observes (W110).

`Monitor(fn, hears="caller")` watches the caller's words instead.

A sync check runs on the audio path, so keep it fast and do no I/O in it. One that takes more than 5 ms twice is moved to a thread.
Make a check that calls a service `async`; it has 0.8 s by default.

## Built in, with nothing to configure

- Stop phrases such as "stop" and "never mind" silence the voice and stop the work.
- `ClaimUnbacked`: the voice said that something was done, and no finished write is behind it. Balanced reports it, strict corrects it.
- `PromiseUnbacked`: the voice promised to look something up and handed nothing over. A [task](tasks.md) is started.
- `SpeechUntranscribed`: the voice spoke, but no transcript came, so nothing could be checked.

The first three use phrase lists that exist for English only.
