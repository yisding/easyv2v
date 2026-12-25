# Tasks

**What happens between a hand-off and the moment the caller has heard the answer?**

A **task** is one request to your agent. It has two separate columns:

- `status`: what the agent did. `settling`, `running`, `asking`, `stopping`, then `done`, `failed`, `stopped` or `noise`.
- `told`: what the caller knows. `nothing`, `ready`, `sent`, `heard`, `cut_off`, `gave_up` or `silent`.

**`done` is not `told`.** "Booked, and the caller does not know it" is a real state, for example when the caller talked over the
answer. Only audio that was played moves `told` to `heard`; an acknowledgement by the provider never does.

```python
# follow.py
from easyv2v import Session, Told, VoiceApp
from easyv2v.events import AnswerTold, TaskChanged


async def support(request: str) -> str:
    return "Order seven was delivered on Tuesday."


app = VoiceApp("You are the voice of Acme support.", agent=support, agent_can=["look up orders"])


@app.on_session
def follow(session: Session) -> None:
    def told(event: AnswerTold) -> None:
        if event.told == Told.GAVE_UP:
            print("send it as a text message instead:", event.task_id)

    session.subscribe(TaskChanged, lambda event: print(event.task.id, event.task.status))
    session.subscribe(AnswerTold, told)
```

## The way of one request

1. **Hand-off.** The voice passes work on. easyv2v waits a moment (at most 0.35 s) for the caller's last words, and rebuilds the
   request from the transcript.
2. **Running.** One run at a time. The conversation goes on. The caller hears "still working" after 6 s of silence, which is a
   request to the voice; with `BridgePolicy(waiting_clip=...)` or `speaker=` our own audio follows, and that is certain. It is due after 12 s of silence, and
   waits up to a few seconds more when the voice has just been asked to speak (14 s in our offline tests).
3. **Done.** The answer waits until the caller stops talking, for at most 5 s, and is then given to the voice to say.
4. **Told.** The transcript of what was played is compared with the answer. An answer that was cut off or never spoken is offered
   once more, and never a third time.
5. **Gave up.** If that fails too, or after three more turns of the caller, `told` becomes `gave_up`. Your agent's next request says
   that the caller never heard it.

A task that takes longer than 60 s fails (`BridgePolicy(deadline_s=...)`). Time spent waiting for the caller's answer does not count.

## The caller changes their mind

| What the caller does | What happens |
|---|---|
| corrects the request before any write | the task gets a new revision: the run is steered or started again. Nothing from the old revision can write or be spoken |
| corrects it after a write has started | the write finishes, and the new words become a follow-up task that knows what was done |
| asks "is it done yet?" | the voice gets a status line. The agent is not disturbed |
| talks over the voice | the voice stops. **The work goes on**: they may be saying "yes, that one" |
| says only "stop", "cancel that" or "never mind" | the voice stops at once and new writes are blocked. The run is cancelled 0.4 s after the caller stops talking |

A write that has started is never cut in half. "Stopped" is said only once it is true, together with what did change. From code:
`await session.tasks.stop()`, or `StopWork()` from a director.

## Hand-offs that never came

A voice sometimes says "let me check" and hands nothing over. Fixed rules start the task in its place; no model decides this:

- the caller replied to a question that came from your agent;
- the voice promised work, or claimed that it was done, and nothing was handed over.

A hand-off that arrives late joins the task that already runs. The rules miss a voice that simply answers wrongly. Your own
classifier can catch more: `triage=lambda view: ...` returns true to start a task. `session.report().handoffs` counts what was handed
over, recovered and missed; `recovery_missed` is a keyword estimate. The rules for promises exist for English only.

From code, `session.tasks.ask("...")` starts a task, and `session.tasks.all` lists them. `easyv2v replay FILE --tasks` prints them for
a recorded call.
