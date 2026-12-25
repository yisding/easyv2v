# Stages

**How do I limit what the agent may do at each step of the call?**

A **stage** is a named step of the call. Its guidance is text, which the voice may ignore. Its list of tools is code, which it cannot
ignore: a tool that the current stage does not list does not run, whatever the voice or the agent wants.

```python
# clinic.py
from easyv2v import Answer, BrainContext, BrainTask, Stage, ToolRule, VoiceApp, current_call


async def check_identity(name: str) -> str:
    """Verify the caller."""
    current_call().facts["verified"] = True          # code opens the next stage, not a model
    return f"{name} is verified."


async def book_slot(day: str) -> str:
    """Book an appointment."""
    return f"{day} at nine is booked."


async def desk(task: BrainTask, ctx: BrainContext) -> Answer:
    if "name is" in task.request:
        return Answer(await ctx.tools.call(check_identity, name=task.request.split()[-1]), next="Ask which day suits.")
    return Answer(await ctx.tools.call(book_slot, day="Thursday"))


app = VoiceApp(
    "You are the receptionist for Bright Dental.",
    agent=desk,
    agent_can=["verify the caller", "book an appointment"],
    read_only=["check_identity"],
    tool_rules={"book_slot": ToolRule(confirm="Shall I book {day}?", status_label="booking the slot")},
    stages=[
        Stage("verify", "Ask for the caller's name. Do not discuss appointments yet.", tools=[check_identity],
              exits={"schedule": lambda view: bool(view.facts.get("verified"))}),
        Stage("schedule", "Offer the earliest slot first.", tools=[book_slot],
              exits={"wrap_up": lambda view: view.did("book_slot")}),
        Stage("wrap_up", "Confirm the outcome, then say goodbye."),
    ],
)
```

The first stage is where the call starts.

## Leaving a stage

| `exits=` | Meaning |
|---|---|
| `["escalate"]` | may go there when asked |
| `{"schedule": guard}` | goes there by itself as soon as `guard(view)` is true |
| `{"schedule": Exit(guard, auto=False)}` | goes there only when asked, and only if the guard is true |

Ask with `session.stages.go("escalate")`, with `current_call().go_to_stage("escalate")` in a tool, or with `GoToStage("escalate")` from a
[director](oversight.md). A move that is not among the exits is refused, and the returned `StageDecision` says why. Guards run on the
audio path: read `view.facts` or `view.did("tool")`, and do no I/O.

## What changes, and when

| | When | Certain? |
|---|---|---|
| which tools may run | at once, in the same step | **enforced**. A tool that was asked for in the old stage is judged by the new one |
| how the voice talks | with the next safe moment, usually its next utterance | requested |

The voice can therefore still talk as if in the old stage. It can say that something is booked, but not book it. With
`expect=never(mentions("..."))` on a stage, a reply that breaks this is reported as `StageNotApplied`, and the guidance is sent once more.

## More options

| Option | Does |
|---|---|
| `tools="all"` | no limit. The default `()` allows **no** tools |
| `after_heard=[clip]` | no tool runs until the caller has heard this recording to its end. If a tool is refused because of it, it is played again |
| `enter=[Tell("...")]` | directives to issue on entry |
| `hold=True` | keeps hold-mode [monitors](oversight.md) armed for the whole stage. This delays speech |
| `idle_prompt="..."` | what to ask when nobody says anything |
| `fresh_session=True` | starts a new provider session on entry, to leave the old context behind |

`ToolRule(any_stage=True)` opens a tool in every stage. Pass `end_call` among your tools to let the agent hang up in any stage.

Where the agent lists its tools, a tool name that does not exist is an error at startup (E107). A plain function does not list
them: the startup notes then name the tools that could not be checked, and a call of a tool with a similar name is reported
once as the problem `unknown_tool`. Stages with an agent whose tools easyv2v cannot see, and stages or confirming rules that
name a tool which passes no gate, are errors (E108).
