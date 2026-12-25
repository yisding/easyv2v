# Agents

**How do I connect the agent I already have?**

Pass it as `agent=`. The voice hands a request over, your agent answers in text, and the voice tells the caller. Your agent keeps its
own model, tools, prompt and memory. easyv2v never adds a text model of its own.

| Your agent | Pass | A refused tool | Can wait for a yes | Memory |
|---|---|---|---|---|
| OpenAI Agents SDK | the `Agent` | the agent sees the refusal | yes | the framework's |
| PydanticAI | the `Agent` | the agent sees the refusal | yes | the framework's |
| LangChain `create_agent` with `EasyV2VGate()` | the graph | the agent sees the refusal | yes | the checkpointer's |
| other LangGraph graph or Runnable | the graph or Runnable | the refusal **ends the run** | no | the checkpointer's |
| `async def agent(request: str) -> str` | the function | not covered, unless it calls tools through `ctx.tools` | with `ctx.ask` | your own |
| `tool_loop(chat, tools=[...])` | the result | the agent sees the refusal | yes | the last 12 requests |

A graph that has no checkpointer remembers nothing itself, so recent turns are sent again with every request. `easyv2v doctor
my_app:app` prints what was detected for your agent.

## A function

The smallest agent takes the request and returns the answer. It can also take the whole task and a context:

```python
# agent.py
from easyv2v import Answer, BrainContext, BrainTask, VoiceApp, tool


@tool(effect="read", status_label="checking the calendar", when="the caller asks which times are free")
async def free_slots(day: str) -> str:
    """Open appointment times for a day."""
    return "nine thirty and eleven"


async def desk(task: BrainTask, ctx: BrainContext) -> Answer:
    ctx.progress("Looking at the calendar")                     # silent; the voice may mention it
    slots = await ctx.tools.call(free_slots, day="thursday")    # passes the gate, like a framework's tool
    return Answer(f"Free on Thursday: {slots}.", next="Ask which time suits.")


app = VoiceApp("You are a clinic receptionist.", agent=desk, agent_can=["look up free appointment times"])
```

`task.request` holds the caller's words, rebuilt from the transcript, because GPT-Live hands over no text. `task.render()` turns the
whole task into one prompt: the request, the new turns, facts, stage, and what an earlier attempt already did. Give your framework
that, not only `task.request`. `ctx.memory` is a dictionary that lasts for the conversation. `ctx.deps` is what you passed as `deps=`.

`agent_can=` tells the voice what it may hand over. With a function it is the only description of your agent that the voice has, so
write it. `delegate_when=` and `dont_delegate_when=` add cases.

## No framework

`tool_loop` runs your own chat function and sends every tool call through the gate:

```python
# loop.py
from typing import Any

from agent import free_slots
from easyv2v import VoiceApp
from easyv2v.brains import ChatReply, ChatToolCall, tool_loop


async def chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatReply:
    """A stand-in. Send both lists to your text model, and return its text or its tool calls."""
    if messages[-1]["role"] == "tool":
        return ChatReply(text=f"Free: {messages[-1]['content']}")
    return ChatReply(calls=[ChatToolCall("c1", "free_slots", {"day": "thursday"})])


app = VoiceApp("You are a clinic receptionist.", agent=tool_loop(chat, tools=[free_slots], instructions="Be brief."))
```

## Who approves a tool

Rules go by tool name, so they also cover tools that live inside a framework.

| Write | What happens |
|---|---|
| `ToolRule(confirm="Shall I book {day}?")` | the caller is asked, with the real arguments. The tool runs only after a clear yes that began after the question was heard. A yes that adds something ("yes, but Thursday") is asked again |
| `ToolRule(gate=fn)` | your code returns `Allow()`, `Deny("...")` or `AskCaller("...")`. An error or a timeout (20 s) denies |
| `ToolRule(effect="irreversible")` and nothing else | the caller is asked a question made from the arguments |
| `read_only=["lookup"]` | short for `ToolRule(effect="read")` |

```python
# rules.py
from easyv2v import Allow, AskCaller, ConversationView, Deny, ToolCall, ToolRule


async def refund_gate(call: ToolCall, view: ConversationView) -> Allow | AskCaller | Deny:
    cents = call.arguments["cents"]
    if cents > 5_000:
        return Deny("Refunds over 50 dollars need a manager.")
    return AskCaller(f"Shall I refund {cents // 100} dollars?") if cents > 1_000 else Allow()


RULES = {"issue_refund": ToolRule(effect="irreversible", gate=refund_gate, status_label="arranging the refund")}
```

- A tool without a rule counts as a **write**. It runs, but waits until the caller has been quiet for 0.7 s, so that a last-second
  correction still counts. Name your lookups in `read_only=` to spare them that wait.
- The same write with the same arguments runs once in a task. A repeat gets the recorded result. `ToolCall.idempotency_key` is
  there for your own backend. It is unique to one call: a new call of the same conversation gets other keys.
- `status_label` is what the voice may say while the tool runs. Write what is true: "arranging the refund", not "refunded".
- When the framework itself pauses for approval (`needs_approval`, `requires_approval`, `interrupt()`), the caller is asked. A `gate`
  on that tool answers in place of the caller. `VoiceApp(approvals=fn)` does so for all of them.
- Never let callers approve their own money. What they said is the model's report of what they said.

## Memory

- By default each call is a conversation of its own. `conversation_id=lambda info: info.caller_id` gives a phone number its own.
  A withheld number has no caller id (`None`), and such a call is again a conversation of its own.
- What outlives the process depends on your framework: a LangGraph checkpointer (an async one, for example
  `AsyncSqliteSaver`), `OpenAIAgents(agent, session_factory=...)`, `PydanticAI(agent, history=...)`.
- A run that is cancelled leaves nothing in the framework's memory. An answer that the caller never heard is named as such in the
  next request.
- `stateless(agent)` uses no memory of the framework, and sends the recent turns with every request.

## What the gate does not cover

- Tools that a vendor runs on its own servers, MCP servers given to an agent, and code outside tools. The banner names what it can
  see. `allow_ungated=[...]` on `OpenAIAgents` and `PydanticAI` states that you accept it.
- LangChain provider tools given as plain dicts, tools bound to the model, and tools of nested agents are **not** named.
- Without `EasyV2VGate()`, a LangGraph or LangChain agent cannot wait. `confirm=` is an error at startup (E108). A gate that waits,
  or a write while the caller is talking, ends the run.
- LangGraph handoffs: a tool that returns `Command(goto=...)` moves the graph once per request. If the agents may hand over to each
  other and back, give each handoff tool `ToolRule(repeatable=True)`. Otherwise the same call a second time is refused, and the
  agent is told that nothing was handed over.
- A sync tool that was cancelled or timed out keeps running in its thread. Its result is dropped.

[examples/](../examples/) has a file for each framework, and type-checked recipes for the Claude Agent SDK, LlamaIndex and a
plain HTTP endpoint. `register_brain()` adds an adapter of your own.
