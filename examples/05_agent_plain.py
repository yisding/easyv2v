"""No framework: a tool loop over your own chat function. Every tool call passes the gate.

    export OPENAI_API_KEY=... && python examples/05_agent_plain.py      # needs easyv2v[local,aec]
    python examples/05_agent_plain.py --scripted                        # no key: a scripted voice and caller
"""

import sys
from typing import Any

from easyv2v import VoiceApp, tool
from easyv2v.brains import ChatReply, ChatToolCall, tool_loop


@tool(effect="read", when="the caller asks which times are free", status_label="checking the calendar")
async def free_slots(day: str) -> list[str]:
    """Open appointment times for a day."""
    return ["9:30", "11:00"] if day == "thursday" else []


@tool(confirm="Shall I book {day} at {time}?", when="the caller picks a time", status_label="booking the slot")
async def book_slot(day: str, time: str) -> str:
    """Book an appointment."""
    return f"Booked {day} at {time}."


async def chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatReply:
    """A fake. Send `messages` and `tools` to your text model here, and return its text or its tool calls."""
    last = messages[-1]
    if last["role"] == "tool":
        return ChatReply(text=f"The calendar says: {last['content']}")
    if "book" in last["content"].rpartition("Request:")[2].lower():        # the words before it are context
        return ChatReply(calls=[ChatToolCall("c2", "book_slot", {"day": "thursday", "time": "9:30"})])
    return ChatReply(calls=[ChatToolCall("c1", "free_slots", {"day": "thursday"})])


app = VoiceApp("You are a clinic receptionist.",
               agent=tool_loop(chat, tools=[free_slots, book_slot], instructions="Use the tools. Be brief."))


def scripted() -> None:
    from easyv2v.testing import rehearse

    with rehearse(app) as call:
        call.caller_says("Which times are free on Thursday?")
        call.run_until_quiet()
        call.caller_says("Please book nine thirty")
        call.run_until(lambda call: call.voice_said("Shall I book"))
        call.caller_says("Yes please")
        call.run_until_quiet()
        for name in ("free_slots", "book_slot"):
            print(f"{name}: ran {call.tool(name).ran}")
        for task in call.report.tasks:
            print(f"{task.id} told: {task.told}, {task.answer}")


if __name__ == "__main__":
    scripted() if "--scripted" in sys.argv else app.run("local")
