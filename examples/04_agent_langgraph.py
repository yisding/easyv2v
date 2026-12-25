"""A LangGraph agent with a checkpointer. A tool that calls interrupt() is parked until the caller has answered.

    export OPENAI_API_KEY=... && python examples/04_agent_langgraph.py      # needs langchain-openai and easyv2v[local,aec]
    python examples/04_agent_langgraph.py --scripted                        # no key: LangChain's fake chat model
"""

import sys
from typing import Any

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from easyv2v import VoiceApp
from easyv2v.brains import EasyV2VGate, LangGraph

SCRIPTED = "--scripted" in sys.argv
if SCRIPTED:
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    class TextModel(GenericFakeChatModel):
        def bind_tools(self, tools: Any, **options: Any) -> Any:
            return self

    MY_MODEL: Any = TextModel(messages=iter([
        AIMessage("", tool_calls=[{"name": "order_taxi", "args": {"time": "seven"}, "id": "c1"}]),
        AIMessage("The taxi is ordered for seven."),
        AIMessage("The taxi is for seven, as ordered before.")]))
else:                                                      # configurable_fields: the client is built at the first request
    MY_MODEL = init_chat_model("openai:gpt-5", configurable_fields=("model",))


@tool
async def order_taxi(time: str) -> str:
    """Order a taxi."""
    reply = interrupt({"ask": f"A taxi at {time} costs thirty dollars. Shall I order it?"})
    return f"Ordered for {time}." if reply["ok"] else "The caller did not agree. Nothing was ordered."


graph = create_agent(MY_MODEL, tools=[order_taxi], middleware=[EasyV2VGate()], checkpointer=InMemorySaver())
app = VoiceApp(
    "You are the voice of a hotel desk.",
    # question= and resume= are needed because this graph interrupts with a payload of its own shape
    agent=LangGraph(graph, question=lambda value: value["ask"], resume=lambda reply: {"ok": reply.approved}),
    conversation_id=lambda info: info.caller_id or "",     # becomes the thread_id; "" = the session id
    delegate_when=["the caller wants a taxi"],
)


def scripted() -> None:
    from easyv2v.testing import rehearse

    with rehearse(app) as call:
        call.caller_says("I need a taxi at seven")
        call.run_until(lambda call: call.voice_said("Shall I order it"))
        print("parked on the question, ran:", call.tool("order_taxi").ran)
        call.caller_says("Yes please")
        call.run_until_quiet()
        print("after the yes, ran:", call.tool("order_taxi").ran)
        call.caller_says("When is my taxi coming?")
        call.run_until_quiet()
        for task in call.report.tasks:
            print(f"{task.id} told: {task.told}, {task.answer}")
    config: Any = {"configurable": {"thread_id": call.session.conversation_id}}
    print("requests in the checkpointed thread:", sum(message.type == "human" for message in graph.get_state(config).values["messages"]))


if __name__ == "__main__":
    scripted() if SCRIPTED else app.run("local")
