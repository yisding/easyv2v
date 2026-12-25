"""Recipes, type-checked only: agents without an adapter, wrapped in a plain function. Never run against live services.

easyv2v cannot see the tool calls of these agents, so stages, gates and confirmations do not cover their tools. What
still works: requests rebuilt from the transcript, revisions, recovery of missed hand-offs, and receipts.

    pip install llama-index-core httpx
"""

import os
from typing import Any

import httpx
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.llms import LLM
from llama_index.core.workflow import Context

from easyv2v import Answer, BrainContext, BrainTask, VoiceApp


def llama_index_app(llm: LLM) -> VoiceApp:
    """LlamaIndex. Its Context is the memory, one per conversation."""
    faq = FunctionAgent(name="faq", system_prompt="Answer questions about the shop.", llm=llm)

    async def agent(request: str, ctx: BrainContext) -> str:
        return str(await faq.run(request, ctx=ctx.memory.setdefault("llama_index", Context(faq))))

    return VoiceApp("You are a shop assistant.", agent=agent, agent_can=["answer questions about the shop"])


def endpoint_app(url: str, model: str) -> VoiceApp:
    """Any endpoint that speaks the Responses API. It keeps the memory: we send the id of the response before."""
    async def agent(task: BrainTask, ctx: BrainContext) -> Answer:
        body: dict[str, Any] = {"model": model, "input": task.render()}
        if previous := ctx.memory.get("response_id"):
            body["previous_response_id"] = previous
        async with httpx.AsyncClient(timeout=task.deadline_s) as client:
            reply = await client.post(f"{url}/responses", json=body,
                                      headers={"Authorization": f"Bearer {os.environ['AGENT_API_KEY']}"})
        reply.raise_for_status()
        response = reply.json()
        if ctx.current:                                    # a superseded run leaves no trace in the memory
            ctx.memory["response_id"] = response["id"]
        return Answer("".join(part["text"] for item in response["output"] if item["type"] == "message"
                              for part in item["content"] if part["type"] == "output_text"))

    return VoiceApp("You are the voice of Acme support.", agent=agent, agent_can=["look up and change orders"])


if __name__ == "__main__":
    endpoint_app(os.environ["AGENT_URL"], os.environ["AGENT_MODEL"]).run("local")
