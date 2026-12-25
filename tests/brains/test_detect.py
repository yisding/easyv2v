"""Which adapter an agent object gets, and what is refused."""

from __future__ import annotations

import importlib
import sys
import types
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

from easyv2v.brains import protocol
from easyv2v.brains.detect import detect, stateless
from easyv2v.brains.plain import PlainBrain, tool_loop
from easyv2v.errors import EasyV2VError
from easyv2v.testing.brain import ScriptedBrain

pytestmark = pytest.mark.usefixtures("stand_ins")

ADAPTERS = {"easyv2v.brains.openai_agents": "OpenAIAgents", "easyv2v.brains.pydantic_ai": "PydanticAI",
            "easyv2v.brains.langgraph": "LangGraph"}


class Built:
    """What the replaced adapters return: which one was called, and how."""
    def __init__(self, adapter: str, agent: object, options: dict[str, Any]) -> None:
        self.adapter, self.agent, self.options = adapter, agent, options


@pytest.fixture(autouse=True)
def adapters(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Record the choice; the adapters themselves are tested elsewhere."""
    def recorder(name: str) -> Any:
        return lambda agent, **options: Built(name, agent, options)
    for module, name in ADAPTERS.items():
        monkeypatch.setattr(importlib.import_module(module), name, recorder(name))
    registered: list[Any] = []
    monkeypatch.setattr(protocol, "REGISTERED", registered)
    monkeypatch.setattr(sys.modules["easyv2v.brains.detect"], "REGISTERED", registered)
    yield


def chosen(agent: object) -> str:
    brain: Any = detect(agent)
    return str(brain.adapter)


def refused(agent: object, code: str) -> EasyV2VError:
    with pytest.raises(EasyV2VError) as caught:
        detect(agent)
    assert caught.value.code == f"EASYV2V_{code}"
    return caught.value


def fake(module: str, name: str, **members: Any) -> Any:
    return type(name, (), {"__module__": module, **members})()


def test_detection_order_and_refusals() -> None:
    from agents import Agent
    from agents.realtime import RealtimeAgent
    from langchain_core.runnables import RunnableLambda
    from langgraph.graph import END, START, StateGraph
    from pydantic_ai import Agent as PydanticAgent

    # 1 a Brain is used as it is, even if a registered adapter would match it
    brain = ScriptedBrain("hi")
    custom = ScriptedBrain("custom")
    protocol.register_brain(lambda agent: agent is brain or isinstance(agent, int), lambda agent: custom)
    assert detect(brain) is brain
    # 2 a registered adapter comes before everything that is built in
    text_agent = Agent(name="desk")
    assert detect(7) is custom
    protocol.register_brain(lambda agent: agent is text_agent, lambda agent: brain)
    assert detect(text_agent) is brain
    # 3 voice agents
    for voice in (RealtimeAgent(name="voice"), fake("other", "Bot", create_realtime_session=lambda self: None)):
        assert "model=" in refused(voice, "E109").fix
    # 4 to 7 frameworks. A compiled graph is a Runnable too
    graph: Any = StateGraph(dict)
    graph.add_node("n", lambda state: state)
    graph.add_edge(START, "n")
    graph.add_edge("n", END)
    assert chosen(PydanticAgent("test")) == "PydanticAI"
    assert chosen(Agent(name="desk")) == "OpenAIAgents"
    assert chosen(graph.compile()) == "LangGraph"
    assert chosen(RunnableLambda(lambda text: text)) == "LangGraph"
    assert "compile" in refused(graph, "E104").fix
    # 8 known objects without an adapter get the wrapper that works
    llama = fake("llama_index.core.agent.workflow", "FunctionAgent", __call__=lambda self, text: text)
    assert "async def agent(request: str) -> str" in refused(llama, "E104").fix
    assert "async def" in refused(fake("workflows.workflow", "Workflow"), "E104").fix
    for name in ("ClaudeSDKClient", "ClaudeAgentOptions"):
        assert "examples/agent_claude_sdk.py" in refused(fake("claude_agent_sdk", name), "E104").fix
    assert "HTTP client" in refused("https://example.com/agent", "E104").fix

    # 9 functions
    async def streamed(request: str) -> AsyncIterator[str]:
        yield request

    async def awaited(request: str) -> str:
        return request
    for function in (streamed, awaited, lambda request: request):
        assert isinstance(detect(function), PlainBrain)
    # 10 anything else
    for thing in (object(), None, 3.5, "a prompt"):
        assert "LangGraph" in refused(thing, "E104").fix


def test_functions_that_cannot_be_agents_are_refused() -> None:
    def nothing() -> str:
        return ""

    def three(a: str, b: str, c: str) -> str:
        return a + b + c

    def generator(request: str) -> Iterator[str]:
        yield request

    async def agent(request: str) -> str:
        return request
    for wrong in (nothing, three, generator, ScriptedBrain):
        refused(wrong, "E104")
    assert "without calling it" in refused(agent("x"), "E104").fix


def test_frameworks_that_are_not_imported_are_not_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("agents", "agents.realtime", "pydantic_ai.agent", "langgraph.pregel", "langgraph.graph",
                 "langchain_core.runnables"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    before = set(sys.modules)
    refused(types.SimpleNamespace(), "E104")
    assert {name.split(".")[0] for name in set(sys.modules) - before} <= {"easyv2v"}


def test_stateless_rebuilds_with_window_memory() -> None:
    from agents import Agent

    async def agent(request: str) -> str:
        return request

    async def chat(messages: Any, schemas: Any) -> Any: ...
    framework: Any = stateless(Agent(name="desk"), turns=6)
    assert (framework.adapter, framework.options) == ("OpenAIAgents", {"memory": "window", "window": 6})
    default: Any = stateless(Agent(name="desk"))
    assert default.options["window"] == 12
    assert detect(agent).info.memory == "none"
    assert stateless(agent, turns=6).info.memory == "window"
    loop = tool_loop(chat, tools=[])
    assert stateless(loop) is loop
    scripted = ScriptedBrain("hi")
    assert stateless(scripted) is scripted


def test_stateless_refuses_a_finished_adapter_with_thread_memory() -> None:
    from easyv2v.brains.protocol import BrainInfo, ToolControl

    class Threaded:
        info = BrainInfo(name="mine", tools=ToolControl.INTERCEPT, memory="thread")

        async def open(self, conversation_id: str) -> Any: ...
    with pytest.raises(EasyV2VError) as caught:
        stateless(Threaded())
    assert "stateless()" in caught.value.fix
