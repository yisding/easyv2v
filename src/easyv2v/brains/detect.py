"""Finds the adapter for an agent object."""

from __future__ import annotations

import importlib
import inspect
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from easyv2v.brains.protocol import REGISTERED
from easyv2v.errors import error

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain

# (module, class, our adapter). Only modules that the developer has imported are looked at. The order matters: a compiled
# graph is also a Runnable
_FRAMEWORKS = (
    ("pydantic_ai.agent", "AbstractAgent", "easyv2v.brains.pydantic_ai", "PydanticAI"),
    ("agents", "Agent", "easyv2v.brains.openai_agents", "OpenAIAgents"),
    ("langgraph.pregel", "Pregel", "easyv2v.brains.langgraph", "LangGraph"),
    ("langchain_core.runnables", "Runnable", "easyv2v.brains.langgraph", "LangGraph"),
)
_ACCEPTED = ("a function (async, sync or an async generator), an OpenAI Agents SDK Agent, a PydanticAI Agent, a compiled "
             "LangGraph graph, a LangChain Runnable, or an object with `info` and `open` (a Brain)")
_LLAMA_INDEX = ("wrap it in three lines:\n"
                "    async def agent(request: str) -> str:\n"
                "        return str(await my_agent.run(request))\n"
                "then pass agent=agent. Its tools are not gated; examples/agent_wrappers.py has more")
_CLAUDE_SDK = ("use the recipe examples/agent_claude_sdk.py: an async generator (task: BrainTask, ctx: BrainContext) with one "
               "ClaudeSDKClient in ctx.memory and a PreToolUse hook that awaits ctx.tools.admit()")
_ENDPOINT = ("wrap it with your own HTTP client:\n"
             "    async def agent(request: str) -> str:\n"
             "        reply = await client.post(URL, json={\"input\": request})\n"
             "        return reply.json()[\"text\"]\n"
             "then pass agent=agent. Tools on that server are not gated; examples/agent_wrappers.py has more")


def detect(agent: object) -> Brain:
    # the ordered detection of 5.8; E104, E109
    return _find(agent)()


def stateless(agent: object, *, turns: int = 12) -> Brain:
    # in brains/detect.py: detect, then rebuild the adapter with
    # memory="window", window=turns
    return _find(agent)(memory="window", window=turns)


def _find(agent: Any) -> Callable[..., Brain]:
    """How to build the adapter. Called with memory= and window=, or with nothing for the adapter's defaults."""
    if hasattr(agent, "info") and hasattr(agent, "open") and not isinstance(agent, type):
        return lambda **options: _again(cast("Brain", agent), options)
    for matches, build in REGISTERED:
        if matches(agent):
            return lambda **options: _again(build(agent), options)
    if hasattr(agent, "create_realtime_session") or _is_a(agent, "agents.realtime", "RealtimeAgent"):
        raise error("E109", message=f"{type(agent).__name__} is itself a voice agent",
                    fix="pass a text agent; the voice is chosen with model=")
    for module, name, home, adapter in _FRAMEWORKS:
        if _is_a(agent, module, name):
            return lambda **options: cast("Brain", getattr(importlib.import_module(home), adapter)(agent, **options))
    _refuse_known(agent)
    if callable(agent):
        plain = importlib.import_module("easyv2v.brains.plain").PlainBrain(agent)     # E104 for a signature that cannot work
        return lambda **options: _again(plain, options)
    raise _not_an_agent(agent, f"pass {_ACCEPTED}")


def _again(brain: Brain, options: dict[str, Any]) -> Brain:
    """A finished adapter, rebuilt with a window if stateless() asked for one."""
    if not options:
        return brain
    rebuild = getattr(brain, "_windowed", None)
    if rebuild is not None:
        return cast("Brain", rebuild(options["window"]))
    if brain.info.memory != "thread":
        return brain                                       # it keeps no memory of its own
    raise error("E104", message=f"stateless() cannot rebuild the adapter {brain.info.name!r}",
                fix='pass the framework\'s own agent object to stateless(), or build the adapter with memory="window"')


def _refuse_known(agent: Any) -> None:
    """Things people try, with the wrapper that works."""
    modules = {kind.__module__.split(".")[0] for kind in type(agent).__mro__} | {getattr(agent, "__module__", "") or ""}
    names = {kind.__name__ for kind in type(agent).__mro__}
    if modules & {"llama_index", "llama_index_workflows", "workflows"}:
        raise _not_an_agent(agent, _LLAMA_INDEX)
    if names & {"ClaudeSDKClient", "ClaudeAgentOptions"}:
        raise _not_an_agent(agent, _CLAUDE_SDK)
    if isinstance(agent, str):
        if agent.strip().lower().startswith(("http://", "https://")):
            raise error("E104", message="a URL is not an agent", fix=_ENDPOINT)
        raise error("E104", message="a string is not an agent", fix=f"pass {_ACCEPTED}")
    if _is_a(agent, "langgraph.graph", "StateGraph"):
        raise _not_an_agent(agent, "compile the graph first: agent=graph.compile(checkpointer=InMemorySaver())")
    if inspect.iscoroutine(agent) or inspect.isasyncgen(agent):
        agent.close() if inspect.iscoroutine(agent) else None
        raise _not_an_agent(agent, "pass the function itself, without calling it")


def _not_an_agent(agent: object, fix: str) -> Exception:
    return error("E104", message=f"{type(agent).__name__} cannot be used as an agent as it is", fix=fix)


def _is_a(agent: object, module: str, name: str) -> bool:
    kind = getattr(sys.modules.get(module), name, None)
    return isinstance(kind, type) and isinstance(agent, kind)
