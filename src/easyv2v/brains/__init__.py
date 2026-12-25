"""Agent adapters. `agent=obj` finds the right one; construct one here only for its own options."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.brains.detect import stateless as stateless
    from easyv2v.brains.langgraph import (
        EasyV2VGate as EasyV2VGate,
        LangGraph as LangGraph,
    )
    from easyv2v.brains.openai_agents import OpenAIAgents as OpenAIAgents
    from easyv2v.brains.plain import (
        Chat as Chat,
        ChatReply as ChatReply,
        ChatToolCall as ChatToolCall,
        tool_loop as tool_loop,
    )
    from easyv2v.brains.protocol import Deps as Deps, Memory as Memory, register_brain as register_brain
    from easyv2v.brains.pydantic_ai import PydanticAI as PydanticAI

# module -> the names it provides; nothing is imported before one of them is used
_EXPORTS: dict[str, str] = {
    "easyv2v.brains.openai_agents": "OpenAIAgents",
    "easyv2v.brains.pydantic_ai": "PydanticAI",
    "easyv2v.brains.langgraph": "LangGraph EasyV2VGate",
    "easyv2v.brains.detect": "stateless",
    "easyv2v.brains.plain": "tool_loop Chat ChatReply ChatToolCall",
    "easyv2v.brains.protocol": "register_brain Deps Memory",
}
_HOME = {name: module for module, names in _EXPORTS.items() for name in names.split()}
__all__ = list(_HOME)


def __getattr__(name: str) -> Any:
    module = _HOME.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
