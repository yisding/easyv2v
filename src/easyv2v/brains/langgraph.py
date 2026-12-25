"""Adapter for LangGraph graphs and LangChain agents."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain, Memory, Reply


def LangGraph(graph: Any, *, input: Callable[[str], Any] | None = None, config: Any = None,
              question: Callable[[Any], str] | None = None, resume: Callable[[Reply], Any] | None = None,
              memory: Memory = "thread", window: int = 12) -> Brain:
    raise NotImplementedError("WP8")


def EasyV2VGate() -> Any:
    # LangChain middleware for create_agent (awrap_tool_call)
    raise NotImplementedError("WP8")
