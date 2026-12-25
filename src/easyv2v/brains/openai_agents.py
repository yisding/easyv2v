"""Adapter for the OpenAI Agents SDK."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain, Deps, Memory


def OpenAIAgents(agent: Any, *, session_factory: Callable[[str], Any] | None = None, context: Deps = None,
                 run_config: Any = None, max_turns: int = 10, allow_ungated: Sequence[str] = (),
                 memory: Memory = "thread", window: int = 12) -> Brain:
    raise NotImplementedError("WP8")
