"""Adapter for PydanticAI."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain, Deps, Memory


def PydanticAI(agent: Any, *, deps: Deps = None, history: Any = None, allow_ungated: Sequence[str] = (),
               memory: Memory = "thread", window: int = 12) -> Brain:
    raise NotImplementedError("WP8")
