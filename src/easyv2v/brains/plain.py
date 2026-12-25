"""Agents without a framework: callables, async generators and a tool loop."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain
    from easyv2v.tools import ToolSpec


@dataclass(frozen=True, slots=True)
class ChatToolCall:
    id: str; name: str; arguments: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ChatReply:
    text: str = ""
    calls: Sequence[ChatToolCall] = ()


Chat = Callable[[list[dict[str, Any]], list[dict[str, Any]]], Awaitable[ChatReply]]
    # (messages, tool schemas) -> reply. Messages are {"role": "system" | "user" | "assistant" | "tool", "content": str, ...};
    # tool schemas are {"name", "description", "parameters"}. The developer adapts their own client in about ten lines


def tool_loop(chat: Chat, *, tools: Sequence[Callable[..., Any] | ToolSpec], instructions: str = "",
              max_steps: int = 8) -> Brain:
    # in brains/plain.py: every call goes through ctx.tools
    raise NotImplementedError("WP3")
