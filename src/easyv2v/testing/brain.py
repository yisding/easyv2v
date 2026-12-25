"""`ScriptedBrain`: an agent for tests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from easyv2v.brains.protocol import Answer, Progress

if TYPE_CHECKING:
    from easyv2v.brains.protocol import BrainInfo, BrainTask, BrainThread, Question


@dataclass(frozen=True, slots=True)
class Wait:
    seconds: float


@dataclass(frozen=True, slots=True, init=False)
class Call:
    tool: str
    arguments: Mapping[str, Any]
    def __init__(self, tool: str, **arguments: Any) -> None:
        object.__setattr__(self, "tool", tool)
        object.__setattr__(self, "arguments", arguments)


@dataclass(frozen=True, slots=True)
class Ask:
    question: Question


Step = Answer | Progress | Wait | Call | Ask | str     # a str is a plain-string answer, as a framework agent would return


class ScriptedBrain:
    """A Brain with a timed script: Progress, tool calls through the gateway, questions, then an Answer."""
    def __init__(self, *steps: Step, steer: bool = False, cancel_ms: int = 0) -> None:
        raise NotImplementedError("WP3")

    @property
    def info(self) -> BrainInfo:
        raise NotImplementedError("WP3")

    async def open(self, conversation_id: str) -> BrainThread:
        raise NotImplementedError("WP3")

    @property
    def tasks(self) -> tuple[BrainTask, ...]:
        # every task it was given, for assertions on the request text
        raise NotImplementedError("WP3")
