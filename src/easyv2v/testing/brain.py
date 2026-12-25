"""`ScriptedBrain`: an agent for tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from easyv2v.brains.protocol import Answer, BrainInfo, Progress, ToolControl
from easyv2v.errors import EasyV2VError
from easyv2v.text import trailing_question
from easyv2v.tools import Deny, Replayed, ToolRefused

if TYPE_CHECKING:
    from easyv2v.brains.protocol import BrainContext, BrainEvent, BrainTask, BrainThread, Question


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
    """A Brain with a timed script: Progress, tool calls through the gateway, questions, then an Answer.

    An Answer or a str ends a run. What follows it is for the next task; the last part repeats. A task that is restarted
    starts its own part again."""
    def __init__(self, *steps: Step, steer: bool = False, cancel_ms: int = 0) -> None:
        self._parts: list[list[Step]] = [[]]
        for step in steps:
            if self._parts[-1] and isinstance(self._parts[-1][-1], Answer | str):
                self._parts.append([])
            self._parts[-1].append(step)
        self._steer = steer
        self._cancel_s = cancel_ms / 1000                  # how long a cancelled run takes to end
        self._tasks: list[BrainTask] = []

    @property
    def info(self) -> BrainInfo:
        return BrainInfo(name="scripted", tools=ToolControl.INTERCEPT, memory="none", steer=self._steer)

    async def open(self, conversation_id: str) -> BrainThread:
        return _ScriptedThread(self)

    @property
    def tasks(self) -> tuple[BrainTask, ...]:
        # every task it was given, for assertions on the request text
        return tuple(self._tasks)


class _ScriptedThread:
    def __init__(self, brain: ScriptedBrain) -> None:
        self._brain = brain
        self._seen: list[str] = []                         # task ids of this conversation, in order
        self._calls = 0

    async def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
        self._brain._tasks.append(task)
        if task.id not in self._seen:
            self._seen.append(task.id)
        parts = self._brain._parts
        ending = Answer("The script has no answer.", status="failed")
        try:
            for step in parts[min(self._seen.index(task.id), len(parts) - 1)]:
                if isinstance(step, Answer | str):
                    yield _answer(step)
                    return
                if isinstance(step, Progress):
                    yield step
                elif isinstance(step, Wait):
                    await asyncio.sleep(step.seconds)
                elif isinstance(step, Call):
                    try:
                        self._calls += 1
                        await _call(step, ctx, f"scripted{self._calls}")
                    except ToolRefused as refused:         # an agent sees the refusal and goes on
                        ending = Answer(refused.reason, status="failed")
                else:
                    reply = await ctx.ask(step.question)
                    if reply.kind not in ("yes", "text"):
                        yield Answer(f"The caller did not agree ({reply.kind}).", status="failed")
                        return
            yield ending
        except asyncio.CancelledError:
            await asyncio.sleep(self._brain._cancel_s)
            raise

    async def steer(self, task: BrainTask) -> bool:
        if self._brain._steer:
            self._brain._tasks.append(task)
        return self._brain._steer

    async def aclose(self) -> None:
        return None


async def _call(step: Call, ctx: BrainContext, call_id: str) -> None:
    """Through the gateway. A tool that nobody gave a body still passes the gate, and then does nothing."""
    try:
        await ctx.tools.call(step.tool, **step.arguments)
    except EasyV2VError as problem:
        if problem.code != "EASYV2V_E107":
            raise
        ruling = await ctx.tools.admit(step.tool, step.arguments, call_id)
        if isinstance(ruling, Deny):
            raise ToolRefused(ruling.reason) from None
        if not isinstance(ruling, Replayed):
            await ctx.tools.run(call_id, _nothing)


async def _nothing() -> str:
    return "done"


def _answer(step: Answer | str) -> Answer:
    if isinstance(step, Answer):
        return step
    question = trailing_question(step)
    return Answer(step) if question is None else Answer(step, status="needs_input", next=question)
