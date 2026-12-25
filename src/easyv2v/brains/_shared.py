"""What the three framework adapters share: the request text, approvals, refusals and the answer of a framework run."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
from collections.abc import Awaitable, Mapping
from typing import TYPE_CHECKING, Any, TypeVar

from easyv2v.brains.plain import text_answer
from easyv2v.brains.protocol import Answer, Question
from easyv2v.errors import error

if TYPE_CHECKING:
    from easyv2v.brains.protocol import BrainContext, BrainTask, Reply
    from easyv2v.view import CallHandle

T = TypeVar("T")


class _ToolFailure(Exception):
    """A tool failed and the framework turned that into a text for the model. Raised through gateway.run(), so that the
    failure is recorded as one; the adapter then hands `output` to the model."""
    def __init__(self, reason: str, output: Any) -> None:
        super().__init__(reason)
        self.output = output


def _check_memory(memory: str, window: int) -> None:
    if memory not in ("thread", "window"):
        raise error("E101", message=f"there is no memory {memory!r}", fix='use memory="thread" or memory="window"')
    if window < 0:
        raise error("E101", message=f"window={window} is not a number of turns", fix="use window=0 or more")


def _request(task: BrainTask, window: int | None) -> str:
    """The text of a run. With a window, the last turns are sent again and the agent is told each time who is asking."""
    if window is not None:
        task = dataclasses.replace(task, new_turns=task.transcript[-window:] if window else (), first=True)
    return task.render()


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def _per_call(option: Any, call: CallHandle) -> Any:
    """An adapter option that is a value, or a function of the call. None: what VoiceApp(deps=) gave this call."""
    if option is None:
        return call.deps
    return await _maybe_await(option(call)) if callable(option) else option


def _framework_answer(value: Any) -> Answer:
    """What a framework returned. Structured output is told as JSON, and kept as `data`."""
    if value is None or isinstance(value, str | Answer):
        return text_answer(value)
    dump = getattr(value, "model_dump", None)
    plain = dump(mode="json") if callable(dump) else dataclasses.asdict(value) if dataclasses.is_dataclass(
        value) and not isinstance(value, type) else value
    return Answer(json.dumps(plain, ensure_ascii=False, default=str), data=value)


async def _approval(ctx: BrainContext, name: str, arguments: Mapping[str, Any], call_id: str) -> str | None:
    """The framework paused for an approval. None: approved. Otherwise the reason, for the agent to read."""
    closed = ctx.tools.allowed_now(name)                   # first: nobody is asked about a tool that the stage has closed
    if closed is not None:
        return closed.reason
    details = ", ".join(f"{key.replace('_', ' ')} {_said(value) or 'none'}" for key, value in arguments.items())
    question = Question(f"Shall I go ahead with {name.replace('_', ' ')}{': ' if details else ''}{details}?")
    reply = await ctx.ask(question, tool=name, arguments=arguments, call_id=call_id)
    return None if reply.approved else _refusal(name, reply)


def _said(value: Any) -> str:
    """An argument as it is read out: the single values inside it, without brackets and keys."""
    if isinstance(value, Mapping):
        value = list(value.values())
    if isinstance(value, list | tuple | set | frozenset):
        return " ".join(filter(None, map(_said, value)))
    return "" if value is None else str(value).strip()


def _refusal(name: str, reply: Reply) -> str:
    why = {"timeout": "there was no answer in time", "superseded": "the request has changed", "closed": "the call is ending"}
    return f"DENIED: {name} was not approved: {reply.text.strip().rstrip('.') or why.get(reply.kind, 'no clear yes')}. " \
           "It has NOT happened."


async def _settled(work: Awaitable[T]) -> T:
    """Wait for a change of the agent's memory to its end, also when this task is cancelled meanwhile."""
    task = asyncio.ensure_future(work)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as stop:
            cancelled = stop
    if cancelled is not None:
        if not task.cancelled():
            task.exception()                               # retrieved; the cancellation matters more
        raise cancelled
    return task.result()


def _first_line(text: str | None) -> str:
    return next(iter((text or "").strip().splitlines()), "").strip()
