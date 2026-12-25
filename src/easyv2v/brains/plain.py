"""Agents without a framework: callables, async generators and a tool loop."""

from __future__ import annotations

import asyncio
import inspect
import json
import typing
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from easyv2v.brains.protocol import Answer, BrainContext, BrainInfo, BrainTask, Progress, ToolControl
from easyv2v.errors import error
from easyv2v.text import trailing_question
from easyv2v.tools import ToolRefused, ToolSpec, tool_spec

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain, BrainEvent, BrainThread

_MEMORY = "easyv2v.tool_loop"                              # the key in ctx.memory
_WINDOW = 12                                               # runs that tool_loop remembers
_GETS_TEXT = "{} gets the request as text: annotate its first parameter as BrainTask to get the whole task"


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


def text_answer(value: object) -> Answer:
    """What an agent returned, as an Answer. For every adapter: a trailing question becomes `next`."""
    if isinstance(value, Answer):
        return value
    text = "" if value is None else str(value).strip()
    if not text:
        return Answer("The agent gave no answer.", status="failed")
    if text.rstrip(".") == "NOTHING_TO_DO":
        return Answer("", status="nothing_to_do")
    question = trailing_question(text)
    return Answer(text) if question is None else Answer(text, status="needs_input", next=question)


class PlainBrain:
    """A function as an agent: async, sync (in a worker thread) or an async generator."""
    tool_specs: tuple[ToolSpec, ...]                       # only on what tool_loop() returns
    def __init__(self, fn: Callable[..., Any], *, window: int | None = None, info: BrainInfo | None = None) -> None:
        self._fn = fn
        self._window = window                              # turns to resend with every task; None: only what is new
        self._rich, self._context, unclear = _parameters(fn)
        name = getattr(fn, "__name__", type(fn).__name__)
        self._info = info or BrainInfo(name=name, tools=ToolControl.INTERCEPT,
                                       memory="none" if window is None else "window",
                                       ungated=("anything the function does directly",),
                                       notes=(f"W112: {error('W112').message}",) if unclear else ())

    @property
    def info(self) -> BrainInfo:
        return self._info

    async def open(self, conversation_id: str) -> BrainThread:
        return _PlainThread(self)

    def _windowed(self, turns: int) -> Brain:
        """What stateless() returns. An agent that brings its own BrainInfo already keeps a window."""
        return PlainBrain(self._fn, window=turns) if self._info.memory == "none" else self

    async def _events(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
        if self._window is not None:
            task = replace(task, new_turns=task.transcript[-self._window:] if self._window else (), first=True)
        given: list[Any] = [task if self._rich else task.render(), *([ctx] if self._context else [])]
        result: Any
        if _is(inspect.isasyncgenfunction, self._fn) or _is(inspect.iscoroutinefunction, self._fn):
            result = self._fn(*given)
        else:
            result = await asyncio.to_thread(self._fn, *given)
        if inspect.isawaitable(result):
            result = await result
        if not isinstance(result, AsyncIterator):
            yield text_answer(result)
            return
        said: list[str] = []
        try:
            async for item in result:
                if isinstance(item, Answer):
                    yield item
                    return
                if isinstance(item, Progress):
                    yield item
                elif item is not None:
                    said.append(str(item))                 # text may come in pieces
        finally:
            await getattr(result, "aclose", _nothing)()
        yield text_answer("".join(said))


class _PlainThread:
    def __init__(self, brain: PlainBrain) -> None:
        self._brain = brain

    async def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
        events = self._brain._events(task, ctx)
        try:
            async for event in events:
                yield event
        except ToolRefused as refused:
            yield Answer(refused.reason, status="failed")
        except AttributeError as failure:                  # `task.request` in a function that was given the text
            if self._brain._rich or not isinstance(failure.obj, str) or not hasattr(task, failure.name or ""):
                raise
            raise TypeError(f"{failure}. {_GETS_TEXT.format(self._brain.info.name)}") from failure
        finally:
            await getattr(events, "aclose", _nothing)()

    async def steer(self, task: BrainTask) -> bool:
        return False

    async def aclose(self) -> None:
        return None


def tool_loop(chat: Chat, *, tools: Sequence[Callable[..., Any] | ToolSpec], instructions: str = "",
              max_steps: int = 8) -> Brain:
    # in brains/plain.py: every call goes through ctx.tools
    if max_steps < 1:
        raise error("E101", option="max_steps", message=f"max_steps={max_steps} leaves no step for an answer",
                    fix="use max_steps=1 or more")
    specs = {spec.name: spec for spec in map(tool_spec, tools)}
    schemas = [{"name": spec.name, "description": spec.description, "parameters": dict(spec.parameters)}
               for spec in specs.values()]
    system = [{"role": "system", "content": instructions}] if instructions else []

    async def loop(task: BrainTask, ctx: BrainContext) -> Answer:
        runs: list[tuple[bool, list[dict[str, Any]]]] = ctx.memory.get(_MEMORY, [])[-_WINDOW:]
        first = not any(introduced for introduced, _ in runs)      # the voice addendum must be among what is sent
        turn: list[dict[str, Any]] = [{"role": "user", "content": replace(task, first=first).render()}]
        for _ in range(max_steps):
            reply = await chat([*system, *(message for _, run in runs for message in run), *turn], schemas)
            if not reply.calls:
                turn.append({"role": "assistant", "content": reply.text})
                if ctx.current:                            # a cancelled or superseded run leaves nothing behind
                    ctx.memory[_MEMORY] = [*runs, (first, turn)][-_WINDOW:]
                return text_answer(reply.text)
            turn.append({"role": "assistant", "content": reply.text, "calls": [
                {"id": call.id, "name": call.name, "arguments": dict(call.arguments)} for call in reply.calls]})
            for call in reply.calls:
                turn.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                             "content": await _tool_result(specs, call, ctx)})
        return Answer(f"The agent did not finish within {max_steps} steps.", status="failed")

    brain = PlainBrain(loop, info=BrainInfo(name="tool_loop", tools=ToolControl.INTERCEPT, memory="window",
                                            tool_list=tuple((spec.name, spec.description) for spec in specs.values())))
    brain.tool_specs = tuple(specs.values())
    return brain


async def _tool_result(specs: Mapping[str, ToolSpec], call: ChatToolCall, ctx: BrainContext) -> str:
    """The outcome of one call as text. A refusal and a failure are for the chat model to explain, too."""
    if call.name not in specs:
        return f"ERROR: there is no tool {call.name!r}. Use one of: {', '.join(specs) or 'none'}."
    try:
        result = await ctx.tools.call(specs[call.name], **call.arguments)
    except ToolRefused as refused:
        return refused.reason
    except Exception as failure:
        return f"ERROR: {call.name} failed: {str(failure) or type(failure).__name__}"
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)


def _is(kind: Callable[[Any], bool], fn: Any) -> bool:
    return kind(fn) or kind(getattr(fn, "__call__", None))


async def _nothing() -> None:
    return None


def _parameters(fn: Callable[..., Any]) -> tuple[bool, bool, bool]:
    """Does the function take the BrainTask itself, does it want the BrainContext, and does it look as if it expected a
    BrainTask that it does not get? E104 when it cannot be called."""
    name = getattr(fn, "__name__", type(fn).__name__)
    if isinstance(fn, type) or _is(inspect.isgeneratorfunction, fn):
        what = "a class" if isinstance(fn, type) else "a generator that is not async"
        raise error("E104", message=f"{name} is {what}, not an agent",
                    fix="pass an object of it" if isinstance(fn, type) else "write `async def` for a function that yields")
    parameters = [item for item in inspect.signature(fn).parameters.values()
                  if item.kind in (item.POSITIONAL_ONLY, item.POSITIONAL_OR_KEYWORD, item.VAR_POSITIONAL)]
    needed = [item for item in inspect.signature(fn).parameters.values()
              if item.default is item.empty and item.kind not in (item.VAR_POSITIONAL, item.VAR_KEYWORD)]
    if not parameters or len(needed) > 2 or any(item.kind is item.KEYWORD_ONLY for item in needed):
        raise error("E104", message=f"{name} cannot be called as an agent: it takes ({', '.join(map(str, needed))})",
                    fix=f"write `async def {name}(request: str) -> str`, or (task: BrainTask, ctx: BrainContext)")
    plain = getattr(fn, "__func__", fn)
    try:
        hints = typing.get_type_hints(plain if hasattr(plain, "__annotations__") else type(fn).__call__)
    except (NameError, TypeError, AttributeError):         # names that exist only for the type checker
        hints = {}

    def annotated(item: inspect.Parameter, kind: type) -> bool:
        hint = hints.get(item.name, item.annotation)
        return hint is kind or (isinstance(hint, str) and hint.strip("\"'").split(".")[-1] == kind.__name__)

    second = parameters[1] if len(parameters) > 1 else None
    wants = second is not None and second.kind is not second.VAR_POSITIONAL and (
        second.default is second.empty or annotated(second, BrainContext))
    first = parameters[0]
    return annotated(first, BrainTask), wants, wants and first.name == "task" and first.annotation is first.empty
