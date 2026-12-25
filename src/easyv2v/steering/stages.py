"""Stages: guidance is text, permission is code."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

from easyv2v import _clock
from easyv2v.audio.formats import Clip
from easyv2v.errors import EasyV2VError, error
from easyv2v.prompts import text as wrap
from easyv2v.steering.api import check_directive
from easyv2v.steering.directives import Directive
from easyv2v.text import did_you_mean, estimate_tokens

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.steering.directives import Expect
    from easyv2v.steering.receipts import Receipt
    from easyv2v.tools import ToolSpec
    from easyv2v.view import ConversationView

Guard = Callable[["ConversationView"], bool]


class NamedTool(Protocol):
    """A framework's own tool object (an Agents SDK FunctionTool, a LangChain tool): anything with a name."""
    @property
    def name(self) -> str: ...


@dataclass(frozen=True, slots=True)
class Exit:
    """One way out of a stage."""
    when: Guard | None = None                           # None: no condition
    auto: bool = True                                   # True: the stage advances by itself when `when` becomes true.
                                                        # False: only on request, and `when` must then be true


@dataclass(frozen=True, slots=True)
class Stage:
    name: str
    guidance: str = ""
    _: KW_ONLY
    tools: Sequence[str | Callable[..., Any] | ToolSpec | NamedTool] | Literal["all"] = ()   # names, functions, specs or a
                                                        # framework's tool objects. () = none: fail closed
    exits: Sequence[str] | Mapping[str, Guard | Exit | None] = ()   # list, or value None: may go when asked.
                                                                    # a Guard: goes by itself when true. Exit(...): as it says
    enter: Sequence[Directive] = ()                     # issued once per entry, after the stage note
    after_heard: Sequence[Clip | str] = ()              # clips the caller must have heard before ANY tool runs here
    hold: bool = False                                  # keep hold-mode monitors armed for this whole stage
    idle_prompt: str = ""                               # what to ask after dead air in this stage
    fresh_session: bool = False                         # hard context reset: rebase on entry (RECONNECT)
    expect: Expect | None = None                        # optional check that the next reply is in this stage (6.10)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise _invalid(f"a stage needs a name, not {self.name!r}", 'give every Stage a name: Stage("verify", ...)')
        for option in ("tools", "exits", "enter", "after_heard"):
            value = getattr(self, option)
            if isinstance(value, Sequence | Mapping | set | frozenset) and not isinstance(value, str | bytes):
                continue
            if option == "tools" and value == "all":
                continue
            shown = repr(value) if isinstance(value, str) else type(value).__name__
            raise _invalid(f"stage {self.name!r}: {option}= takes a list, not {shown}", f"write {option}=[{shown}]")
        self.tool_names()
        self.exit_map()
        if wrong := _first(type(item).__name__ for item in self.enter if not isinstance(item, Directive)):
            raise _invalid(f"stage {self.name!r}: enter= holds a {wrong}, not a directive", "use Note(...), Guide(...), Tell(...) or Say(...)")
        for item in self.enter:
            check_directive(item)
        if wrong := _first(type(item).__name__ for item in self.after_heard if not isinstance(item, Clip | str)):
            raise _invalid(f"stage {self.name!r}: after_heard= holds a {wrong}, not a clip", "list Clips or clip ids")

    def tool_names(self) -> frozenset[str] | None:
        # None = all
        if isinstance(self.tools, str):
            return None
        return frozenset(_tool_name(self.name, item) for item in self.tools)

    def exit_map(self) -> Mapping[str, Exit]:
        # the normalised form
        exits = self.exits if isinstance(self.exits, Mapping) else dict.fromkeys(self.exits)
        return {name: _exit(self.name, name, value) for name, value in exits.items()}

    def clip_ids(self) -> tuple[str, ...]:
        return tuple(item if isinstance(item, str) else item.id for item in self.after_heard)


def _tool_name(stage: str, item: object) -> str:
    if isinstance(item, str):
        return item
    for candidate in (getattr(item, "__easyv2v_tool__", None), item):
        name = getattr(candidate, "name", None)
        if isinstance(name, str) and name:
            return name
    name = getattr(item, "__name__", None)
    if callable(item) and isinstance(name, str):
        return name
    raise _invalid(f"stage {stage!r}: {type(item).__name__} in tools= has no name",
                   "list tool names, functions, ToolSpecs or your framework's tool objects")


def _exit(stage: str, name: str, value: object) -> Exit:
    if value is None:
        return Exit(None, auto=False)
    if isinstance(value, Exit) and (value.when is None or callable(value.when)):
        value = value if not inspect.iscoroutinefunction(value.when) else None
    elif callable(value) and not inspect.iscoroutinefunction(value):
        value = Exit(value)
    elif callable(value):
        value = None
    if isinstance(value, Exit):
        return value
    if value is None:                                       # its answer would be a coroutine, which is always "true"
        raise _invalid(f"stage {stage!r}: the guard of exit {name!r} is an async function",
                       "a guard is a plain function of the view; do the I/O elsewhere and put its result into facts")
    raise _invalid(f"stage {stage!r}: exit {name!r} is {type(value).__name__}, not a guard, an Exit or None",
                   "use None for a move on request, or a function of the view")


def _invalid(message: str, fix: str) -> EasyV2VError:
    return error("E111", message=message, fix=fix)


def check_guidance(stages: Sequence[Stage], row: ModelRow) -> None:
    """E110 when a stage's guidance, with its wrapper, is over the append limit of this model."""
    if row.capabilities.append_limit_tokens is None:
        return
    for stage in stages:
        size = estimate_tokens(wrap.stage_note("ffff", stage.name, 999, stage.guidance))
        if size > _GUIDANCE_TOKENS:
            raise error("E110", stage=stage.name, tokens=size,
                        message=f"the guidance of stage {stage.name!r} is about {size} tokens with its wrapper; "
                                f"this model takes {_GUIDANCE_TOKENS} in one message",
                        fix="shorten the guidance; what to DO belongs in the agent's own prompt")


_GUIDANCE_TOKENS = 400
_SLOW_S = 0.005                                             # an inline guard slower than this, twice, leaves the loop (5.11)


@dataclass(frozen=True, slots=True)
class StageDecision:
    moved: bool
    stage: str
    revision: int
    reason: str = ""
    receipt: Receipt | None = None                      # the guidance directive; tools are already switched


class StageMachine:
    """session.stages. `go()` is synchronous and atomic."""
    def __init__(self, stages: Sequence[Stage], *,
                 on_commit: Callable[[Stage | None, Stage, int, str], Receipt | None] | None = None) -> None:
        # validates the graph (E111). on_commit(before, after, revision, by) is supplied by the Core
        _check_graph(stages)
        self._stages = {stage.name: stage for stage in stages}
        self._exits = {stage.name: stage.exit_map() for stage in stages}
        self._tools = {stage.name: stage.tool_names() for stage in stages}
        self._on_commit = on_commit
        self._current = stages[0] if stages else None      # the first stage is active at connect, as revision 1
        self._revision = 1 if stages else 0
        self._entered = False                              # has go() committed anything yet?
        self._seen: ConversationView | None = None         # the newest view evaluate() was given
        self._granted: str | None = None                   # the exit evaluate() has just found open
        self._slow: dict[tuple[str, str], int] = {}        # (stage, exit) -> how often its guard was too slow
        self._late: dict[str, asyncio.Future[bool | Exception]] = {}   # running or finished guards of the current stage
        # Set by the session after construction. The machine works without them.
        self.view_now: Callable[[], ConversationView] | None = None            # else guards see the last evaluated view
        self.on_problem: Callable[[str, str], object] | None = None            # (code, message) of a guard
        self.off_loop: Callable[[str, str, str], StageDecision | None] | None = None   # None: on the loop's thread

    @property
    def current(self) -> Stage | None:
        return self._current

    @property
    def revision(self) -> int:
        return self._revision

    def allows(self, tool: str, any_stage: bool = False) -> str | None:
        # None = allowed; else the refusal sentence
        stage = self._current
        if stage is None or any_stage:
            return None
        names = self._tools[stage.name]
        if names is None or tool in names:
            return None
        then = f" Continue with: {stage.guidance.strip()}" if stage.guidance.strip() else ""
        return f"{tool} is not available in stage '{stage.name}'. It has NOT run.{then}"

    def go(self, name: str, *, reason: str = "", by: str = "app") -> StageDecision:
        """Move, if the current stage has that exit and its guard allows it now. The allow-list, the revision and
        `on_commit` change in this one call. Naming the first stage before any move enters it."""
        if self.off_loop is not None and (decision := self.off_loop(name, reason, by)) is not None:
            return decision
        granted, self._granted = self._granted, None
        before, after = self._current, self._stages.get(name)
        entry = before is not None and after is before and not self._entered
        refusal = None if entry else self._refusal(name, granted == name)
        if refusal is not None or after is None:
            return StageDecision(False, before.name if before else "", self._revision, refusal or "")
        self._entered = True
        self._late.clear()
        if not entry:
            self._current = after
            self._revision += 1
        revision = self._revision
        receipt = self._on_commit(None if entry else before, after, revision, by) if self._on_commit else None
        return StageDecision(True, name, revision, reason, receipt)

    def evaluate(self, view: ConversationView) -> str | None:
        # first automatic exit whose guard is true, in declaration order
        self._seen, self._granted = view, None
        if self._current is None:
            return None
        for name, way in self._exits[self._current.name].items():
            if way.auto and way.when is not None and self._open(name, way.when, view):
                self._granted = name
                return name
        return None

    def _refusal(self, name: str, granted: bool) -> str | None:
        before = self._current
        if before is None:
            return "this app has no stages"
        exits = self._exits[before.name]
        if name not in exits:
            near = did_you_mean(name, exits) if name not in self._stages else None
            ways = f"did you mean {near!r}?" if near else f"it can go to: {', '.join(exits) or 'nowhere'}"
            return f"stage {before.name!r} has no exit to {name!r}; {ways} (E407)"
        guard = exits[name].when
        if guard is None or granted:
            return None
        view = self.view_now() if self.view_now is not None else self._seen
        if view is not None and self._call(guard, name, view):
            return None
        return f"the condition for going from {before.name!r} to {name!r} is not met (E407)"

    # ---- guards: inline while they are fast ----
    def _open(self, name: str, guard: Guard, view: ConversationView) -> bool:
        if self._slow.get(self._key(name), 0) < 2:
            return self._call(guard, name, view)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return self._call(guard, name, view)
        late, answer = self._late.get(name), False         # a slow guard answers one evaluation late, from a thread
        if late is None or late.done():
            if late is not None:
                answer = self._answer(late.result(), name)
            self._late[name] = loop.run_in_executor(None, _contained, guard, view)
        return answer

    def _call(self, guard: Guard, name: str, view: ConversationView) -> bool:
        started = _clock.perf()
        answer = _contained(guard, view)
        if _clock.perf() - started > _SLOW_S:
            key = self._key(name)
            self._slow[key] = self._slow.get(key, 0) + 1
            if self._slow[key] == 2:
                self._problem("slow_inline_check", f"the guard of exit {name!r}")
        return self._answer(answer, name)

    def _answer(self, answer: bool | Exception, name: str) -> bool:
        if isinstance(answer, Exception):
            self._problem("guard_failed", f"the guard of exit {name!r} raised {answer!r}; it counts as false")
            return False
        return answer

    def _key(self, name: str) -> tuple[str, str]:
        return (self._current.name if self._current else "", name)

    def _problem(self, code: str, message: str) -> None:
        if self.on_problem is not None:
            self.on_problem(code, message)


def _contained(guard: Guard, view: ConversationView) -> bool | Exception:
    try:
        answer = guard(view)
    except Exception as failure:
        return failure
    if inspect.isawaitable(answer):                         # truthy, whatever it would have answered: fail closed
        if inspect.iscoroutine(answer):
            answer.close()
        return TypeError("a guard must answer at once; it returned an awaitable")
    return bool(answer)


def _check_graph(stages: Sequence[Stage]) -> None:
    if isinstance(stages, str | Stage) or not all(isinstance(stage, Stage) for stage in stages):
        raise _invalid("stages= takes a list of Stage objects", 'write stages=[Stage("verify", ...), ...]')
    names = [stage.name for stage in stages]
    if twice := _first(name for name in names if names.count(name) > 1):
        raise _invalid(f"two stages are named {twice!r}", "give every stage its own name")
    for stage in stages:
        for name in stage.exit_map():
            if name not in names:
                near = did_you_mean(name, names)
                raise _invalid(f"stage {stage.name!r} has an exit to {name!r}, which does not exist",
                               f"use {near!r}" if near else f"use one of: {', '.join(names)}")
    exits = {stage.name: stage.exit_map() for stage in stages}
    reached, queue = set(names[:1]), names[:1]
    while queue:
        fresh = [name for name in exits[queue.pop()] if name not in reached]
        reached.update(fresh)
        queue += fresh
    if lost := _first(name for name in names if name not in reached):
        raise _invalid(f"no stage leads to {lost!r}", f"add {lost!r} to the exits= of a stage that is reachable")


def _first(names: Iterable[str]) -> str | None:
    return next(iter(names), None)
