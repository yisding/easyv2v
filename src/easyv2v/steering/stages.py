"""Stages: guidance is text, permission is code."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.steering.directives import Directive, Expect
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
    def tool_names(self) -> frozenset[str] | None:
        # None = all
        raise NotImplementedError("WP2")

    def exit_map(self) -> Mapping[str, Exit]:
        # the normalised form
        raise NotImplementedError("WP2")

    def clip_ids(self) -> tuple[str, ...]:
        raise NotImplementedError("WP2")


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
        raise NotImplementedError("WP2")

    @property
    def current(self) -> Stage | None:
        raise NotImplementedError("WP2")

    @property
    def revision(self) -> int:
        raise NotImplementedError("WP2")

    def allows(self, tool: str, any_stage: bool = False) -> str | None:
        # None = allowed; else the refusal sentence
        raise NotImplementedError("WP2")

    def go(self, name: str, *, reason: str = "", by: str = "app") -> StageDecision:
        raise NotImplementedError("WP2")

    def evaluate(self, view: ConversationView) -> str | None:
        # first automatic exit whose guard is true, in declaration order
        raise NotImplementedError("WP2")
