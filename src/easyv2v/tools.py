"""Neutral tools, tool rules and the rulings a gate can give."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.models.protocol import ToolDecl
    from easyv2v.view import ConversationView

Effect = Literal["read", "write", "irreversible"]


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: Mapping[str, Any]
    effect: Effect
    task_id: str
    task_revision: int
    stage: str | None
    stage_revision: int
    origin: Literal["agent", "voice"]
    idempotency_key: str                          # pass this to your own backend


@dataclass(frozen=True, slots=True)
class Allow:
    arguments: Mapping[str, Any] | None = None    # optional rewrite, e.g. clamp an amount


@dataclass(frozen=True, slots=True)
class Deny:
    reason: str                                   # returned to the agent as the tool result; write it for that reader


@dataclass(frozen=True, slots=True)
class AskCaller:
    """Speak a question, wait for the caller's own answer, fail closed."""
    question: str | Clip
    timeout_s: float = 20.0
    clarify: int = 1                              # how often to re-ask after an unclear reply


@dataclass(frozen=True, slots=True)
class Replayed:
    """The gateway already ran this idempotency key in this task; here is the recorded result."""
    result: Any


Ruling = Allow | Deny | AskCaller
GateFn = Callable[[ToolCall, "ConversationView"], Ruling | Awaitable[Ruling]]


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolRule:
    """Policy by tool NAME, so it applies to tools that live inside someone else's framework."""
    effect: Effect = "write"                      # undeclared tools are treated as writes
    confirm: str | Callable[[ToolCall], str | Clip] | None = None   # question template "Shall I book {day} at {time}?",
                                                  # or a function, for values that need formatting or a recorded question
    gate: GateFn | None = None                    # your code decides; exceptions and timeouts DENY
    any_stage: bool = False                       # open in every stage
    repeatable: bool = False                      # False: the same arguments in one task run once
    ends_call: bool = False                       # the result waits until the caller has heard the goodbye
    gate_timeout_s: float = 20.0                  # how long ToolRule.gate may take before it counts as a denial
    run_timeout_s: float | None = None            # how long the tool itself may run; None = until the task deadline
    status_label: str = ""                        # truthful present-tense label: "checking the schedule"
    when: str = ""                                # "the caller asks for a date": feeds both vendors' voice prompts


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Neutral tool, for apps without a framework. Usually built from a function with @tool."""
    name: str
    description: str
    parameters: Mapping[str, Any]                 # JSON Schema, never pruned silently
    run: Callable[..., Awaitable[Any]] = field(repr=False)
    rule: ToolRule = ToolRule()                   # includes `when` and `status_label`
    def decl(self) -> ToolDecl:
        raise NotImplementedError("WP0b")


F = TypeVar("F", bound=Callable[..., Any])


@overload
def tool(fn: F, /) -> F: ...


@overload
def tool(*, effect: Effect = "write", confirm: str | Callable[[ToolCall], str | Clip] | None = None, when: str = "",
         status_label: str = "", any_stage: bool = False, ends_call: bool = False,
         run_timeout_s: float | None = None) -> Callable[[F], F]: ...


def tool(fn: Any = None, /, **rule: Any) -> Any:
    # attaches a ToolSpec as fn.__easyv2v_tool__; fn stays callable
    raise NotImplementedError("WP0b")


def tool_spec(fn: Callable[..., Any] | ToolSpec) -> ToolSpec:
    # schema from type hints and the docstring
    raise NotImplementedError("WP0b")


async def _end_call(reason: str = "") -> str:
    raise NotImplementedError("WP0b")


# a ready-made tool: ends the call once the goodbye was heard
end_call: ToolSpec = ToolSpec(
    name="end_call",
    description="End the call. Use it once the caller has nothing more to ask and has said goodbye.",
    parameters={"type": "object", "properties": {"reason": {"type": "string"}}, "required": []},
    run=_end_call,
    rule=ToolRule(effect="write", any_stage=True, ends_call=True, status_label="ending the call",
                  when="the conversation is over and the caller has said goodbye"),
)


class ToolRefused(Exception):
    """Raised by ctx.tools.call for a denied tool. Uncaught in a callable agent it becomes Answer(reason, status="failed")."""
    reason: str

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
