"""Stand-ins for the pure helpers of other packages that nearly every component calls: the wrapper texts
(easyv2v.prompts), the planner's plan() and lower(), agent detection and the tool helpers.

Use the fixtures `simple_wrappers`, `simple_planner`, `simple_agents` and `simple_tools` (tests/conftest.py), or
`stand_ins` for all stand-ins at once. Each fills only what is still a stub. The texts are deliberately not the
specification's: a wrapper stand-in returns "<name> " followed by its arguments, so a test asserts on what it passed in."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import pytest

from easyv2v.brains.protocol import REGISTERED, Answer, BrainTask
from easyv2v.errors import error
from easyv2v.models import protocol as p
from easyv2v.steering.directives import Say, Silence
from easyv2v.steering.receipts import Route
from easyv2v.tools import ToolRule, ToolSpec
from tests.support.runtime import _plan_for
from tests.support.stand_in import fill, fill_all, is_stub

if TYPE_CHECKING:
    from easyv2v._clock import IdSource
    from easyv2v.brains.protocol import Brain
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.profiles import Profile
    from easyv2v.steering.delivery import Pending
    from easyv2v.steering.directives import Directive
    from easyv2v.steering.planner import PlanContext, Situation
    from easyv2v.steering.receipts import Plan
    from easyv2v.steering.store import DesiredState
    from easyv2v.types import Turn

ASK_BACKEND = p.ToolDecl("ask_backend", "Ask the backend to look something up or do something.", {
    "type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]})


# ---- easyv2v.prompts -------------------------------------------------------------------------------------
def _show(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Answer):
        return " ".join(part for part in (value.status, value.text, value.next, *value.missing) if part)
    if isinstance(value, BrainTask):
        return value.request
    if isinstance(value, Sequence):
        return "; ".join(_show(item) for item in value)
    stage = getattr(value, "stage", None)                  # a DesiredState
    return f"stage={stage} rev={getattr(value, 'stage_rev', 0)} {getattr(value, 'guidance', '')}" if stage else str(value)


def _wrapper(name: str) -> Callable[..., str]:
    def wrapper(*args: Any, **kwargs: Any) -> str:
        return f"<{name}> " + " | ".join(_show(value) for value in (*args, *kwargs.values()) if value is not None)
    wrapper.__name__ = name
    return wrapper


def tell_speech(tag: str | None, text: str) -> str:
    return text if tag is None else f"<tell_speech> {tag} | {text}"


def receipt_object(status: str, question: str = "") -> Mapping[str, str]:
    return {"status": status, "question": question} if question else {"status": status}


def closed_object() -> Mapping[str, str]:
    return {"status": "closed"}


def tool_decls(specs: Sequence[ToolSpec], *, has_agent: bool, agent_can: Sequence[str],
               delegate_when: Sequence[str], blocking: bool) -> tuple[p.ToolDecl, ...]:
    return (*(decl(spec) for spec in specs), *((ASK_BACKEND,) if has_agent else ()))


def compose(desired: DesiredState, row: ModelRow, *, tag: str, has_agent: bool, greeting: str | None,
            history: tuple[Turn, ...] = ()) -> str:
    return f"<compose {row.capabilities.prompt_family}> {desired.persona}"


_OWN_WRAPPERS: Mapping[str, Callable[..., Any]] = {
    "tell_speech": tell_speech, "receipt_object": receipt_object, "closed_object": closed_object, "tool_decls": tool_decls}


def install_wrappers(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from easyv2v.prompts import text as wrappers
    names = [name for name, value in vars(wrappers).items()
             if inspect.isfunction(value) and value.__module__ == wrappers.__name__ and not name.startswith("_")]
    return [*fill_all(monkeypatch, wrappers.__name__, {name: _OWN_WRAPPERS.get(name) or _wrapper(name) for name in names}),
            *fill_all(monkeypatch, "easyv2v.prompts.voice", {"compose": compose})]


# ---- easyv2v.steering.planner ----------------------------------------------------------------------------
def plan(directive: Directive, row: ModelRow, profile: Profile, ctx: PlanContext) -> Plan:
    """A plausible plan per kind, whatever the row: the one FakeRuntime uses."""
    return _plan_for(directive)


def _text(directive: Directive) -> str:
    if isinstance(directive, Say):
        return directive.line if isinstance(directive.line, str) else directive.line.text
    return directive.reason if isinstance(directive, Silence) else str(getattr(directive, "text", ""))


def lower(batch: Sequence[Pending], plan: Plan, row: ModelRow, s: Situation, ids: IdSource) -> tuple[p.ModelOp, ...]:
    """One op per batch by route, with the bare texts joined by newlines and no wrapper."""
    first, text = batch[0].directive, "\n".join(_text(item.directive) for item in batch)
    op_id = ids.next("op_")
    if plan.route is Route.FACT:
        return (p.AppendFact(op_id, text, first.work_id),)
    if plan.route is Route.RULE:
        return (p.AppendRule(op_id, text),)
    if plan.route is Route.SPEECH:
        return (p.RequestSpeech(op_id, text, first.work_id),)
    if plan.route is Route.FACT_THEN_RULE:
        return (p.AppendFact(op_id, text), p.AppendRule(ids.next("op_"), f"<pointer> {batch[0].receipt_id}"))
    if plan.route in (Route.WORK_ANSWER, Route.OPEN_CALL):
        return (p.AnswerWork(op_id, first.work_id or "", text, name=first.work_name),)
    if plan.route is Route.REPLACE:
        return (p.ReplaceInstructions(op_id, s.instructions, s.tools), p.AppendFact(ids.next("op_"), text))
    return ()


def install_planner(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return fill_all(monkeypatch, "easyv2v.steering.planner", {"plan": plan, "lower": lower})


# ---- easyv2v.brains.detect -------------------------------------------------------------------------------
def detect(agent: object) -> Brain:
    """An object that is a Brain already, or an adapter added with register_brain(). Nothing else is detected."""
    if hasattr(agent, "info") and hasattr(agent, "open"):
        return cast("Brain", agent)
    for matches, build in REGISTERED:
        if matches(agent):
            return build(agent)
    raise error("E104", message=f"the detect() stand-in takes a Brain or a registered adapter, not {type(agent).__name__}")


def install_agents(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return fill_all(monkeypatch, "easyv2v.brains.detect", {"detect": detect})


# ---- easyv2v.tools ---------------------------------------------------------------------------------------
def decl(spec: ToolSpec) -> p.ToolDecl:
    return p.ToolDecl(spec.name, spec.description, spec.parameters, spec.rule.when)


def tool_spec(fn: Callable[..., Any] | ToolSpec) -> ToolSpec:
    """A ToolSpec as it is; a function becomes a tool that takes strings, one per parameter."""
    if isinstance(fn, ToolSpec):
        return fn
    attached = getattr(fn, "__easyv2v_tool__", None)
    if isinstance(attached, ToolSpec):
        return attached
    names = list(inspect.signature(fn).parameters)

    async def run(**arguments: Any) -> Any:
        result = fn(**arguments)
        return await result if inspect.isawaitable(result) else result

    return ToolSpec(fn.__name__, (fn.__doc__ or fn.__name__).strip().splitlines()[0], {
        "type": "object", "properties": {name: {"type": "string"} for name in names}, "required": names}, run)


def tool(fn: Any = None, /, **rule: Any) -> Any:
    def attach(function: Any) -> Any:
        spec = tool_spec(function)
        function.__easyv2v_tool__ = ToolSpec(spec.name, spec.description, spec.parameters, spec.run, ToolRule(**rule))
        return function
    return attach if fn is None else attach(fn)


def install_tools(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    filled = fill_all(monkeypatch, "easyv2v.tools", {"tool_spec": tool_spec, "tool": tool})
    if is_stub(ToolSpec.decl):
        monkeypatch.setattr(ToolSpec, "decl", decl)
        filled.append("ToolSpec.decl")
    return filled


def install(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return [*install_wrappers(monkeypatch), *install_planner(monkeypatch), *install_agents(monkeypatch),
            *install_tools(monkeypatch)]


__all__ = ["fill", "install", "install_agents", "install_planner", "install_tools", "install_wrappers"]
