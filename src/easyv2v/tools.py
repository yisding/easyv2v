"""Neutral tools, tool rules and the rulings a gate can give."""

from __future__ import annotations

import asyncio
import collections.abc
import enum
import functools
import importlib
import inspect
import json
import re
import sys
import types
import typing
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

from easyv2v.errors import error
from easyv2v.models.protocol import ToolDecl
from easyv2v.text import did_you_mean

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.view import CallHandle, ConversationView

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
    run_timeout_s: float | None = None            # how long the tool itself may run; None = no limit. The caller is not
                                                  # kept waiting past the task deadline, or 10 s after "stop"
    status_label: str = ""                        # truthful present-tense label: "checking the schedule"
    when: str = ""                                # "the caller asks for a date": feeds both vendors' voice prompts
    def __post_init__(self) -> None:
        effects = typing.get_args(Effect)
        if self.effect not in effects:                     # a misspelled effect must not pass for a read or a plain write
            near = did_you_mean(str(self.effect), effects)
            raise error("E101", effect=str(self.effect), message=f"a tool has no effect {self.effect!r}" + (
                f"; did you mean {near!r}?" if near else ""), fix=f"use one of {', '.join(effects)}")


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Neutral tool, for apps without a framework. Usually built from a function with @tool."""
    name: str
    description: str
    parameters: Mapping[str, Any]                 # JSON Schema, never pruned silently
    run: Callable[..., Awaitable[Any]] = field(repr=False)
    rule: ToolRule = ToolRule()                   # includes `when` and `status_label`
    def decl(self) -> ToolDecl:
        """What a voice model that calls tools itself is told about this one."""
        return ToolDecl(self.name, self.description, self.parameters, self.rule.when)


F = TypeVar("F", bound=Callable[..., Any])


@overload
def tool(fn: F, /) -> F: ...


@overload
def tool(*, effect: Effect = "write", confirm: str | Callable[[ToolCall], str | Clip] | None = None, when: str = "",
         status_label: str = "", any_stage: bool = False, ends_call: bool = False,
         run_timeout_s: float | None = None) -> Callable[[F], F]: ...


def tool(fn: Any = None, /, **rule: Any) -> Any:
    """Declare a function as a tool: `@tool` or `@tool(effect="read", when=..., ...)`.

    Attaches a ToolSpec as fn.__easyv2v_tool__ and returns the same function, so that a framework can take it as it is.
    A parameter that JSON cannot describe (a framework's run context) is an error only when tool_spec() needs it."""
    if fn is not None and not callable(fn):
        raise error("E101", value=str(fn), message=f"@tool takes a function, not {fn!r}",
                    fix="name the option, for example @tool(effect=\"read\")")
    known = [item.name for item in fields(ToolRule)]
    for name in rule:
        if name not in known:
            near = did_you_mean(name, known)
            raise error("E101", option=name, message=f"@tool has no option {name!r}" + (f"; did you mean {near!r}?" if near else ""),
                        fix=f"use one of {', '.join(known)}")
    given = ToolRule(**rule)

    def attach(function: Any) -> Any:
        spec = _build(function, given, strict=False)
        try:
            function.__easyv2v_tool__ = spec
        except (AttributeError, TypeError) as problem:     # a builtin, or an object with __slots__
            raise error("E101", value=str(function), message=f"@tool cannot mark {function!r}",
                        fix="wrap it in a function of your own and decorate that one") from problem
        return function
    return attach if fn is None else attach(fn)


def tool_spec(fn: Callable[..., Any] | ToolSpec) -> ToolSpec:
    """The neutral tool of a function: its schema comes from the type hints and the docstring. An undecorated function gets
    the default ToolRule, a write. Raises E103 for a parameter that JSON cannot describe."""
    if isinstance(fn, ToolSpec):
        return fn
    attached = getattr(fn, "__easyv2v_tool__", None)
    rule = attached.rule if isinstance(attached, ToolSpec) else ToolRule()
    built = _build(fn, rule, strict=True)
    return attached if isinstance(attached, ToolSpec) and not inspect.ismethod(fn) else built    # a method needs its self


# ---- schemas ---------------------------------------------------------------------------------------------
_Convert = Callable[[Any], Any]                                       # from the JSON value to what the function expects
_SCALARS: Mapping[Any, str] = {str: "string", bool: "boolean", int: "integer", float: "number", type(None): "null"}
_LISTS = (list, tuple, set, frozenset, collections.abc.Sequence, collections.abc.Iterable, collections.abc.Collection)
_SECTION = re.compile(r"^(?:args|arguments|parameters|params|returns?|raises|yields|examples?|notes?):?\s*$|^:\w+", re.I | re.M)


def _same(value: Any) -> Any:
    return value


def _json_type(value: object) -> str:
    return _SCALARS.get(type(value), "string")


def _schema(hint: Any) -> tuple[dict[str, Any], _Convert]:
    """The JSON Schema of a type hint, and how to turn a JSON value into it. TypeError when there is none."""
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if hint is Any or hint is object or hint is inspect.Parameter.empty:
        return {}, _same
    if hint in _SCALARS or hint is None:
        return {"type": _SCALARS.get(hint, "null")}, _same
    if origin is typing.Annotated:
        schema, convert = _schema(args[0])
        note = next((str(getattr(item, "description", None) or item) for item in args[1:]
                     if isinstance(item, str) or isinstance(getattr(item, "description", None), str)), "")
        return ({**schema, "description": note} if note else schema), convert
    if origin in (typing.Required, typing.NotRequired):
        return _schema(args[0])
    if origin is Literal:
        kinds = sorted({_json_type(value) for value in args})
        return {"type": kinds[0] if len(kinds) == 1 else kinds, "enum": list(args)}, _same
    if origin in (typing.Union, types.UnionType):
        options = [_schema(option) for option in args]
        if any(convert is not _same for _, convert in options):
            if len(options) > 2 or type(None) not in args:
                raise TypeError(f"a union of converted types: {hint}")
            inner = next(convert for option, (_, convert) in zip(args, options, strict=True) if option is not type(None))
            return {"anyOf": [schema for schema, _ in options]}, lambda value: None if value is None else inner(value)
        return {"anyOf": [schema for schema, _ in options]}, _same
    base = origin or hint
    if base in _LISTS:
        if base is tuple and args and args[-1] is not Ellipsis:
            raise TypeError(f"a tuple of fixed length: {hint}")
        item, convert = _schema(args[0]) if args else ({}, _same)
        build: _Convert = base if base in (tuple, set, frozenset) else list
        plain = convert is _same and build is list
        unique = {"uniqueItems": True} if base in (set, frozenset) else {}
        return {"type": "array", "items": item, **unique}, _same if plain else lambda values: build(map(convert, values))
    if base in (dict, collections.abc.Mapping, collections.abc.MutableMapping):
        value_schema, convert = _schema(args[1]) if args else ({}, _same)
        return ({"type": "object", **({"additionalProperties": value_schema} if value_schema else {})},
                _same if convert is _same else lambda values: {key: convert(value) for key, value in values.items()})
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        values = [member.value for member in hint]
        return _schema(Literal[tuple(values)])[0], hint
    if typing.is_typeddict(hint) or isinstance(hint, type) and is_dataclass(hint):
        hints = typing.get_type_hints(hint, include_extras=True)
        parts = {name: _schema(kind) for name, kind in hints.items()}
        always = getattr(hint, "__required_keys__", ())    # does not see a NotRequired in postponed annotations
        required = [name for name, kind in hints.items() if typing.get_origin(kind) is typing.Required
                    or name in always and typing.get_origin(kind) is not typing.NotRequired]
        if is_dataclass(hint):
            given = [item for item in fields(hint) if item.init]
            parts = {item.name: parts[item.name] for item in given}
            required = [item.name for item in given if item.default is MISSING and item.default_factory is MISSING]
        make: Callable[..., Any] = hint
        return ({"type": "object", "properties": {name: part[0] for name, part in parts.items()}, "required": required},
                lambda values: make(**{name: parts[name][1](value) if name in parts else value      # make() names a stranger
                                       for name, value in values.items()}))
    raise TypeError(f"{getattr(hint, '__name__', hint)} has no JSON form")


def _described(doc: str) -> tuple[str, dict[str, str]]:
    """The text before the first section of a docstring, and what "Args:" or ":param x:" says about each parameter."""
    doc = inspect.cleandoc(doc)
    section = _SECTION.search(doc)
    notes = {name: " ".join(text.split()) for name, text in re.findall(
        r"^:param (?:[^:\n]* )?(\w+): *(.+(?:\n[ \t]+.+)*)", doc, re.M)}
    listed = re.search(r"^(?:args|arguments|parameters|params):[ \t]*\n((?:[ \t]+.*\n?|\n)*)", doc, re.I | re.M)
    if listed:
        for name, text in re.findall(r"^(\w+)(?: *\([^)\n]*\))?: *(.*(?:\n[ \t]+.+)*)", inspect.cleandoc("\n" + listed[1]), re.M):
            notes[name] = " ".join(text.split())
    return (doc[:section.start()] if section else doc).strip(), notes


def _build(fn: Callable[..., Any], rule: ToolRule, *, strict: bool) -> ToolSpec:
    plain: Any = fn
    while isinstance(plain, functools.partial):
        plain = plain.func
    plain = inspect.unwrap(getattr(plain, "__func__", plain))
    named = hasattr(plain, "__name__")                     # a function, a method or a class; else an object with __call__
    name = plain.__name__ if named else type(plain).__name__
    module = sys.modules.get(getattr(plain, "__module__", None) or "")
    scope = (getattr(plain, "__globals__", None) or getattr(type(plain).__call__, "__globals__", None)
             or (vars(module) if module is not None else {}))
    description, notes = _described((inspect.getdoc(plain) if named else plain.__doc__) or "")
    properties: dict[str, Any] = {}
    required: list[str] = []
    converts: dict[str, _Convert] = {}
    if strict and not name.isidentifier():
        raise error("E103", tool=name, message=f"a tool needs a name the model can call, and {name!r} is not one",
                    fix="use a named function, or build a ToolSpec(name=...)")
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError) as problem:             # a builtin, or an object that only looks callable
        if strict:
            raise error("E103", tool=name, message=f"the parameters of tool {name!r} cannot be read: {problem}",
                        fix="wrap it in a function with type hints, or build a ToolSpec with your own schema") from problem
        parameters = types.MappingProxyType({})
    for key, parameter in parameters.items():
        try:
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD, parameter.POSITIONAL_ONLY):
                raise TypeError(f"a {parameter.kind.description} parameter")
            hint = parameter.annotation                               # one at a time: others may not resolve at run time
            if hint is not parameter.empty:
                hint = typing.get_type_hints(types.SimpleNamespace(__annotations__={key: hint}), scope,
                                             include_extras=True)[key]
            schema, convert = _schema(hint)
            schema = json.loads(json.dumps(schema))                   # a copy, and a check of its values
        except (TypeError, NameError, AttributeError, ValueError, RecursionError) as problem:
            if strict:
                raise error("E103", tool=name, parameter=key,
                            message=f"parameter {key!r} of tool {name!r} cannot be described in JSON: {problem}",
                            fix="use str, int, float, bool, list, dict, Literal, an Enum, a dataclass or a TypedDict, or "
                                "build a ToolSpec with your own schema") from problem
            schema, convert = {"description": f"any JSON value; its type is not described: {problem}"}, _same
        if key in notes:
            schema["description"] = notes[key]
        if parameter.default is parameter.empty:
            required.append(key)
        else:
            try:
                schema["default"] = json.loads(json.dumps(parameter.default, allow_nan=False))
            except (TypeError, ValueError):
                pass                                                  # the function still applies it
        properties[key], converts[key] = schema, convert

    async def run(**arguments: Any) -> Any:
        ready = {key: converts.get(key, _same)(value) for key, value in arguments.items()}
        if inspect.iscoroutinefunction(fn):
            return await fn(**ready)
        result = await asyncio.to_thread(fn, **ready)                 # a sync tool may block; the audio loop may not
        return await result if inspect.isawaitable(result) else result

    return ToolSpec(name, description or name.replace("_", " "),
                    {"type": "object", "properties": properties, "required": required}, run, rule)


async def _end_call(reason: str = "") -> str:
    # by name, because view.py is the layer above this one
    call: CallHandle = importlib.import_module("easyv2v.view").current_call()
    call.end_call(reason=reason)
    return "The call ends as soon as the caller has heard the goodbye."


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
