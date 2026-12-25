"""What the options of a call may be. A value of a wrong kind is named at startup, not deep inside the call."""

from __future__ import annotations

import collections.abc
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

from easyv2v.audio.formats import Clip
from easyv2v.errors import EasyV2VError, error
from easyv2v.models.capabilities import Behaviour
from easyv2v.oversight import Monitor
from easyv2v.profiles import BALANCED, FAST, STRICT, BridgePolicy, IdlePolicy, Limits, Profile
from easyv2v.steering.directives import Say
from easyv2v.steering.stages import Stage
from easyv2v.tools import ToolRule

PROFILES: Mapping[str, Profile] = {profile.name: profile for profile in (FAST, BALANCED, STRICT)}
_LISTS = ("tools", "read_only", "agent_can", "delegate_when", "dont_delegate_when", "stages", "directors", "monitors")
_NONE = type(None)
_FUNCTION: Any = Callable                                  # whatever can be called
_KINDS: Mapping[str, tuple[tuple[type, ...], str, str]] = {          # option -> (what it takes, in words, a fix of its own)
    "tool_rules": ((Mapping, _NONE), "a mapping of tool names to ToolRule", ""), "behaviour": ((Mapping, _NONE), "a mapping", ""),
    "provider_options": ((Mapping, _NONE), "a mapping", ""), "bridge": ((BridgePolicy,), "a BridgePolicy", ""),
    "limits": ((Limits,), "a Limits", ""), "journal": ((bool, str, Path), "True, False or a path", ""),
    "idle": ((IdlePolicy, _NONE), 'an IdlePolicy, "auto" or None', "write idle=IdlePolicy(after_s=...), or idle=None to turn it off"),
    "greeting": ((str, Clip, Say, _NONE), "a text, a Clip or a Say", ""),
    "briefing": ((str, _FUNCTION, _NONE), "a text, or an async function that returns one", ""),
    "speaker": ((_FUNCTION, _NONE), "an async function that turns a text into a Clip",
                'pass your text-to-speech function; to choose a voice of the model write voice="..."'),
    "approvals": ((_FUNCTION, _NONE), "a function that decides, as in ToolRule(gate=...)", ""),
    "triage": ((_FUNCTION, _NONE), "a function of the ConversationView that returns True or False", ""),
    "voice": ((str, _NONE), "the name of a voice", ""), "language": ((str, _NONE), 'a language code such as "en"', ""),
    "profile": ((str, Profile), '"fast", "balanced", "strict" or a Profile', "")}
_PLAIN_TOO = ("eagerness", "end_silence_ms")               # by patience, or one value for all


def check_options(options: Mapping[str, Any]) -> None:
    """Raise E101 or E111 for the first value of a wrong kind. mypy sees them too; not everybody runs it. A name that is no
    option, and a value that depends on the voice model, are not looked at here."""
    for name in _LISTS:
        value = options.get(name, ())
        if isinstance(value, str) or not isinstance(value, Sequence):
            item = repr(value) if isinstance(value, str) else getattr(value, "__name__", "")          # how the code wrote it
            raise error("E111", option=name, message=f"{name}= takes a list, not {item or f'a {type(value).__name__}'}",
                        fix=f"write {name}=[{item}]" if item else f"put it into a list: {name}=[...]")
    for name, (kinds, takes, fix) in _KINDS.items():
        if name in options and not isinstance(options[name], kinds) and not (name == "idle" and options[name] == "auto"):
            raise wrong_kind(name, takes, options[name], fix or f"pass {takes}")
    settings = get_type_hints(Behaviour)
    for key, value in (options.get("behaviour") or {}).items():
        kind = get_args(settings[key])[0] if key in settings else Any                 # an unknown key is E107, later
        if not _fits(value, kind) and not (key in _PLAIN_TOO and isinstance(value, str | int)):
            raise error("E101", option="behaviour", message=f"behaviour={{{key!r}: ...}} takes {_in_words(kind)}, not {value!r}",
                        fix=f"pass {_in_words(kind)}; `easyv2v doctor` shows the value that is shipped")
    for name, rule in (options.get("tool_rules") or {}).items():
        if not isinstance(rule, ToolRule):
            raise wrong_kind("tool_rules", "a ToolRule for each tool", rule, f"write tool_rules={{{name!r}: ToolRule(...)}}")
    for monitor in options.get("monitors", ()):
        if not isinstance(monitor, Monitor):               # a director may be a bare function; a monitor may not
            raise wrong_kind("monitors", "Monitor objects", monitor, "wrap the check: monitors=[Monitor(check)]")
    for stage in options.get("stages", ()):
        if not isinstance(stage, Stage):
            raise error("E111", option="stages", message=f"stages= takes a list of Stage objects, and {stage!r} is none",
                        fix='write stages=[Stage("greeting", "how to talk in it", exits=[...])]')
    tool_names(options.get("read_only", ()))


def wrong_kind(name: str, takes: str, value: object, fix: str) -> EasyV2VError:
    given = value.__name__ if callable(value) and hasattr(value, "__name__") else type(value).__name__
    return error("E101", option=name, message=f"{name}= takes {takes}, not {given}", fix=fix)


def tool_names(read_only: Sequence[object]) -> list[str]:
    """The tools of read_only=. A tool itself is as good as its name."""
    names = []
    for item in read_only:
        own = getattr(item, "__easyv2v_tool__", item)                # @tool(name=...) may differ from the function's name
        name = own if isinstance(own, str) else getattr(own, "name", None) or getattr(own, "__name__", None)
        if not isinstance(name, str):
            raise error("E101", option="read_only", message=f"read_only= takes tool names, and {item!r} has none",
                        fix="write read_only=[\"find_slot\"]")
        names.append(name)
    return names


def _fits(value: object, kind: Any) -> bool:
    """Whether a behaviour value is of the kind that the table declares for its key."""
    parts = get_args(kind)
    match get_origin(kind):
        case typing.Union | types.UnionType:
            return any(_fits(value, part) for part in parts)
        case typing.Literal:
            return value in parts
        case collections.abc.Mapping:
            return isinstance(value, Mapping) and "normal" in value
        case origin if origin is tuple:
            return isinstance(value, tuple | list) and len(value) == len(parts) and all(map(_fits, value, parts))
    if kind in (int, float):
        return isinstance(value, int | kind) and not isinstance(value, bool)
    return kind is Any or isinstance(value, kind)


def _in_words(kind: Any) -> str:
    parts = get_args(kind)
    match get_origin(kind):
        case typing.Literal:
            return " or ".join(map(repr, parts))
        case collections.abc.Mapping:
            return 'a mapping with a value for "normal"'
        case origin if parts:
            return (", " if origin is tuple else " or ").join(map(_in_words, parts))
    return {float: "a number", int: "a whole number", bool: "True or False", str: "a text", _NONE: "None"}.get(kind, f"a {kind.__name__}")
