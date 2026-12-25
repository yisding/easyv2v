"""`easyv2v doctor`: offline checks and the model table."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
import platform
import socket
from collections.abc import Mapping
from dataclasses import fields
from enum import Enum
from typing import Any

from easyv2v import app as surface
from easyv2v.cli.main import Output, load_app
from easyv2v.errors import EasyV2VError, add_extras
from easyv2v.models.capabilities import ModelRow, Slot
from easyv2v.models.table import model_row, resolve_model, voice_model
from easyv2v.types import Floor

_KEYS = ("OPENAI_API_KEY", "GEMINI_API_KEY")
_EXTRAS = {"local": ("sounddevice", "numpy"), "aec": ("livekit",), "audio": ("soxr",), "openai-agents": ("openai-agents",),
           "pydantic-ai": ("pydantic-ai-slim",), "langchain": ("langchain", "langgraph")}
_WHAT_FOR = {"local": "microphone and speaker", "aec": "echo cancellation for local", "audio": "better resampling, for Gemini with Twilio"}
_PORT = 8765


def run(args: argparse.Namespace) -> Output:
    """Exits with 0 when only a key is missing, and with 4 when the app cannot start for another reason."""
    checks = {"python": f"{platform.python_version()}, easyv2v {surface._version()}", "extras": _extras(), "keys": _keys(), "audio": _audio(), "echo": _echo(),
              "bind": _bind()}
    issues: list[dict[str, Any]] = []
    model = args.model
    if args.app:
        app = load_app(args.app)
        found = app._examine()
        checks["agent"] = surface._agent_line(found)
        if tools := surface._tools_line(app, found):
            checks["tools"] = tools
        issues = [{"code": problem.code, "message": problem.message, "fix": problem.fix, "blocking": surface._blocks(problem)}
                  for problem in found.problems]
        if model is None and found.resolved is not None:             # with the app's own overrides
            model, row = found.resolved.model.name, found.resolved.row
        else:
            model, row = _row(model or "openai/gpt-live-1.2")
    else:
        model, row = _row(model or "openai/gpt-live-1.2")
    settings = _settings(row)
    lines = [f"{name:<8} {text}".replace("\n", "\n" + " " * 9) for name, text in checks.items()]
    if args.app:
        lines += ["", *(line for issue in issues for line in _issue(issue))] if issues else ["", "The app has no problems."]
    lines += ["", f"{model}: what easyv2v assumes about this model" + ("" if row.known else " (unknown: the row of its family)")]
    lines += [f"  {key:<26}{item['value']:<44}{item['grade']:<13}{item['settle_with']}".rstrip() for key, item in settings.items()]
    lines += ["", "A provisional value is a reading of other people's measurements. The command beside it measures it with your key;",
              "it runs in a checkout of the repository and asks before it spends anything."]
    fatal = any(issue["blocking"] and issue["code"] != "EASYV2V_E201" for issue in issues)
    return Output("\n".join(lines), {"checks": checks, "issues": issues, "model": model, "settings": settings}, 4 if fatal else 0)


def _row(name: str) -> tuple[str, ModelRow]:
    provider, model = resolve_model(name)
    try:
        return f"{provider}/{model}", voice_model(name).row()
    except EasyV2VError:                                     # a row that nothing in this package can dial
        return f"{provider}/{model}", model_row(provider, model)


def _issue(issue: Mapping[str, Any]) -> list[str]:
    return [f"{'problem' if issue['blocking'] else 'warning':<8} {issue['code']}: {issue['message']}", f"         Fix: {issue['fix']}"]


# ---- this machine --------------------------------------------------------------------------------------------

def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _extras() -> str:
    lines = []
    for extra, packages in _EXTRAS.items():
        found = {package: _version(package) for package in packages}
        purpose = f" ({_WHAT_FOR[extra]})" if extra in _WHAT_FOR else ""
        state = f"missing{purpose}: {add_extras(extra)}" if None in found.values() else (
            ", ".join(f"{package} {version}" for package, version in found.items()))
        lines.append(f"{extra:<14}{state}")
    return "\n".join(lines)


def _keys() -> str:
    return "   ".join(f"{name} {'set' if os.environ.get(name) else 'not set'}" for name in _KEYS) + "   (not validated)"


def _audio() -> str:
    try:
        devices = importlib.import_module("sounddevice")
        return "\n".join(f"{kind:<7} {devices.query_devices(kind=kind)['name']}" for kind in ("input", "output"))
    except ImportError:
        return "not checked: the extra local is missing"
    except Exception as problem:                                     # PortAudio says it in many ways
        return f"no usable device: {problem}"


def _echo() -> str:
    if _version("livekit"):
        return 'echo cancellation is available: run("local", echo="aec")'
    return 'half duplex on speakers: Enter interrupts. With a headset: run("local", echo="headset")'


def _bind() -> str:
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", _PORT))
            state = f"port {_PORT} is free"
        except OSError:
            state = f"port {_PORT} is in use: pass port="
    return f"{state}. Another host than 127.0.0.1 needs token=. Set the Twilio voice webhook to HTTP GET"


# ---- the table -----------------------------------------------------------------------------------------------

def _settings(row: ModelRow) -> dict[str, dict[str, str]]:
    """What this model's row assumes. Settings that do not apply to the model are left out."""
    found = {}
    for item in fields(row.behaviour):
        setting = getattr(row.behaviour, item.name)
        if surface._used(setting):
            settle = _command(setting.probe) if setting.grade == "provisional" and setting.probe else ""
            found[item.name] = {"value": _shown(setting.value), "grade": setting.grade, "source": setting.source,
                                "probe": setting.probe or "", "settle_with": settle}
    return found


def _command(probe: str) -> str:
    """ "openai:B arm 3, openai:H" -> "python -m probes openai B H"."""
    provider, names = "openai", []
    for part in probe.split(", "):
        name = part.split()[0]
        provider = "gemini" if name.startswith("gem-") else name.partition(":")[0]
        names.append(name.removeprefix("gem-").rpartition(":")[2])
    return f"python -m probes {provider} {' '.join(dict.fromkeys(names))}"


def _shown(value: object) -> str:
    if isinstance(value, Slot):
        when = "any moment" if len(value.send_in) == len(Floor) else "/".join(sorted(floor.name.lower() for floor in value.send_in))
        return when + ("" if value.cap_s is None else f"; after {value.cap_s:g} s {value.at_cap}")
    if isinstance(value, Mapping):
        return ", ".join(f"{key} {item}" for key, item in value.items())
    if isinstance(value, Enum):
        return str(value.value)
    return "unset" if value is None else f"{value:g}" if isinstance(value, float) else str(value)
