"""The `easyv2v` command."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from easyv2v import app as surface
from easyv2v.errors import EasyV2VError, error, explain
from easyv2v.models.table import model_row, resolve_model
from easyv2v.profiles import BALANCED, FAST, STRICT, BridgePolicy
from easyv2v.steering.planner import latency_table, lowering_table
from easyv2v.text import did_you_mean

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow

SYMPTOMS = ("too-slow", "ignored-me", "cut-me-off", "went-silent", "said-it-did", "never-handed-over")
MODELS = ("openai/gpt-live-1.2", "gemini/gemini-live-1", "gemini/gemini-live-duplex-1")
TOPICS = ("steering", "latency", "receipts", "told", "profiles")
_TEMPLATE = ("app.py", "test_app.py", "AGENTS.md", "pyproject.toml")
_USAGE, _CREDENTIALS, _CONFIGURATION, _INTERRUPTED = 2, 3, 4, 130


@dataclass(frozen=True, slots=True)
class Output:
    """What a command returns: text for a person, plain data for --json. A module that runs a command has run(args) -> Output."""
    text: str
    data: Mapping[str, Any] = field(default_factory=dict)
    exit_code: int = 0


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise error("E501", message=message, fix=" ".join(self.format_usage().split()))


def main(argv: Sequence[str] | None = None) -> int:
    # returns the exit code
    given = list(sys.argv[1:] if argv is None else argv)
    as_json, command = "--json" in given, next((word for word in given if not word.startswith("-")), "")
    try:
        with contextlib.redirect_stdout(sys.stderr) if as_json else contextlib.nullcontext():
            try:
                args = _parser().parse_args([word for word in given if word != "--json"])
            except SystemExit:                                       # --help has printed its text
                output = Output("")
            else:
                args.json = as_json
                output = _HERE[args.command](args) if args.command in _HERE else (
                    importlib.import_module(f"easyv2v.cli.{args.command}").run(args))
    except EasyV2VError as problem:
        return _failed(command, as_json, problem.code, problem.message, problem.fix, _exit_code(problem.code), str(problem))
    except SystemExit as leaving:                                    # a command that ends the program itself
        return leaving.code if isinstance(leaving.code, int) else int(leaving.code is not None)
    except KeyboardInterrupt:
        return _failed(command, as_json, "interrupted", "interrupted", "", _INTERRUPTED, "interrupted")
    except Exception as problem:
        text = f"{type(problem).__name__}: {problem}"
        return _failed(command, as_json, "unexpected", text, "", 1, text)
    if as_json:
        status = "error" if output.exit_code else "ok"
        print(json.dumps({"schema_version": 1, "command": command, "status": status, "data": output.data}, default=str))
    elif output.text:
        print(output.text)
    return output.exit_code


def _failed(command: str, as_json: bool, code: str, message: str, fix: str, exit_code: int, text: str) -> int:
    if as_json:
        print(json.dumps({"schema_version": 1, "command": command, "status": "error",
                          "error": {"code": code, "message": message, "fix": fix}}))
    else:
        print(text, file=sys.stderr)
    return exit_code


def _exit_code(code: str) -> int:
    number = code.removeprefix("EASYV2V_")
    if number in ("E501", "E601"):
        return _USAGE
    if number == "E201":
        return _CREDENTIALS
    return 1 if number.startswith("E3") else _CONFIGURATION


def _parser() -> _Parser:
    parser = _Parser(prog="easyv2v", description="Steerable voice-to-voice agents. Every command works without a key.",
                     epilog="--json prints one JSON object on stdout.", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True, parser_class=_Parser)

    def command(name: str, about: str) -> _Parser:
        return commands.add_parser(name, help=about, description=about, epilog=parser.epilog, allow_abbrev=False)
    demo = command("demo", "Watch a call with a scripted voice on the real engine. No key, no network.")
    demo.add_argument("--profile", choices=[profile.name for profile in (FAST, BALANCED, STRICT)])
    demo.add_argument("--like", metavar="MODEL", default="openai/gpt-live-1.2", help="the voice model whose row the script follows")
    demo.add_argument("--disobey", action="store_true", help="the voice ignores every instruction")
    demo.add_argument("--bare", action="store_true", help="recovery, revisions and gates are off")
    doctor = command("doctor", "Check this machine, and an app if you name one. Opens nothing.")
    doctor.add_argument("app", nargs="?", metavar="app:app", help="module:attribute of a VoiceApp")
    doctor.add_argument("--model", metavar="NAME", help="show the table row of this model")
    lookup = command("explain", "Explain an error code or a topic. Without one, list them all.")
    lookup.add_argument("topic", nargs="?", metavar="CODE | TOPIC")
    lookup.add_argument("app", nargs="?", metavar="app:app", help="for `explain prompt`")
    init = command("init", "Write a working receptionist app with an offline test.")
    init.add_argument("name", metavar="NAME")
    replay = command("replay", "Read a journal: timeline, latencies, steering and tasks. Never runs a tool.")
    replay.add_argument("file", metavar="FILE", type=Path)
    views = replay.add_mutually_exclusive_group()
    for view in ("steer", "tasks", "wire"):
        views.add_argument(f"--{view}", action="store_true")
    command("docs", "List the documents and the question that each one answers.")
    return parser


def load_app(target: str) -> surface.VoiceApp:
    """The VoiceApp at "module:attribute". Its module is imported, but app.run() in it does nothing."""
    module_name, _, attribute = target.partition(":")
    if not module_name or not attribute.isidentifier():
        raise error("E501", message=f"{target!r} does not name an app", fix="write module:attribute, for example app:app")
    module_name = module_name.removesuffix(".py").replace(os.sep, ".")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    surface._inspecting, before = True, surface._inspecting
    try:
        module = importlib.import_module(module_name)
    except ImportError as problem:
        raise error("E501", message=f"{module_name} cannot be imported from {os.getcwd()}: {problem}",
                    fix="run this in the directory of the app, in the environment that has its packages") from problem
    finally:
        surface._inspecting = before
    found = getattr(module, attribute, None)
    if not isinstance(found, surface.VoiceApp):
        near = [name for name, value in vars(module).items() if isinstance(value, surface.VoiceApp)]
        raise error("E501", message=f"{module_name} has no VoiceApp named {attribute!r}",
                    fix=f"use {module_name}:{near[0]}" if near else "assign the app to a name: app = VoiceApp(...)")
    return found


# ---- explain, init, docs -------------------------------------------------------------------------------------

def _data(name: str) -> str:
    return resources.files("easyv2v.cli").joinpath("data", *name.split("/")).read_text(encoding="utf-8")


def _explain(args: argparse.Namespace) -> Output:
    topic: str | None = args.topic
    if topic is None:
        text = (f"topics    {', '.join(TOPICS)}, prompt app:app\nsymptoms  {', '.join(SYMPTOMS)}\n"
                "codes     as printed with an error, for example E404")
        return Output(text, {"topics": [*TOPICS, "prompt"], "symptoms": list(SYMPTOMS)})
    if topic == "prompt":
        if not args.app:
            raise error("E501", message="explain prompt needs an app", fix="easyv2v explain prompt app:app")
        found = load_app(args.app)._examine()
        if not found.prompt:                                         # the app has a problem that comes before the prompt
            raise next((problem for problem in found.problems if surface._blocks(problem)),
                       error("E501", message=f"{args.app} has no voice prompt to show", fix=f"easyv2v doctor {args.app}"))
        return Output(found.prompt, {"topic": topic, "text": found.prompt})
    if args.app:
        raise error("E501", message=f"{args.app!r} is one argument too many", fix=f"easyv2v explain {topic}")
    if topic in TOPICS or topic in SYMPTOMS:
        text = _data(f"topics/{topic}.md") + _TABLES.get(topic, str)()
        return Output(text.rstrip(), {"topic": topic, "text": text})
    if re.fullmatch(r"(?i)(easyv2v_)?[ew]\d+", topic):
        return Output(explain(topic), {"topic": topic, "text": explain(topic)})
    near = did_you_mean(topic, [*TOPICS, *SYMPTOMS, "prompt"])
    raise error("E501", message=f"there is no topic {topic!r}", fix=f"easyv2v explain {near}" if near else
                f"use a code, or one of {', '.join([*TOPICS, *SYMPTOMS])}")


def _rows() -> dict[str, ModelRow]:
    return {name: model_row(*resolve_model(name)) for name in MODELS}


def _steering() -> str:
    return _blocks(lowering_table(_rows()))


def _latency() -> str:
    return _blocks(latency_table(_rows(), BALANCED, BridgePolicy()))


def _profiles() -> str:
    rows = [["", *(profile.name for profile in (FAST, BALANCED, STRICT))]]
    rows += [[item.name, *(str(getattr(profile, item.name)) for profile in (FAST, BALANCED, STRICT))]
             for item in fields(BALANCED) if item.name != "name"]
    return "\n".join("  " + "".join(cell.ljust(18) for cell in row).rstrip() for row in rows)


_TABLES = {"steering": _steering, "latency": _latency, "profiles": _profiles}


def _blocks(table: Sequence[Mapping[str, str]]) -> str:
    """A table whose cells are too long for a terminal: one paragraph per row."""
    lines: list[str] = []
    for row in table:
        title, *cells = row.items()
        lines += [title[1], *(f"    {name}: {cell}" for name, cell in cells)]
    return "\n".join(lines).replace("**", "").replace("`", "")


def _init(args: argparse.Namespace) -> Output:
    folder, name = Path(args.name), Path(args.name).name
    if not re.fullmatch(r"[A-Za-z0-9]([\w.-]*[A-Za-z0-9])?", name):
        raise error("E501", message=f"{args.name!r} is no name for a project", fix="use letters, digits and dashes: easyv2v init my-clinic")
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise error("E501", message=f"{folder} exists and is not empty", fix="choose a new name; init overwrites nothing")
    folder.mkdir(parents=True, exist_ok=True)
    for file in _TEMPLATE:
        (folder / file).write_text(_data(f"template/{file}.tmpl").replace("PROJECT_NAME", name), encoding="utf-8")
    text = (f"Wrote {', '.join(_TEMPLATE)} to {folder}/\n\n  cd {folder}\n  python -m pytest        rehearse it; no key needed\n"
            "  easyv2v doctor app:app  what is missing for a real call\n  python app.py           talk to it")
    return Output(text, {"directory": str(folder), "files": list(_TEMPLATE)})


def _docs(args: argparse.Namespace) -> Output:
    routes = json.loads(_data("routes.json"))
    return Output("\n".join(f"{route['path']:<26}{route['question']}" for route in routes), {"routes": routes})


_HERE = {"explain": _explain, "init": _init, "docs": _docs}          # the others live in modules of their own
