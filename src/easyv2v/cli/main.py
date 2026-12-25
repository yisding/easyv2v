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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from easyv2v import app as surface, events
from easyv2v.audio.formats import AudioFormat
from easyv2v.errors import _REGISTRY, EasyV2VError, error, explain, installed_from
from easyv2v.models.capabilities import Capabilities, Channel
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
            except SystemExit:                                       # --help or --version has printed its text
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
        _print(json.dumps({"schema_version": 1, "command": command, "status": status, "data": output.data}, default=str))
    elif output.text:
        _print(output.text)
    return output.exit_code


def _print(text: str) -> None:
    try:
        print(text, flush=True)
    except BrokenPipeError:                                          # `easyv2v docs | head`: the reader has what it wants
        with contextlib.suppress(OSError, ValueError):               # nothing is left to fail when the interpreter shuts down
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def _failed(command: str, as_json: bool, code: str, message: str, fix: str, exit_code: int, text: str) -> int:
    if as_json:
        _print(json.dumps({"schema_version": 1, "command": command, "status": "error",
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
    parser.add_argument("--version", action="version", version=f"easyv2v {surface._version()}")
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
    docs = command("docs", "List the documents and the question that each one answers.")
    docs.add_argument("--write", metavar="DIR", type=Path, help="render the generated documents into this checkout")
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
    source = installed_from()
    if isinstance(source, Path) and source.is_dir():                 # a checkout: the project uses the same one
        with (folder / "pyproject.toml").open("a", encoding="utf-8") as project:
            project.write(f"\n[tool.uv.sources]\neasyv2v = {{ path = {json.dumps(str(source))}, editable = true }}\n")
    text = (f"Wrote {', '.join(_TEMPLATE)} to {folder}/\n\n  cd {folder}\n  uv run pytest                  rehearse it; no key needed\n"
            "  uv run easyv2v doctor app:app  what is missing for a real call\n  uv run python app.py           talk to it")
    return Output(text, {"directory": str(folder), "files": list(_TEMPLATE)})


def _docs(args: argparse.Namespace) -> Output:
    if args.write is not None:
        pages = generated_docs(args.write)
        for name, text in pages.items():
            (args.write / name).parent.mkdir(parents=True, exist_ok=True)
            (args.write / name).write_text(text, encoding="utf-8")
        return Output(f"Wrote {', '.join(pages)}", {"files": list(pages)})
    routes = json.loads(_data("routes.json"))
    return Output("\n".join(f"{route['path']:<26}{route['question']}" for route in routes), {"routes": routes})


# ---- the generated documents ---------------------------------------------------------------------------------

_GENERATED = {"docs/latency.md": "latency.md", "docs/models.md": "models.md", "docs/reference/errors.md": "errors.md",
              "docs/reference/events.md": "events.md", "llms.txt": "llms.txt"}


def generated_docs(root: Path) -> dict[str, str]:
    """path -> text: each document that is rendered from the code, and the README with the demo's output of today."""
    if not (root / "README.md").is_file():
        raise error("E501", message=f"{root} is not a checkout of easyv2v", fix="run it in the repository: easyv2v docs --write .")
    demo = _parser().parse_args(["demo"])
    demo.json = True                                                 # a fixed width, whatever the terminal
    shown = importlib.import_module("easyv2v.cli.demo").run(demo).text
    readme = re.sub(r"(<!-- generated: demo -->\n).*?(<!-- end -->)", lambda found: f"{found[1]}```text\n{shown}\n```\n{found[2]}",
                    (root / "README.md").read_text(encoding="utf-8"), flags=re.S)
    sections = {part.partition("\n")[0]: part.partition("\n")[2].strip() for part in readme.split("\n## ")}
    sources: Mapping[str, Callable[[str], str]] = {
        "latency": lambda _: _markdown(latency_table(_rows(), BALANCED, BridgePolicy())),
        "lowering": lambda _: _markdown(lowering_table(_rows())),
        "profiles": lambda _: _markdown([
            {"": f"`{item.name}`", **{profile.name: str(getattr(profile, item.name)) for profile in (FAST, BALANCED, STRICT)}}
            for item in fields(BALANCED) if item.name != "name"]),
        "capabilities": lambda _: _capabilities(),
        "behaviour": _behaviour,
        "value": lambda name: _doctor()._settings(_rows()[name.split()[0]])[name.split()[1]]["value"],
        "errors": _errors,
        "events": lambda _: _events(),
        "routes": lambda _: "\n".join(f"- [{route['path']}]({route['path']}): {route['question']}"
                                      for route in json.loads(_data("routes.json"))),
        "topic": lambda name: re.sub(r"\n\n[^\n]+:$", "", _data(f"topics/{name}.md").strip()),    # without the line that leads in a table
        "exports": lambda module: ", ".join(name for name in importlib.import_module(module).__all__ if name != "__version__"),
        "readme": sections.__getitem__,
    }
    return {"README.md": readme, **{
        path: re.sub(r"\{\{(\w+):?(.*?)\}\}", lambda found: sources[found[1]](found[2]), _data(f"docs/{template}"))
        for path, template in _GENERATED.items()}}


def _markdown(rows: Sequence[Mapping[str, str]]) -> str:
    lines = [list(rows[0]), ["---"] * len(rows[0]), *(list(row.values()) for row in rows)]
    return "\n".join(f"| {' | '.join(cell.replace('|', chr(92) + '|') for cell in line)} |" for line in lines)


def _doctor() -> Any:
    return importlib.import_module("easyv2v.cli.doctor")             # it imports this module


def _capabilities() -> str:
    def cell(value: object) -> str:
        if isinstance(value, Channel):
            notes = [value.strength.name.lower(), *(["acknowledged"] if value.acked else []),
                     *([value.carrier.replace("_", " ")] if value.carrier != "any_time" else []),
                     *([f"cuts speech: {value.cuts_speech}"] if value.cuts_speech != "no" else [])]
            return ", ".join(notes) if value.strength else "-"
        if isinstance(value, AudioFormat):
            return f"{value.encoding} {value.rate}"
        if isinstance(value, tuple | frozenset):
            return ", ".join(sorted(map(cell, value)) if isinstance(value, frozenset) else map(cell, value)) or "-"
        return {True: "yes", False: "no", None: "-"}[value] if value is None or isinstance(value, bool) else str(value)
    rows = _rows()
    return _markdown([{"": f"`{item.name}`", **{name: cell(getattr(row.capabilities, item.name)) for name, row in rows.items()}}
                      for item in fields(Capabilities) if item.name not in ("provider", "model")])


def _behaviour(model: str) -> str:
    return _markdown([{"Key": f"`{key}`", "Value": item["value"], "Grade": item["grade"], "Source": item["source"],
                       "Probe": item["probe"]} for key, item in _doctor()._settings(_rows()[model]).items()])


def _errors(prefix: str) -> str:
    return "\n\n".join(f"### {code}\n\n**{entry.message[0].upper()}{entry.message[1:]}.** {entry.cause}\n\nFix: {entry.fix}."
                       for code, entry in _REGISTRY.items() if code.startswith(prefix))


def _events() -> str:
    base, parts = {item.name for item in fields(events.Event)}, []
    for group, notes in json.loads(_data("docs/events.json")).items():
        parts += [f"## {group}", _markdown([
            {"Event": f"`{name}`", "When": note, "Fields": ", ".join(
                f"`{item.name}: {item.type}`" for item in fields(getattr(events, name)) if item.name not in base) or "-"}
            for name, note in notes.items()])]
    return "\n\n".join(parts)


_HERE = {"explain": _explain, "init": _init, "docs": _docs}          # the others live in modules of their own
