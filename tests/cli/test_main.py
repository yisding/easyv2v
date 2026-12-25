"""The `easyv2v` command: envelope, exit codes, explain, init and docs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from easyv2v import app as surface, errors
from easyv2v.cli import main as cli
from easyv2v.cli.main import MODELS, SYMPTOMS, TOPICS, Output, main
from easyv2v.steering.receipts import ReceiptState
from easyv2v.types import Told
from tests.cli.kit import envelope, here

__all__ = ["here"]
ROOT = Path(__file__).resolve().parents[2]
APP = '''
from easyv2v import VoiceApp
app = VoiceApp("You are the receptionist of Bright Dental.", agent=lambda request: "yes", agent_can=["book a slot"])
app.run("local")
'''


def command(monkeypatch: pytest.MonkeyPatch, run: Callable[[Namespace], object]) -> None:
    """Stand `run` in for the module of `easyv2v replay`."""
    module: Any = ModuleType("easyv2v.cli.replay")
    module.run = run
    monkeypatch.setitem(sys.modules, "easyv2v.cli.replay", module)


def test_cli_json_envelope_and_exit_codes(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def fails(problem: BaseException) -> Callable[[Namespace], Output]:
        def run(args: Namespace) -> Output:
            raise problem
        return run

    def chatty(args: Namespace) -> Output:
        print("a library that prints")
        return Output("for a person", {"file": args.file, "tasks": args.tasks})
    command(monkeypatch, chatty)
    code, ok, err = envelope(capsys, "replay", "call.jsonl", "--tasks")
    assert code == 0 and ok["status"] == "ok" and ok["data"] == {"file": "call.jsonl", "tasks": True}
    assert "a library that prints" in err                             # stdout carries the envelope and nothing else
    assert main(["replay", "call.jsonl"]) == 0
    assert capsys.readouterr().out.endswith("for a person\n")

    for problem, expected in ((errors.error("E303"), 1), (RuntimeError("boom"), 1), (errors.error("E501"), 2),
                              (errors.error("E601"), 2), (errors.error("E201"), 3), (errors.error("E101"), 4),
                              (errors.error("E202"), 4), (errors.error("E411"), 4), (KeyboardInterrupt(), 130)):
        command(monkeypatch, fails(problem))
        code, failed, _ = envelope(capsys, "replay", "call.jsonl")
        assert code == expected and failed["status"] == "error", problem
        if isinstance(problem, errors.EasyV2VError):
            assert failed["error"] == {"code": problem.code, "message": problem.message, "fix": problem.fix}
        assert main(["replay", "call.jsonl"]) == expected
        out, err = capsys.readouterr()
        assert out == "" and err                                       # a person reads errors on stderr
    command(monkeypatch, lambda args: Output("bad app", {"n": 1}, exit_code=4))
    code, failed, _ = envelope(capsys, "replay", "call.jsonl")
    assert code == 4 and failed["status"] == "error" and failed["data"] == {"n": 1}


def test_help_under_json_leaves_stdout_to_the_envelope(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (["doctor", "--help"], ["explain", "-h"]):
        code, ok, err = envelope(capsys, *argv)                        # envelope() checks that stdout holds one object
        assert code == 0 and ok["status"] == "ok" and "usage: easyv2v" in err, argv
    assert main(["--json", "--help"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["status"] == "ok" and out.count("\n") == 1 and "usage: easyv2v" in err

    def leaves(args: Namespace) -> Output:
        raise SystemExit(3)
    command(monkeypatch, leaves)                                       # a command that ends the program itself
    assert main(["replay", "call.jsonl"]) == 3


def test_the_version_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out == f"easyv2v {surface._version()}\n"


@pytest.mark.skipif(sys.platform == "win32", reason="there is no such pipe")
@pytest.mark.parametrize("argv", [["docs"], ["docs", "--json"], ["explain", "steering"]])
def test_a_reader_that_stops_early_is_no_error(argv: list[str]) -> None:
    reads, writes = os.pipe()
    os.close(reads)                                                    # as in `easyv2v docs | head -0`
    try:
        done = subprocess.run([sys.executable, "-c", "import sys; from easyv2v.cli.main import main; sys.exit(main())", *argv],
                              stdout=writes, stderr=subprocess.PIPE, text=True, timeout=120)
    finally:
        os.close(writes)
    assert (done.returncode, done.stderr) == (0, "")


def test_usage_errors_are_coded(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in ([], ["frob"], ["replay"], ["replay", "x", "--steer", "--wire"], ["demo", "--profile", "quick"], ["docs", "--frob"],
                 ["explain", "steering", "app:app"], ["explain", "prompt"]):
        code, failed, _ = envelope(capsys, *argv)
        assert code == 2 and failed["error"]["code"] == "EASYV2V_E501", argv
    assert main(["--help"]) == 0
    assert all(name in capsys.readouterr().out for name in ("demo",))


def test_every_option_of_the_command_table_parses() -> None:
    parse = cli._parser().parse_args
    demo = parse(["demo", "--profile", "strict", "--like", MODELS[1], "--disobey", "--bare"])
    assert (demo.profile, demo.like, demo.disobey, demo.bare) == ("strict", MODELS[1], True, True)
    assert parse(["demo"]).profile is None
    doctor = parse(["doctor", "app:app", "--model", MODELS[0]])
    assert (doctor.app, doctor.model) == ("app:app", MODELS[0])
    for view in ("steer", "tasks", "wire"):
        assert getattr(parse(["replay", "call.jsonl", f"--{view}"]), view) is True


def test_explain_every_code(capsys: pytest.CaptureFixture[str]) -> None:
    spec = (ROOT / "docs/design/SPEC.md").read_text(encoding="utf-8").split("### 5.16")[1].split("\n---")[0]
    codes = {code for line in spec.splitlines() if re.match(r"\| [EW]\d", line)
             for code in re.findall(r"[EW]\d{3}", line.split("|")[1])}
    assert len(codes) >= 40 and codes == set(errors._REGISTRY)
    for code in sorted(codes):
        for written in (code, code.lower(), f"EASYV2V_{code}"):
            assert main(["explain", written]) == 0
            text = capsys.readouterr().out
            assert f"EASYV2V_{code}" in text and "Fix: " in text and len(text.splitlines()) >= 4
    code, failed, _ = envelope(capsys, "explain", "E999")
    assert code == 2 and "E999" in failed["error"]["message"]


def test_explain_every_topic(capsys: pytest.CaptureFixture[str]) -> None:
    shown = {}
    for topic in (*TOPICS, *SYMPTOMS):
        code, ok, _ = envelope(capsys, "explain", topic)
        shown[topic] = ok["data"]["text"]
        assert code == 0 and len(shown[topic].splitlines()) > 5, topic
        assert max(map(len, cli._data(f"topics/{topic}.md").splitlines())) <= 130, topic
        for option in re.findall(r"easyv2v explain ([a-z-]+)", shown[topic]):
            assert option in (*TOPICS, *SYMPTOMS, "prompt")
    for name in map(str, ReceiptState):
        assert re.search(rf"^    {name}\b", shown["receipts"], re.M), name
    for name in map(str, Told):
        assert re.search(rf"^  {name}\b", shown["told"], re.M), name
    assert shown["latency"].index("server relay") < shown["latency"].index("Tool gateway")       # fixed costs come first
    assert all(model in shown["steering"] for model in MODELS)
    assert re.search(r"hold_ms +0 +1100 +1100", shown["profiles"])
    assert main(["explain"]) == 0
    listed = capsys.readouterr().out
    assert all(topic in listed for topic in (*TOPICS, *SYMPTOMS))


def test_explain_prompt_prints_what_the_voice_gets(here: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (here / "shop.py").write_text(APP, encoding="utf-8")               # its app.run() must not start a call
    assert main(["explain", "prompt", "shop:app"]) == 0
    prompt = capsys.readouterr().out
    assert "You are the receptionist of Bright Dental." in prompt and "book a slot" in prompt
    for target, hint in (("shop:application", "shop:app"), ("shop", "module:attribute"), ("nothing:app", "directory")):
        code, failed, _ = envelope(capsys, "explain", "prompt", target)
        assert code == 2 and hint in failed["error"]["fix"], target


BROKEN_APP = '''
import asyncio
from easyv2v import VoiceApp
app = VoiceApp("You are the receptionist of Bright Dental."{options})
asyncio.run(app.serve("browser"))
'''


def test_an_app_is_looked_at_and_never_started(here: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The module of an app may start it without `if __name__ == "__main__"`, with run() or with serve()."""
    (here / "eager.py").write_text(BROKEN_APP.replace("{options}", ""), encoding="utf-8")
    code, report, _ = envelope(capsys, "doctor", "eager:app")          # no key: a real start would have raised E201
    assert code == 0 and [issue["code"] for issue in report["data"]["issues"]] == ["EASYV2V_E201"]
    assert surface._inspecting is False                                # and the next VoiceApp runs again

    (here / "typo.py").write_text(BROKEN_APP.replace("{options}", ', greting="Hello"'), encoding="utf-8")
    code, failed, _ = envelope(capsys, "doctor", "typo:app")           # the module raises: its coded error is the answer
    assert code == 4 and failed["error"]["code"] == "EASYV2V_E101" and "greeting" in failed["error"]["message"]
    assert surface._inspecting is False
    code, failed, _ = envelope(capsys, "explain", "prompt", "typo:app")
    assert code == 4 and failed["error"]["code"] == "EASYV2V_E101"

    (here / "broken.py").write_text(BROKEN_APP.replace("{options}", ', behaviour={"note_slott": 1}'), encoding="utf-8")
    code, failed, _ = envelope(capsys, "explain", "prompt", "broken:app")
    assert code == 4 and failed["error"]["code"] == "EASYV2V_E107"    # no prompt without a session: the reason is shown


def test_docs_lists_one_question_for_each_document(capsys: pytest.CaptureFixture[str]) -> None:
    code, ok, _ = envelope(capsys, "docs")
    routes = ok["data"]["routes"]
    assert code == 0 and all(route["question"].endswith("?") for route in routes)
    spec = (ROOT / "docs/design/SPEC.md").read_text(encoding="utf-8")
    listed = next(line for line in spec.splitlines() if line.startswith("**Docs** (short"))
    assert {route["path"] for route in routes} == set(re.findall(r"`((?:docs/[\w/-]+|README)\.md)`", listed))


def test_init_template_test_passes(here: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["init", "my-clinic"]) == 0
    project = here / "my-clinic"
    assert sorted(file.name for file in project.iterdir()) == ["AGENTS.md", "app.py", "pyproject.toml", "test_app.py"]
    for file in project.iterdir():
        assert "my-clinic" in file.read_text(encoding="utf-8") and "PROJECT_NAME" not in file.read_text(encoding="utf-8")
    quiet = {name: value for name, value in os.environ.items() if not name.endswith("_API_KEY")}
    ran = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(project), str(project)],
                         cwd=project, env=quiet, capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0 and "2 passed" in ran.stdout, ran.stdout + ran.stderr
    capsys.readouterr()
    code, checked, _ = envelope(capsys, "doctor", str(project.name) + ":app")
    assert code == 2 and checked["error"]["code"] == "EASYV2V_E501"    # the app lives one directory down


def test_a_project_made_from_a_checkout_uses_that_checkout(here: Path, monkeypatch: pytest.MonkeyPatch,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    """The package is on no index yet, so `uv run` in the new project has to find it."""
    def sources(name: str, origin: Path | str | None) -> Any:
        monkeypatch.setattr(cli, "installed_from", lambda: origin)
        assert main(["init", name]) == 0
        return tomllib.loads((here / name / "pyproject.toml").read_text(encoding="utf-8")).get("tool")
    assert sources("one", ROOT) == {"uv": {"sources": {"easyv2v": {"path": str(ROOT), "editable": True}}}}
    assert sources("two", None) is None
    assert "uv run pytest" in capsys.readouterr().out


def test_init_overwrites_nothing(here: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (here / "taken").mkdir()
    (here / "taken" / "app.py").write_text("mine", encoding="utf-8")
    for name in ("taken", "bad name", "-x-", ".."):
        assert main(["init", "--", name] if name.startswith("-") else ["init", name]) == 2
    assert (here / "taken" / "app.py").read_text(encoding="utf-8") == "mine"
    assert [entry.name for entry in here.iterdir()] == ["taken"]
