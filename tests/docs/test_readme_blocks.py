"""The Python in the README and in docs/ type-checks, and what needs no key runs and does what the text says."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from easyv2v import Answer, ReceiptState, VoiceApp
from easyv2v.events import MonitorTripped, StageChanged
from easyv2v.testing import Call, ScriptedBrain, on_caller, rehearse

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = ["README.md", *sorted(str(path.relative_to(ROOT)) for path in (ROOT / "docs").glob("*.md")),
             "docs/reference/errors.md", "docs/reference/events.md"]


def blocks(name: str) -> dict[str, str]:
    """file name -> code. A block says its file name in its first line, and may import a block before it."""
    stem = Path(name).stem
    found: dict[str, str] = {}
    for code in re.findall(r"^```python\n(.*?)^```$", (ROOT / name).read_text(encoding="utf-8"), re.M | re.S):
        title = re.match(r"# (\w+\.py)\n", code)
        found[title[1] if title else f"{stem}_{len(found)}.py"] = code
    return found


@pytest.fixture
def load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """load(document) writes its blocks to files; load(document, "support") also imports one."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def loader(document: str, module: str) -> dict[str, Any]:
        for file, code in blocks(document).items():
            (tmp_path / file).write_text(code, encoding="utf-8")
            monkeypatch.delitem(sys.modules, file.removesuffix(".py"), raising=False)
        __import__(module)
        return vars(sys.modules[module])
    yield loader
    for path in tmp_path.glob("*.py"):
        sys.modules.pop(path.stem, None)


def mypy(*files: str, cwd: Path) -> str:
    """Its output when it found something, else nothing."""
    done = subprocess.run([sys.executable, "-m", "mypy", "--strict", f"--cache-dir={ROOT / '.mypy_cache' / 'readme'}", *files],
                          cwd=cwd, capture_output=True, text=True, timeout=600)
    return "" if done.returncode == 0 else done.stdout + done.stderr


def keyless_tests(names: dict[str, Any]) -> list[str]:
    tests = [name for name in names if name.startswith("test_")]
    for name in tests:
        names[name]()
    return tests


def test_readme_blocks_typecheck_and_keyless_ones_run(load: Any, tmp_path: Path) -> None:
    code = blocks("README.md")
    assert list(code) == ["quickstart.py", "support.py", "test_support.py"]
    app: VoiceApp = load("README.md", "quickstart")["app"]
    assert not mypy(*code, cwd=tmp_path)
    with rehearse(app) as call:                                      # it greets the caller, and has no agent to ask
        call.run_until_quiet()
        assert call.voice_said("Bright Dental")
        assert not call.report.tasks
    assert keyless_tests(load("README.md", "test_support")) == ["test_a_large_refund_does_not_run"]


def test_readme_agent_refunds_small_amounts_only(load: Any) -> None:
    app: VoiceApp = load("README.md", "support")["app"]
    for cents, ran in ((4_000, 1), (90_000, 0)):
        agent = ScriptedBrain(Call("issue_refund", order_id="7", cents=cents), Answer("That is settled."))
        with rehearse(app, agent=agent, script=[on_caller("money").hands_off()]) as call:
            call.caller_says("I want my money back for order seven")
            call.run_until_quiet()
            assert call.tool("issue_refund").ran == ran


def test_doc_blocks_typecheck(tmp_path: Path) -> None:
    code = [item for name in DOCUMENTS for item in blocks(name).items()]
    assert len({file for file, _ in code}) == len(code), "two blocks have the same file name"
    for file, text in code:
        (tmp_path / file).write_text(text, encoding="utf-8")
    assert not mypy(*(file for file, _ in code), cwd=tmp_path)


def test_testing_doc_tests_pass(load: Any) -> None:
    assert len(keyless_tests(load("docs/testing.md", "test_desk"))) == 3


def test_steering_doc_reads_the_receipt(load: Any, capsys: pytest.CaptureFixture[str]) -> None:
    with rehearse(load("docs/steering.md", "steer")["app"]) as call:
        call.run_until_quiet()
        assert [receipt.state for receipt in call.report.receipts if receipt.verb == "tell"] == [ReceiptState.OBSERVED]
    assert "the caller heard it" in capsys.readouterr().out


@pytest.mark.parametrize("module", ["agent", "loop"])
def test_agents_doc_answers_from_the_tool(load: Any, module: str) -> None:
    with rehearse(load("docs/agents.md", module)["app"]) as call:
        call.caller_says("Which times are free on Thursday?")
        call.run_until_quiet()
        assert call.tool("free_slots").ran == 1
        assert call.voice_said("nine thirty")


def test_tasks_doc_follows_the_answer(load: Any, capsys: pytest.CaptureFixture[str]) -> None:
    with rehearse(load("docs/tasks.md", "follow")["app"]) as call:
        call.caller_says("Where is order seven?")
        call.run_until_quiet()
        assert [task.told for task in call.report.tasks] == ["heard"]
    assert "t1 done" in capsys.readouterr().out


def test_stages_doc_opens_the_tool_after_the_check(load: Any) -> None:
    with rehearse(load("docs/stages.md", "clinic")["app"], obedience=0.0) as call:
        call.caller_says("Just book me on Thursday")
        call.run_until_quiet()
        assert call.tool("book_slot").denied and call.tool("book_slot").ran == 0
        call.caller_says("Sure, my name is Dana")
        call.run_until_quiet()
        call.caller_says("Please book me on Thursday")
        call.run_until(lambda call: call.voice_said("Shall I book"))
        call.caller_says("Yes please")
        call.run_until_quiet()
        assert call.tool("book_slot").ran == 1
        assert [event.after for event in call.events(StageChanged)] == ["verify", "schedule", "wrap_up"]


def test_oversight_doc_hold_prevents_what_observe_only_cuts(load: Any) -> None:
    app: VoiceApp = load("docs/oversight.md", "watch")["app"]
    heard = []
    for stage in ("help", "quote"):
        with rehearse(app, script=[on_caller("when").says("We guarantee delivery on Friday, no question about it.")]) as call:
            if stage == "quote":
                call.session.stages.go("quote")
            call.caller_says("When will it arrive?")
            call.run_until_quiet()
            assert call.events(MonitorTripped)
            heard.append("guarantee" in call.caller.heard_text)
    assert heard == [True, False]


def test_telephony_doc_hangs_up_after_the_goodbye(load: Any) -> None:
    with rehearse(load("docs/telephony.md", "phone")["app"]) as call:
        call.caller_says("Where is my order?")
        call.run_until_quiet()
        call.caller_says("Nothing else, thank you")
        call.run_for(20)
        assert call.voice_said("Goodbye")
        assert call.report.reason == "the caller is done"
