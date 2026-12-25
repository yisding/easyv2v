"""The examples run without a key, name the key they need, and type-check. The recipes are only type-checked."""

from __future__ import annotations

import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from easyv2v.testing import rehearse

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
NUMBERED = sorted(path.name for path in EXAMPLES.glob("[0-9]*.py"))
RECIPES = ("agent_claude_sdk.py", "agent_wrappers.py")

# What each scripted run must print, in this order. Each entry is a whole line, as a pattern.
SUMMARY = {
    "01_quickstart.py": [r"greeting: observed", r"Assistant: Hello, this is Bright Dental\. How can I help\?",
                         r"Caller: When are you open\?", r"Assistant: We are open nine to five on weekdays\.",
                         r"handed to an agent: 0"],
    "02_agent_openai_agents.py": [r"lookup_order: asked 1, ran 1, denied False", r"issue_refund: asked 1, ran 0, denied True",
                                  r"t1 told: heard, The refund was declined .*"],
    "03_agent_pydantic_ai.py": [r"ran before the caller's yes: 0", r"the caller's reply: yes", r"ran after it: 1",
                                r"t1 told: heard, Booking 12 is cancelled\."],
    "04_agent_langgraph.py": [r"parked on the question, ran: 0", r"after the yes, ran: 1", r"t1 told: heard, .*",
                              r"t2 told: heard, .*", r"requests in the checkpointed thread: 2"],
    "05_agent_plain.py": [r"free_slots: ran 1", r"book_slot: ran 1", r"t1 told: heard, .*", r"t2 told: heard, .*"],
    "06_stages.py": [r"in stage verify: book_slot denied True, ran 0", r"after the check and the caller's yes: book_slot ran 1",
                     r"stages: .*schedule -> wrap_up"],
    "07_directives.py": [r"tell: the caller heard it, \d+ ms after we asked", r"tell: failed, .*", r"correct: ADVISORY .*",
                         r"proven: False state: delivered", r"greeting observed", r"tell +observed", r"tell +failed"],
    "08_exact_line.py": [r"the clip: enforced - .*", r"the reading: failed - .*", r"not word-exact: .*"],
    "09_director.py": [r"director_reviewer: tell", r"pace: go_to_stage", r"stages: help -> escalate",
                       r"the reviewer's line: observed", r"delay added to replies: 0\.0 ms"],
    "10_monitor_and_hold.py": [r"in chat: tripped, .*", r".*the caller heard: We guarantee Delivery dates are estimates\. Say so\.",
                               r".*delay added to the replies: up to 0 ms", r"in quote: tripped, .*",
                               r".*the caller heard: (We )?Delivery dates are estimates\. Say so\.",
                               r".*delay added to the replies: up to [1-9]\d* ms"],
    "11_own_session.py": [r"caller: Where is order seven\?", r"told: t1 heard", r"ended: caller_left",
                          r"answer p50: \d+ ms, handed over: 1"],
    "12_browser.py": [r"interruptions: 1", r"Assistant: The dinosaur hall .*\[not heard: .*\]", r"Assistant: It opens at noon\."],
    "13_twilio.py": [r"caller: \+15550100 - conversation: \+15550100", r"the caller heard: .*on its way.*Goodbye!",
                     r"ended: the caller is done"],
    "14_test_your_steering.py": [r"passed: test_booking_is_refused_before_verification",
                                 r"passed: test_a_promise_without_a_handoff_is_recovered",
                                 r"passed: test_acknowledged_is_not_spoken"],
}


def run(name: str, *args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if not key.endswith(("_API_KEY", "_AUTH_TOKEN"))}
    return subprocess.run([sys.executable, str(EXAMPLES / name), *args], cwd=cwd, env=env, capture_output=True, text=True,
                          timeout=120)


def mypy(*args: str) -> str:
    """Its output when it found something, else nothing."""
    done = subprocess.run([sys.executable, "-m", "mypy", "--strict", "--cache-dir=.mypy_cache/examples", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)
    return "" if done.returncode == 0 else done.stdout + done.stderr


def test_every_example_has_a_summary() -> None:
    assert NUMBERED == sorted(SUMMARY)


@pytest.mark.parametrize("name", SUMMARY)
def test_examples_run_scripted(name: str, tmp_path: Path) -> None:
    done = run(name, "--scripted", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    lines = iter(done.stdout.splitlines())
    for pattern in SUMMARY[name]:
        assert any(re.fullmatch(pattern, line) for line in lines), f"no line {pattern!r} in order in:\n{done.stdout}"
    assert not list(tmp_path.iterdir()), "a scripted run leaves no files"


@pytest.mark.parametrize("name", SUMMARY)
def test_examples_name_the_missing_key(name: str, tmp_path: Path) -> None:
    done = run(name, cwd=tmp_path)
    assert done.returncode != 0
    assert "EASYV2V_E201" in done.stderr and "OPENAI_API_KEY" in done.stderr, done.stderr[-2000:]


@pytest.mark.parametrize("name", SUMMARY)
def test_examples_typecheck(name: str) -> None:
    assert not mypy(f"examples/{name}")


@pytest.mark.parametrize("name", RECIPES)
def test_recipes_typecheck(name: str) -> None:
    assert "type-checked only" in (EXAMPLES / name).read_text(encoding="utf-8").splitlines()[0]
    assert not mypy("--ignore-missing-imports", f"examples/{name}")        # their frameworks need not be installed


def test_tool_loop_example_runs() -> None:
    app: Any = runpy.run_path(str(EXAMPLES / "05_agent_plain.py"))["app"]
    with rehearse(app) as call:
        call.caller_says("Please book nine thirty")
        call.run_until(lambda call: call.voice_said("Shall I book thursday at 9:30"))
        assert call.tool("book_slot").ran == 0
        call.caller_says("No, leave it")
        call.run_until_quiet()
        assert call.tool("book_slot").ran == 0 and call.tool("book_slot").denied
        call.caller_says("Which times are free on Thursday?")
        call.run_until_quiet()
        assert call.tool("free_slots").ran == 1 and call.voice_said("11:00")
