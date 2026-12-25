"""`easyv2v doctor`: what it reports, and when it fails."""

from __future__ import annotations

import json
import re
import socket
import sys
from pathlib import Path
from typing import Any

import pytest

from easyv2v.cli.main import MODELS, main
from easyv2v.models.table import model_row, resolve_model
from tests.cli.kit import envelope, here

__all__ = ["here"]
APP = '''
from easyv2v import VoiceApp, tool
from easyv2v.brains import tool_loop

@tool
def book_slot(day: str) -> str:
    "Book a slot."
    return "booked"

async def chat(messages, tools): ...

app = VoiceApp("You are the receptionist of Bright Dental.", agent=tool_loop(chat, tools=[book_slot]){options})
app.run("browser")
'''


def write_app(folder: Path, name: str, options: str = "") -> str:
    (folder / f"{name}.py").write_text(APP.replace("{options}", options), encoding="utf-8")
    return f"{name}:app"


def test_doctor_exits_zero_without_keys(here: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def no_socket(*_: object) -> None:
        raise AssertionError("doctor connects to nothing")
    monkeypatch.setattr(socket.socket, "connect", no_socket)
    assert main(["doctor"]) == 0
    text = capsys.readouterr().out
    assert "OPENAI_API_KEY not set" in text and "GEMINI_API_KEY not set" in text
    assert re.search(r"openai-agents +(openai-agents \d|missing)", text) and "HTTP GET" in text
    code, report, _ = envelope(capsys, "doctor", write_app(here, "clinic"))
    assert code == 0 and report["status"] == "ok"                     # the missing key is reported, and is no failure
    (missing,) = report["data"]["issues"]
    assert missing["code"] == "EASYV2V_E201" and missing["blocking"]
    assert "Tool gate: intercept" in report["data"]["checks"]["agent"]
    assert report["data"]["checks"]["tools"] == "book_slot (write)   undeclared (treated as writes): none"     # @tool declares it

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    assert main(["doctor", "clinic:app"]) == 0
    out, err = capsys.readouterr()
    assert "OPENAI_API_KEY set" in out and "The app has no problems." in out and "sk-secret" not in out + err


def test_doctor_fails_on_a_broken_app(here: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, report, _ = envelope(capsys, "doctor", write_app(here, "broken", ', behaviour={"note_slott": 1}, read_only=["bok"]'))
    assert code == 4 and report["status"] == "error"
    assert {issue["code"] for issue in report["data"]["issues"]} >= {"EASYV2V_E107"}


@pytest.mark.parametrize("model", MODELS)
def test_doctor_prints_row_with_probes(model: str, capsys: pytest.CaptureFixture[str]) -> None:
    code, report, _ = envelope(capsys, "doctor", "--model", model)
    assert code == 0 and report["data"]["model"] == model
    settings, behaviour = report["data"]["settings"], model_row(*resolve_model(model)).behaviour
    assert settings
    for key, shown in settings.items():
        setting: Any = getattr(behaviour, key)
        assert (shown["grade"], shown["probe"]) == (setting.grade, setting.probe or "")
        if setting.grade == "provisional":
            assert re.fullmatch(r"python -m probes (openai|gemini)( [A-Z]| \d+)+", shown["settle_with"]), key
    assert main(["doctor", "--model", model]) == 0
    text = capsys.readouterr().out
    assert all(re.search(rf"^  {key} .*{shown['grade']}", text, re.M) for key, shown in settings.items())


def test_doctor_names_the_probe_of_a_line(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    text = capsys.readouterr().out
    assert re.search(r"^  untrusted_unprompted_via +fact_then_rule +provisional +python -m probes openai B$", text, re.M)
    assert re.search(r"^  settle_ms +normal 350, brisk 120", text, re.M)
    assert "vad_prefix_ms" not in text                                 # GPT-Live has no such setting
    assert main(["doctor", "--model", "gpt-nonsense"]) == 4


def test_doctor_shows_the_apps_own_overrides(here: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = write_app(here, "tuned", ', model="gemini/gemini-live-1", behaviour={"inline_answer_s": 0.5}')
    _, report, _ = envelope(capsys, "doctor", target)
    assert report["data"]["model"] == MODELS[1]
    changed = report["data"]["settings"]["inline_answer_s"]
    assert (changed["value"], changed["grade"], changed["settle_with"]) == ("0.5", "override", "")


def test_doctor_warns_on_instruction_like_greeting(here: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, report, _ = envelope(capsys, "doctor", write_app(here, "bossy", ', greeting="Greet the caller warmly."'))
    (warning,) = [issue for issue in report["data"]["issues"] if issue["code"] == "EASYV2V_W109"]
    assert code == 0 and not warning["blocking"] and "Greet the caller warmly." in warning["message"]
    assert main(["doctor", "bossy:app"]) == 0
    assert re.search(r"^warning +EASYV2V_W109: ", capsys.readouterr().out, re.M)
    _, report, _ = envelope(capsys, "doctor", write_app(here, "kind", ', greeting="Hello, this is Bright Dental."'))
    assert "W109" not in json.dumps(report["data"]["issues"])


def test_doctor_reports_devices_that_cannot_be_used(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    class Broken:
        @staticmethod
        def query_devices(kind: str) -> Any:
            raise OSError("PortAudio not initialized")
    monkeypatch.setitem(sys.modules, "sounddevice", Broken)
    assert main(["doctor"]) == 0
    assert "no usable device: PortAudio not initialized" in capsys.readouterr().out
