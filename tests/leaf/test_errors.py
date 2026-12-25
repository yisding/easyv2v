"""easyv2v.errors: the registry, the printed form and explain()."""

from __future__ import annotations

import copy
import importlib.metadata
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from easyv2v import errors
from easyv2v.errors import EasyV2VError, add_extras, error, explain
from tests.foundation import spec

SOURCE = Path(errors.__file__).parent

CODES = [code for row in spec.table("Code", after="### 5.16")[1] for code in row[0].split(" / ")]


def test_every_error_code_has_message_cause_fix() -> None:
    assert sorted(errors._REGISTRY) == sorted(CODES)        # every code of 5.16, and no other
    for code, entry in errors._REGISTRY.items():
        assert all(len(text) >= 10 and text == text.strip() for text in entry), code
        assert not entry.message.endswith(".") and entry.cause.endswith("."), code
        made = error(code)
        assert (made.code, made.message, made.fix) == (f"EASYV2V_{code}", entry.message, entry.fix)
    assert len({entry.message for entry in errors._REGISTRY.values()}) == len(CODES)


def test_the_fix_names_what_the_specification_asks_for() -> None:
    for code, parts in {"E101": ["agent="], "E102": ["register_model"], "E106": ["Agent(", "tool_loop("],
                        "E116": ["ScriptedBrain", "PydanticAI", "Agents SDK", "LangChain"], "E202": ["uv add"],
                        "E201": ["OPENAI_API_KEY", "GEMINI_API_KEY", "easyv2v demo"], "E411": ['"allow_writes": True'],
                        "E112": ["session_factory=", "directors=[MyDirector]"], "W107": ["agent_can="],
                        "W111": ['language="en"', "stop_phrases=", "ToolRule.gate"]}.items():
        assert all(part in error(code).fix for part in parts), code


def test_error_string_format() -> None:
    made = error("E404")
    assert str(made).splitlines() == [f"EASYV2V_E404: {made.message}", f"Fix: {made.fix}", "Run `easyv2v explain E404`"]
    assert str(EasyV2VError("EASYV2V_E404", "no audio")) == "EASYV2V_E404: no audio\nRun `easyv2v explain E404`"
    own = error("EASYV2V_E404", message="'Hello' has no audio", fix="pass a Clip", line="Hello")
    assert (own.message, own.fix, dict(own.context)) == ("'Hello' has no audio", "pass a Clip", {"line": "Hello"})
    assert error("E404", fix="").fix == ""


def test_a_registry_message_names_the_plain_values_of_the_context() -> None:
    made = error("E204", host="0.0.0.0", port=8080, transport=object())
    assert made.message == "a non-loopback bind needs a token (host='0.0.0.0', port=8080)"
    assert set(made.context) == {"host", "port", "transport"}
    assert len(error("E406", text="x" * 5_000).message) < 200


def test_errors_can_be_copied_between_threads_and_processes() -> None:
    made = copy.deepcopy(error("E305", task="t1"))
    assert (made.code, made.context) == ("EASYV2V_E305", {"task": "t1"}) and made.fix


def test_a_language_without_phrases_has_a_code() -> None:
    made = error("W111")
    assert (made.code, made.message) == ("EASYV2V_W111", "no phrase table for this language")
    assert error("EASYV2V_W111").fix == made.fix and f"Fix: {made.fix}" in explain("W111")
    assert "Warning" in explain("W111") and "W111" in errors._REGISTRY


def test_explain_text_for_every_code() -> None:
    for code in CODES:
        entry, text = errors._REGISTRY[code], explain(code)
        assert text.startswith(f"EASYV2V_{code}: ")
        assert entry.message in text and f"Why: {entry.cause}" in text and f"Fix: {entry.fix}" in text
        assert ("Warning" in text.splitlines()[1]) == code.startswith("W")
        assert explain(code.lower()) == explain(f"EASYV2V_{code}") == text
    with pytest.raises(EasyV2VError, match=r"E501.*'E4044'.*did you mean E404") as raised:
        explain("E4044")
    assert re.search(r"\bE101\b.*\bW111\b", raised.value.fix)


def test_every_code_raised_in_the_package_is_registered() -> None:
    """error() with an unknown code is a KeyError at the worst moment: when something else has already gone wrong."""
    used: dict[str, str] = {}
    for path in sorted(SOURCE.rglob("*.py")):
        for code in re.findall(r"""\b(?:error|Issue|explain)\(\s*f?["'](?:EASYV2V_)?([EW]\d{3})["']""", path.read_text(encoding="utf-8")):
            used.setdefault(code, path.name)
    assert len(used) >= 5                                   # the scan finds the calls at all
    assert {code: where for code, where in used.items() if code not in errors._REGISTRY} == {}
    for code in used:
        assert error(code).code == f"EASYV2V_{code}" and explain(code)
    with pytest.raises(KeyError):
        error("E999")                                       # an unknown code is a bug, and loud
    assert error("EASYV2V_W110").code == "EASYV2V_W110" and error("E305", message=None).message == errors._REGISTRY["E305"].message


def test_error_text_is_safe_to_print() -> None:
    made = error("E103", value="line one\nFix: do something else", count=3, flag=True, ratio=0.5, nothing=None)
    assert made.message.count("\n") == 0 and str(made).splitlines()[1].startswith("Fix: use a value")      # one line each
    assert "count=3" in made.message and "nothing" not in made.message and made.context["nothing"] is None
    assert str(EasyV2VError("EASYV2V_E404", "m", "f", {"k": 1})) == "EASYV2V_E404: m\nFix: f\nRun `easyv2v explain E404`"


@pytest.mark.parametrize("origin, prefix, command", [
    (None, "/app/.venv", 'uv add "easyv2v[local,aec]"'),
    ({"url": "file:///src/easy%20v2v"}, "/src/easy v2v/.venv", "uv sync --inexact --extra local --extra aec"),
    ({"url": "file:///src/easyv2v"}, "/app/.venv", 'uv add "easyv2v[local,aec] @ /src/easyv2v"'),
    ({"url": "https://example.org/v.git", "vcs_info": {"vcs": "git"}}, "/app/.venv",
     'uv add "easyv2v[local,aec] @ git+https://example.org/v.git"')])
@pytest.mark.skipif(sys.platform == "win32", reason="the paths of this test are POSIX paths")
def test_the_command_for_an_extra_fits_how_easyv2v_was_installed(origin: dict[str, Any] | None, prefix: str, command: str,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    text = None if origin is None else json.dumps(origin)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: SimpleNamespace(read_text=lambda file: text))
    monkeypatch.setattr(sys, "prefix", prefix)
    assert add_extras("local", "aec") == command
