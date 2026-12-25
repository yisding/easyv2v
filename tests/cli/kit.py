"""What the tests of the command share."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from easyv2v.cli.main import main


@pytest.fixture
def here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty directory to work in. What is imported from it is forgotten afterwards."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "modules", dict(sys.modules))
    return tmp_path


def envelope(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, Any], str]:
    """(exit code, the only object on stdout, stderr)"""
    code = main([*argv, "--json"])
    out, err = capsys.readouterr()
    assert out.count("\n") == 1
    parsed: dict[str, Any] = json.loads(out)
    assert parsed["schema_version"] == 1 and parsed["command"] == (argv[0] if argv else "")
    assert ("error" in parsed) != ("data" in parsed)
    return code, parsed, err
