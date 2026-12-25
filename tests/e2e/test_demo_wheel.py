"""T54 on the built wheel: installed into a clean environment, run with the network blocked and no key."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
_BLOCK = '''import socket
def _refuse(*args, **kwargs):
    raise SystemExit("the demo tried to use the network")
socket.getaddrinfo = socket.create_connection = _refuse
class _Socket(socket.socket):
    connect = connect_ex = sendto = _refuse
socket.socket = _Socket
'''


def _uv(*args: str | Path) -> None:
    """One step without the network. What the cache lacks is a reason to skip; anything else is a failure."""
    done = subprocess.run(["uv", *map(str, args), "--offline"], cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        if re.search(r"network was disabled|not found in the cache|--offline", done.stderr):
            pytest.skip(f"uv {args[0]} cannot run offline here, a package is not cached: {done.stderr.strip()[-300:]}")
        pytest.fail(f"uv {' '.join(map(str, args))}\n{done.stderr}")


def test_demo_runs_offline_and_reports_clocks(tmp_path: Path) -> None:
    if shutil.which("uv") is None:
        pytest.skip("uv is not installed, so the wheel cannot be built")
    _uv("build", "--wheel", "--out-dir", tmp_path / "dist", ROOT)
    wheel, = (tmp_path / "dist").glob("*.whl")
    assert "easyv2v/testing/scripted.py" in zipfile.ZipFile(wheel).namelist()
    _uv("venv", "--python", sys.executable, tmp_path / "env")
    python = tmp_path / "env/bin/python"
    _uv("pip", "install", "--python", python, wheel)
    site, = (tmp_path / "env/lib").glob("python*/site-packages")
    (site / "_no_network.py").write_text(_BLOCK)
    (site / "_no_network.pth").write_text("import _no_network\n")    # runs when the interpreter starts
    clean = {"PATH": os.defpath, "HOME": str(tmp_path), "COLUMNS": "110"}

    def run(*command: str | Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run([*map(str, command)], cwd=tmp_path, env=clean, capture_output=True, text=True, timeout=120)
    blocked = run(python, "-c", "import socket; socket.create_connection(('127.0.0.1', 9))")
    assert "tried to use the network" in blocked.stderr
    assert str(ROOT) not in run(python, "-c", "import easyv2v; print(easyv2v.__file__)").stdout

    shown = run(tmp_path / "env/bin/easyv2v", "demo")
    assert (shown.returncode, shown.stderr) == (0, "")
    assert re.search(r"first word p50 +\d\.\d s", shown.stdout) and re.search(r"agent's answer p50 +\d+\.\d s", shown.stdout)
    assert "book_slot denied: stage" in shown.stdout and "guide    FAILED" in shown.stdout
    again = run(tmp_path / "env/bin/easyv2v", "replay", ".easyv2v/sessions/demo.jsonl", "--wire")
    assert again.returncode == 0 and "append_rule" in again.stdout
