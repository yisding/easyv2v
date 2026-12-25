"""Every `easyv2v ...` command that a page or a hint shows is one that the command line takes."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from easyv2v.cli.main import _parser

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "src/easyv2v/cli/data"
PAGES = [ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "llms.txt", *(ROOT / "docs").glob("*.md"), *(ROOT / "docs/reference").glob("*.md"),
         *DATA.rglob("*.md"), *DATA.rglob("*.tmpl")]


def commands(text: str) -> list[str]:
    """In backticks, which may break over a line, and in the lines of a shell block."""
    prose = re.sub(r"^```.*?^```$", "", text, flags=re.M | re.S)
    found = [" ".join(code.split()) for code in re.findall(r"`([^`]+)`", prose)]
    for block in re.findall(r"^```bash\n(.*?)^```$", text, re.M | re.S):
        found += [line.partition("  #")[0].strip() for line in block.splitlines()]
    return [re.sub(r"^(\$ )?(uv run )?easyv2v ", "", line) for line in found if re.match(r"(\$ )?(uv run )?easyv2v [a-z]", line)]


@pytest.mark.parametrize("page", PAGES, ids=lambda page: str(page.relative_to(ROOT)))
def test_every_command_of_a_page_parses(page: Path) -> None:
    for command in commands(page.read_text(encoding="utf-8")):
        _parser().parse_args(shlex.split(command))                     # raises E501 with the usage line


def test_the_commands_are_found() -> None:
    assert commands("Run `easyv2v doctor\nmy_app:app`.\n```bash\nuv run easyv2v demo   # no key\n```\n") == ["doctor my_app:app", "demo"]
    assert sum(len(commands(page.read_text(encoding="utf-8"))) for page in PAGES) > 20
