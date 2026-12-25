"""Reads docs/design/SPEC.md: its code blocks, by file, and its tables. Used by the foundation tests only."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "docs" / "design" / "SPEC.md"

_HEADING = re.compile(r"^#{2,3} (\d+(?:\.\d+)?)[. ]")
_NAMED_FILE = re.compile(r"\(`([\w/]+\.py)`\)")
_FILE_COMMENT = re.compile(r"^# ((?:easyv2v|tests|probes)/[\w/]+\.py)\b")


@dataclass(frozen=True, slots=True)
class Block:
    section: str                       # "5.3"
    line: int                          # 1-based line of its first code line
    file: str                          # the file its first lines belong to: named by the heading, or shown last before it
    code: str

    def by_file(self) -> Iterator[tuple[str, str]]:
        """(path, code) for each file the block shows. A comment line with a path starts a new file."""
        path, lines = self.file, list[str]()
        for text in self.code.splitlines():
            named = _FILE_COMMENT.match(text)
            if named:
                if any(line.strip() for line in lines):
                    yield path, "\n".join(lines)
                path, lines = named.group(1), []
            else:
                lines.append(text)
        if any(line.strip() for line in lines):
            yield path, "\n".join(lines)


def blocks(*sections: str) -> list[Block]:
    """The python blocks of the given sections. "5" means all of 5.x; "8.3" means that one."""
    found: list[Block] = []
    section, file, start, code = "", "", 0, list[str]()
    fence = ""                         # "" outside a block, else the language of the open one ("-" when it has none)
    for number, text in enumerate(SPEC.read_text(encoding="utf-8").splitlines(), 1):
        if text.startswith("```"):
            if not fence:
                fence, start, code = text[3:].strip() or "-", number + 1, []
                continue
            if fence == "python" and (section in sections or section.split(".")[0] in sections):
                found.append(Block(section, start, file, "\n".join(code) + "\n"))
                file = [file, *(path for path, _ in found[-1].by_file())][-1]
            fence = ""
        elif fence:
            code.append(text)
        else:
            heading = _HEADING.match(text)
            if heading:
                section = heading.group(1)
                named = _NAMED_FILE.search(text)
                file = f"easyv2v/{named.group(1)}" if named else ""
    if not found:
        raise LookupError(f"no python blocks in sections {sections}")
    return found


def table(first_header: str, *, after: str = "") -> tuple[list[str], list[list[str]]]:
    """(header cells, rows) of the first table after the line starting with `after` whose first header is as given."""
    lines = SPEC.read_text(encoding="utf-8").splitlines()
    begin = next(i for i, text in enumerate(lines) if text.startswith(after))
    at = next(i for i in range(begin, len(lines)) if lines[i].startswith("|") and _cells(lines[i])[0] == first_header)
    rows: list[list[str]] = []
    for text in lines[at + 2:]:
        if not text.startswith("|"):
            break
        rows.append(_cells(text))
    return _cells(lines[at]), rows


def _cells(line: str) -> list[str]:
    return [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
