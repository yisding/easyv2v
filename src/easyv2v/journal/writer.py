"""The session journal: one append-only JSONL file per session."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any


class Journal:
    path: Path | None
    degraded: bool
    def __init__(self, path: Path | None, *, session_id: str, wire: bool) -> None:
        raise NotImplementedError("WP4")

    def write(self, name: str, data: Mapping[str, Any], *, cause: str | None = None) -> int:
        # never raises, never blocks
        raise NotImplementedError("WP4")

    def records(self) -> Iterator[Mapping[str, Any]]:
        raise NotImplementedError("WP4")

    def close(self) -> None:
        raise NotImplementedError("WP4")


def read_journal(path: Path) -> Iterator[Mapping[str, Any]]:
    # unknown keys ignored; a torn last line accepted; E601
    raise NotImplementedError("WP4")
