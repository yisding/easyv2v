"""docs/latency.md shows the rows of latency_table(), and the values of the profiles."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

from easyv2v import BALANCED, FAST, STRICT, BridgePolicy
from easyv2v.models import model_row
from easyv2v.steering.planner import latency_table

TEXT = (Path(__file__).resolve().parents[2] / "docs" / "latency.md").read_text(encoding="utf-8")
MODELS = (("openai", "gpt-live-1.2"), ("gemini", "gemini-live-1"), ("gemini", "gemini-live-duplex-1"))


def table(first: str) -> list[list[str]]:
    """The rows under the header that begins with this cell."""
    lines = iter(TEXT.splitlines())
    next(line for line in lines if line.startswith(f"| {first} |"))
    next(lines)
    rows: list[list[str]] = []
    for line in lines:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split(" | ")])
    return rows


def test_latency_doc_generated_from_latency_table() -> None:
    rows = {f"{provider}/{model}": model_row(provider, model) for provider, model in MODELS}
    assert table("Mechanism") == [list(row.values()) for row in latency_table(rows, BALANCED, BridgePolicy())]


def test_latency_doc_shows_the_profiles() -> None:
    assert table("") == [[f"`{item.name}`", *(str(getattr(profile, item.name)) for profile in (FAST, BALANCED, STRICT))]
                         for item in fields(BALANCED) if item.name != "name"]
