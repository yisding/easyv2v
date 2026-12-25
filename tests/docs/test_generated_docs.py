"""The generated documents are what the code renders today, and every document is where the route table says."""

from __future__ import annotations

import json
import re
from importlib import resources
from pathlib import Path

import pytest

from easyv2v.cli.main import generated_docs
from easyv2v.events import EVENTS

ROOT = Path(__file__).resolve().parents[2]
DATA = resources.files("easyv2v.cli") / "data"
ROUTES = json.loads((DATA / "routes.json").read_text(encoding="utf-8"))
DOCUMENTS = [route["path"] for route in ROUTES] + ["llms.txt", "CHANGELOG.md"]


def test_generated_docs_and_llms_txt_up_to_date(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)                                      # the demo writes its journal where it runs
    pages = generated_docs(ROOT)
    assert {"docs/latency.md", "docs/models.md", "docs/reference/errors.md", "docs/reference/events.md", "llms.txt",
            "README.md"} == set(pages)
    stale = [name for name, text in pages.items() if (ROOT / name).read_text(encoding="utf-8") != text]
    assert not stale, f"{stale} differ from the code: run `uv run easyv2v docs --write .`"


def test_every_event_is_described() -> None:
    groups = json.loads((DATA / "docs" / "events.json").read_text(encoding="utf-8"))
    assert sorted(name for group in groups.values() for name in group) == sorted(kind.__name__ for kind in EVENTS.values())


@pytest.mark.parametrize("route", ROUTES, ids=lambda route: route["path"])
def test_each_document_opens_with_its_question(route: dict[str, str]) -> None:
    text = (ROOT / route["path"]).read_text(encoding="utf-8")
    if route["path"] != "README.md":
        assert route["question"] in text[:400]


@pytest.mark.parametrize("name", DOCUMENTS)
def test_links_lead_somewhere(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    for target in re.findall(r"\]\((?!https?:)([^)\s]+)\)", text):
        path, _, anchor = target.partition("#")
        found = (ROOT / name).parent / path if path else ROOT / name
        assert found.exists(), f"{name} links to {target}"
        if anchor:
            headings = re.findall(r"^#+ (.+)$", found.read_text(encoding="utf-8"), re.M)
            assert anchor in {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}, target
