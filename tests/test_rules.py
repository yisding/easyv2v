"""The import rules of the specification (section 4) that a linter alone does not check, over the whole package."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from easyv2v.models import table

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "easyv2v"
FILES = sorted(PACKAGE.rglob("*.py"))
PURE = [PACKAGE / name for name in ("steering/planner.py", "steering/floor.py", "steering/delivery.py", "bridge/ledger.py",
                                    "playback/gate.py", "playback/ledger.py")]
PURE += [*sorted((PACKAGE / "prompts").glob("*.py")), *sorted(PACKAGE.rglob("*_wire.py"))]

SHIPPED = list(table._SHIPPED)
NAMES = ({provider for provider, _ in SHIPPED} | {model for _, model in SHIPPED}
         | {f"{provider}/{model}" for provider, model in SHIPPED}
         | {table.model_row(*pair).capabilities.surface for pair in SHIPPED})

Rule = Callable[[ast.AST], Iterator[tuple[int, str]]]


def _found(rule: Rule, files: list[Path]) -> list[str]:
    return [f"{file.relative_to(ROOT)}:{line}: {what}" for file in files
            for line, what in rule(ast.parse(file.read_text(encoding="utf-8")))]


# ---- rule 2: no name is compared outside models/table.py -------------------------------------------------

def name_comparisons(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """String literals equal to a registered name, in a comparison, a membership test, a `case` or a dictionary key."""
    for node in ast.walk(tree):
        parts: list[ast.expr] = []
        if isinstance(node, ast.Compare):
            for side in (node.left, *node.comparators):
                parts += side.elts if isinstance(side, ast.Tuple | ast.List | ast.Set) else [side]
        elif isinstance(node, ast.MatchValue):
            parts = [node.value]
        elif isinstance(node, ast.Dict):
            parts = [key for key in node.keys if key is not None]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("frozenset", "set"):
            continue                                       # its elements are seen when it is compared with a literal
        for part in parts:
            for value in part.elts if isinstance(part, ast.Tuple) else [part]:
                if isinstance(value, ast.Constant) and value.value in NAMES:
                    yield value.lineno, f"compares with the name {value.value!r}; read a field of the row instead"


def test_no_model_name_is_compared_outside_the_table() -> None:
    assert {"openai", "gemini", "azure-openai", "scripted", "gpt-live-1.2", "bidi", "live-ws", "live-interactions",
            "gemini/gemini-live-1"} <= NAMES
    assert _found(name_comparisons, [file for file in FILES if file != PACKAGE / "models" / "table.py"]) == []


@pytest.mark.parametrize("code", [
    'x == "openai"', '"gemini" != x', 'x in ("a", "bidi")', 'x in ["gpt-live-1.2"]', '{"gemini/gemini-live-1": 1}',
    'match x:\n    case "scripted": pass', 'match x:\n    case "a" | "live-ws": pass', '("openai", m) == x',
    '{("openai", "m"): 1}'])
def test_name_rule_sees(code: str) -> None:
    assert list(name_comparisons(ast.parse(code)))


@pytest.mark.parametrize("code", ['model = "openai/gpt-live-1.2"', 'f("gemini")', 'x == "openai-live"', '{"a": "openai"}'])
def test_name_rule_allows(code: str) -> None:
    assert not list(name_comparisons(ast.parse(code)))


# ---- rule 3: no clock is read outside _clock.py ----------------------------------------------------------

_CLOCKS = {"time": {"time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns"},
           "datetime": {"now", "utcnow", "today"}, "date": {"today"}}


def clock_reads(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """Calls or imports of a clock function, and `.time()` on anything but super() (the virtual loop defines the clock)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "time":
            for alias in node.names:
                if alias.name in _CLOCKS["time"]:
                    yield node.lineno, f"imports time.{alias.name}"
        elif isinstance(node, ast.Attribute):
            owner = ast.unparse(node.value)
            if node.attr in _CLOCKS.get(owner.rpartition(".")[2], ()):
                yield node.lineno, f"uses {owner}.{node.attr}"
            elif node.attr == "time" and owner != "super()":
                yield node.lineno, f"uses {owner}.time"


def test_no_clock_is_read_outside_the_clock_module() -> None:
    assert _found(clock_reads, [PACKAGE / "_clock.py"])
    assert _found(clock_reads, [file for file in FILES if file != PACKAGE / "_clock.py"]) == []


@pytest.mark.parametrize("code", [
    "time.monotonic()", "from time import time", "datetime.now()", "datetime.datetime.now()", "loop.time()",
    "asyncio.get_running_loop().time()", "clock = time.time"])
def test_clock_rule_sees(code: str) -> None:
    assert list(clock_reads(ast.parse(code)))


# ---- rule 4: the pure modules do not know asyncio ---------------------------------------------------------

def asyncio_imports(tree: ast.AST) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
            [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        if any(module.partition(".")[0] == "asyncio" for module in modules):
            yield getattr(node, "lineno", 0), "imports asyncio"


def test_pure_modules_do_not_import_asyncio() -> None:
    assert len(PURE) >= 11 and all(file.exists() for file in PURE)
    assert _found(asyncio_imports, PURE) == []
    assert list(asyncio_imports(ast.parse("def f():\n    from asyncio import sleep")))


# ---- the layers, and rule 1 --------------------------------------------------------------------------------

def test_import_linter_layers_pass() -> None:
    command = Path(sys.executable).with_name("lint-imports")
    checked = subprocess.run([str(command), "--no-cache"], cwd=ROOT, capture_output=True, text=True)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert "0 broken" in checked.stdout


def test_every_file_postpones_annotations() -> None:
    late = [str(file.relative_to(ROOT)) for file in FILES if file.read_text(encoding="utf-8").strip()
            and "from __future__ import annotations" not in file.read_text(encoding="utf-8")]
    assert late == []
