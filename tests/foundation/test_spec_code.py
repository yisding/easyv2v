"""The specification's code blocks against the package: they type-check, and the source has the same signatures."""

from __future__ import annotations

import ast
import builtins
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from tests.foundation.spec import ROOT, blocks

CONTRACT_SECTIONS = ("5", "8.3", "8.4", "8.5", "8.8")

CONTRACT_IMPORTS = """
from __future__ import annotations
import contextvars
from collections.abc import (AsyncIterator, Awaitable, Callable, Coroutine, Generator, Iterable, Iterator, Mapping,
                             Sequence)
from dataclasses import KW_ONLY, dataclass, field
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, ClassVar, Generic, Literal, Protocol, TypedDict, TypeVar, Unpack, overload
"""


def run_mypy(*arguments: str, cache: str, path: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", f"--cache-dir={ROOT / '.mypy_cache' / cache}", "--no-error-summary",
         *arguments], cwd=ROOT, capture_output=True, text=True,
        env={**os.environ, "MYPYPATH": str(path or "")})


# Directive kinds whose defaults the specification fixes in its prose (5.5, "The internal spoken kinds" and "Trust is
# fixed per kind") while the class body in its code block is `...`.
PROSE_DEFAULTS = {
    "AnswerLine": ["_: KW_ONLY", "retry: int = 0", "trusted: bool = False"],
    "QuestionLine": ["_: KW_ONLY", "retry: int = 0", "trusted: bool = False"],
    "StatusLine": ["_: KW_ONLY", "retry: int = 0"],
    "GreetingLine": ["_: KW_ONLY", "retry: int = 0"],
    "ReofferLine": ["_: KW_ONLY", "retry: int = 0"],
    "IdleLine": ["_: KW_ONLY", "retry: int = 0"],
    "StopOrder": ["_: KW_ONLY", "lifetime: Lifetime = 'once'"],
    "HeardNote": ["_: KW_ONLY", "trusted: bool = False"],
}


# ---- the contract blocks ------------------------------------------------------------------------------

def test_spec_contract_blocks_typecheck(tmp_path: Path) -> None:
    module = tmp_path / "spec_contract.py"
    module.write_text(CONTRACT_IMPORTS + "\n".join(block.code for block in blocks(*CONTRACT_SECTIONS)), encoding="utf-8")
    checked = run_mypy("--disable-error-code=empty-body", str(module), cache="spec")
    assert checked.returncode == 0, checked.stdout + checked.stderr

    differences = [text for block in blocks(*CONTRACT_SECTIONS) for path, code in block.by_file()
                   for text in _differences(path, code)]
    assert not differences, "\n".join(differences)


def test_signature_comparison_sees_a_change() -> None:
    """The comparison above is only worth something if it notices a changed name, type, default, order or member."""
    path = "easyv2v/types.py"
    code = next(code for block in blocks("5.1") for name, code in block.by_file() if name == path)
    assert not list(_differences(path, code))
    for before, after in (("audio_delay_ms: int = 0", "audio_delay_ms: int = 1"), ("NATIVE = 2", "NATIVE = 4"),
                          ("ack_owed: bool", "ack_is_owed: bool"), ("offers: int = 0", "offers: float = 0"),
                          ("    caller_talking: bool\n", ""), ("class Told(StrEnum)", "class Told(IntEnum)")):
        assert before in code
        assert list(_differences(path, code.replace(before, after))), f"{before!r} -> {after!r} went unnoticed"


# ---- the examples ---------------------------------------------------------------------------------------

# What the examples take from "the developer's own code" (2: "`...` in an example stands for the developer's own code").
OWN_CODE = {name: "Any" for name in ("MY_MODEL", "calendar", "db", "payments", "console", "crm", "find_slots", "book_slot",
                                     "scheduler", "reviewer_agent", "support", "own_code")} | {
    "app": "VoiceApp", "session": "Session", "no_guarantees": "Callable[[Speech], Block | None]"}
OWN_IMPORTS = {"app": "from easyv2v import VoiceApp", "session": "from easyv2v import Session",
               "no_guarantees": "from collections.abc import Callable\nfrom easyv2v import Block, Speech"}


def _module_of(code: str) -> str:
    """An example as a module: names it uses and never binds are declared, and `[...]` becomes a list of own code."""
    code = code.replace("[...]", "[own_code]")
    tree = ast.parse(code)
    names = [node for node in ast.walk(tree) if isinstance(node, ast.Name)]
    bound = {node.id for node in names if isinstance(node.ctx, ast.Store)} | set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            bound |= {(alias.asname or alias.name).partition(".")[0] for alias in node.names}
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
    missing = sorted({node.id for node in names} - bound)
    if "Session" in missing and "app" in missing:              # a fragment that continues an earlier example
        missing.remove("Session")
        code = "from easyv2v import Session\n" + code
    unknown = [name for name in missing if name not in OWN_CODE]
    assert not unknown, f"an example uses {unknown}, which is neither imported nor the developer's own code"
    imports = [line for name in missing for line in OWN_IMPORTS.get(name, "from typing import Any").split("\n")
               if line not in code]
    return "\n".join(["from __future__ import annotations", *dict.fromkeys(imports),
                      *(f"{name}: {OWN_CODE[name]}" for name in missing), code])


def test_spec_examples_typecheck(tmp_path: Path) -> None:
    examples = blocks("2")
    assert len(examples) >= 16
    modules = {f"example_line_{block.line}": _module_of(block.code) for block in examples}
    modules["clinic_app"] = next(text for text in modules.values() if "\napp = VoiceApp(" in text)     # imported in 2.9
    modules["misspelled"] = 'from easyv2v import VoiceApp\nVoiceApp("...", greting="Hello")\n'
    for name, text in modules.items():
        (tmp_path / f"{name}.py").write_text(text, encoding="utf-8")
    # no-any-return: the developer's own objects are Any here. empty-body: `...` stands for their code.
    checked = run_mypy("--disable-error-code=empty-body", "--disable-error-code=no-any-return",
                       *(str(tmp_path / f"{name}.py") for name in modules), cache="spec", path=tmp_path)
    errors = [line for line in checked.stdout.splitlines() if ": error:" in line]
    misspelled = [line for line in errors if "misspelled.py" in line]
    assert [line for line in errors if line not in misspelled] == [], checked.stdout + checked.stderr
    assert len(misspelled) == 1 and "greting" in misspelled[0] and "[call-arg]" in misspelled[0], checked.stdout


# ---- comparing definitions ------------------------------------------------------------------------------

def _differences(path: str, code: str) -> Iterator[str]:
    """What the source of `path` does differently from the specification. Extra private or helper names are fine."""
    source = _definitions(_source_text(path))
    for name, wanted in _definitions(code).items():
        found = source.get(name)
        if found is None:
            yield f"{path}: {name} is missing"
        elif isinstance(wanted, ast.ClassDef) and isinstance(found, ast.ClassDef):
            yield from _class_differences(f"{path}: {name}", wanted, found)
        elif _shape(wanted) != _shape(found, like=wanted):
            yield f"{path}: {name}\n    spec:   {_shape(wanted)}\n    source: {_shape(found, like=wanted)}"


def _source_text(path: str) -> str:
    package = "easyv2v/brains/__init__.py"
    if path != package:
        return (ROOT / ("src" if path.startswith("easyv2v/") else "") / path).read_text(encoding="utf-8")
    # what this block shows is exported lazily: each name lives in a module of the package
    return "\n".join(file.read_text(encoding="utf-8").replace("from __future__ import annotations", "")
                     for file in sorted((ROOT / "src" / package).parent.glob("*.py")))


Definition = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef | ast.Assign | ast.AnnAssign


def _definitions(code: str) -> dict[str, Definition]:
    found: dict[str, Definition] = {}
    for node in ast.parse(code).body:
        for name in _names(node):
            assert isinstance(node, Definition)
            overloaded = isinstance(node, ast.FunctionDef) and any("overload" in ast.unparse(d) for d in node.decorator_list)
            found[f"{name}#{sum(key.startswith(name + '#') for key in found)}" if overloaded else name] = node
    return found


def _names(node: ast.stmt) -> list[str]:
    if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
        return [node.name]
    if isinstance(node, ast.AnnAssign):
        return [ast.unparse(node.target)]
    if isinstance(node, ast.Assign):
        return [ast.unparse(target) for target in node.targets]
    return []


def _class_differences(where: str, wanted: ast.ClassDef, found: ast.ClassDef) -> Iterator[str]:
    for part in ("decorator_list", "bases"):
        spec, source = ([_text(item) for item in getattr(node, part)] for node in (wanted, found))
        if spec != source:
            yield f"{where} {part}: spec {spec}, source {source}"
    spec_fields = _fields(wanted) or PROSE_DEFAULTS.get(wanted.name, [])
    source_fields = _fields(found)
    if spec_fields != source_fields:
        yield f"{where} fields\n    spec:   {spec_fields}\n    source: {source_fields}"
    methods = {node.name: node for node in found.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)}
    for node in wanted.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            spec_shape = _shape(node)
            source_shape = _shape(methods[node.name]) if node.name in methods else "missing"
            if spec_shape != source_shape:
                yield f"{where}.{node.name}\n    spec:   {spec_shape}\n    source: {source_shape}"


def _fields(node: ast.ClassDef) -> list[str]:
    """Fields and enum members in order: for a dataclass, exactly what its constructor takes."""
    return [_shape(item) for item in node.body if isinstance(item, ast.Assign | ast.AnnAssign)
            if not _names(item)[0].startswith("__")]


def _shape(node: Definition, *, like: Definition | None = None) -> str:
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        kind = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        decorators = "".join(f"@{_text(item)} " for item in node.decorator_list)
        returns = _text(node.returns) if node.returns else "?"
        return f"{decorators}{kind}({_text(node.args)}) -> {returns}"
    if isinstance(node, ast.AnnAssign):
        value_shown = node.value is not None and not (isinstance(like, ast.AnnAssign) and like.value is None)
        value = f" = {_text(node.value)}" if value_shown and node.value is not None else ""
        return f"{_text(node.target)}: {_text(node.annotation)}{value}"
    if isinstance(node, ast.Assign):
        return f"{ast.unparse(node.targets[0])} = {_text(node.value)}"
    return f"class {node.name}"


def _text(node: ast.AST) -> str:
    """Source text with quoted type names unquoted: `Callable[["View"], bool]` and `Callable[[View], bool]` are one type."""
    return re.sub(r"'(ConversationView)'", r"\1", ast.unparse(node))
