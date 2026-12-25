"""The package as a whole: it imports with no extra, exports what the specification lists, and type-checks."""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
import re
import subprocess
import sys

import easyv2v
from tests.foundation.spec import ROOT, SPEC, blocks
from tests.foundation.test_spec_code import CONTRACT_SECTIONS, _definitions, run_mypy

SUBMODULE_EXPORTS = {                                      # what 9 places in each subpackage, by name
    "easyv2v.models": {"GPTLive", "GeminiLive", "GeminiDuplex", "Slot", "Resolved", "resolve", "model_row",
                       "resolve_model", "register_model", "voice_model"},
    "easyv2v.brains": {"OpenAIAgents", "PydanticAI", "LangGraph", "EasyV2VGate", "stateless", "tool_loop", "ChatReply",
                       "ChatToolCall", "register_brain",
                       "Chat", "Deps", "Memory"},     # the type aliases the block of 5.8 places in this package
    "easyv2v.transports": {"LocalTransport", "BrowserTransport", "TwilioTransport", "MemoryTransport"},
    "easyv2v.testing": {"ScriptedVoiceModel", "ScriptedBrain", "Wait", "Call", "Ask", "Caller", "Fault", "rehearse",
                        "run_scenario"},
}

# Runs in a fresh interpreter where only the standard library, easyv2v and its one dependency can be imported.
WITHOUT_EXTRAS = """
import importlib, sys
class NoExtras:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] not in {*sys.stdlib_module_names, "easyv2v", "websockets"}:
            raise ModuleNotFoundError(f"not installed: {name}", name=name)
sys.meta_path.insert(0, NoExtras())
import easyv2v
early = sorted(name for name in sys.modules if name.startswith("easyv2v."))
assert not early, f"import easyv2v also imported {early}"
for package in ("easyv2v", "easyv2v.models", "easyv2v.brains", "easyv2v.transports", "easyv2v.testing"):
    module = importlib.import_module(package)
    for name in module.__all__:
        try:
            getattr(module, name)
        except ModuleNotFoundError as failure:
            # an adapter class may need its own framework; nothing else may
            assert package == "easyv2v.brains", (package, name, failure)
for name in ("app", "cli.main", "session.session", "steering.api", "testing.loop"):
    importlib.import_module("easyv2v." + name)
"""


def _listed_exports() -> list[str]:
    text = SPEC.read_text(encoding="utf-8")
    found = re.search(r"^\*\*Top-level exports\*\* [^`]*`([^`]+)`", text, re.M)
    assert found
    return found.group(1).split(", ")


def test_package_imports_and_export_snapshot() -> None:
    alone = subprocess.run([sys.executable, "-c", WITHOUT_EXTRAS], capture_output=True, text=True)
    assert alone.returncode == 0, alone.stderr

    listed = _listed_exports()
    assert len(listed) == len(set(listed)) and set(easyv2v._HOME) == set(listed)
    assert set(easyv2v.__all__) == {*listed, "__version__"}
    for package, names in SUBMODULE_EXPORTS.items():
        module = importlib.import_module(package)
        assert names <= set(module.__all__), f"{package} does not export {names - set(module.__all__)}"
        extra = set(module.__all__) - names
        assert package == "easyv2v.testing" or not extra, f"{package} also exports {extra}"
        assert all(name == "at" or name.startswith(("on_", "assert_")) for name in extra)
    for package in ("easyv2v", *SUBMODULE_EXPORTS):
        module = importlib.import_module(package)
        for name, home in module._HOME.items():
            assert getattr(module, name) is getattr(importlib.import_module(home), name)
            assert name in dir(module)

    # every module of the package, and every name the contract shows
    for info in pkgutil.walk_packages(easyv2v.__path__, "easyv2v."):
        if not info.name.endswith("__main__"):
            importlib.import_module(info.name)
    for block in blocks(*CONTRACT_SECTIONS):
        for path, code in block.by_file():
            module = importlib.import_module(path.removesuffix(".py").removesuffix("/__init__").replace("/", "."))
            homes = [module, *(item for item in vars(module).values() if inspect.ismodule(item))]     # a package's files
            for name in _definitions(code):
                assert any(name.partition("#")[0] in dir(home) for home in homes), f"{path} has no {name}"


def test_every_file_of_the_layout_exists() -> None:
    """The file tables of section 4, against the tree."""
    text = SPEC.read_text(encoding="utf-8")
    layout = text[text.index("## 4. Package layout"):text.index("**Import rules**")]
    listed = set(re.findall(r"^\| `([\w/]+\.py)` \| \d+ \|", layout, re.M)) | {"oversight.py"}
    package = ROOT / "src" / "easyv2v"
    present = {str(path.relative_to(package)) for path in package.rglob("*.py")}
    assert len(listed) == 80                               # "14,010 lines in 80 files"
    assert listed <= present, f"missing: {sorted(listed - present)}"
    unlisted = {name for name in present - listed if not name.endswith("__init__.py")}
    assert not unlisted, f"not in the layout: {sorted(unlisted)}"


def _owners() -> dict[str, str]:
    """Source file -> the work package that owns it, from the "Owns" lines of section 11."""
    text = SPEC.read_text(encoding="utf-8")
    owners: dict[str, str] = {}
    for package, owned in re.findall(r"^### (WP\w+):.*?^\*\*Owns:\*\* (.*?)$", text[text.index("## 11. Work packages"):],
                                     re.M | re.S):
        for path in re.findall(r"`(src/easyv2v/[^`]+\.py)`", owned):
            group = re.search(r"\{([^}]*)\}", path)
            for one in ([path.replace(group.group(0), name) for name in group.group(1).split(",")] if group else [path]):
                assert one not in owners, f"{one} has two owners"
                owners[one.removeprefix("src/easyv2v/")] = package
    return owners


def test_skeleton_bodies_name_their_owner() -> None:
    """Every source file has exactly one owner, and a body that is not written yet raises NotImplementedError("WPn")
    with the package that will write it. The frozen files have no such body."""
    package = ROOT / "src" / "easyv2v"
    owners = _owners()
    assert set(owners) == {str(path.relative_to(package)) for path in package.rglob("*.py")}
    wrong = []
    for name, owner in owners.items():
        for node in ast.walk(ast.parse((package / name).read_text(encoding="utf-8"))):
            unwritten = re.fullmatch(r"raise NotImplementedError\('(WP\w+)'\)", ast.unparse(node))
            if unwritten and (owner == "WP0a" or unwritten.group(1) != owner):
                wrong.append(f"{name}:{getattr(node, 'lineno', 0)}: {ast.unparse(node)} in a file of {owner}")
    assert wrong == []
    assert re.fullmatch(r"raise NotImplementedError\('(WP\w+)'\)", ast.unparse(ast.parse('raise NotImplementedError("WP3")')))


def test_mypy_strict_clean() -> None:
    checked = run_mypy("src", "probes", "tests/support", "tests/contract", "tests/fakes", "tests/foundation",
                       "tests/conftest.py", "tests/test_rules.py", cache="wp0a")
    assert checked.returncode == 0, checked.stdout + checked.stderr
