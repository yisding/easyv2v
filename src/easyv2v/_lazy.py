"""Names of a package that are imported when they are first used."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Mapping
from typing import Any


def lazy(package: str, exports: Mapping[str, str]) -> tuple[Callable[[str], Any], Callable[[], list[str]], dict[str, str]]:
    """`exports`: module -> the names it holds, with spaces between them. Returns the `__getattr__` and the `__dir__` of
    the package, and the home of each name."""
    home = {name: module for module, names in exports.items() for name in names.split()}
    own = vars(sys.modules[package])

    def find(name: str) -> Any:
        module = home.get(name)
        if module is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        own[name] = value = getattr(importlib.import_module(module), name)
        return value

    return find, lambda: sorted({*own, *own["__all__"]}), home
