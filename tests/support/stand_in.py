"""Replaces stubs of the skeleton in every module that already imported them."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import pytest


def is_stub(thing: object) -> bool:
    """Is this function, or this class's constructor, still a skeleton body that only raises NotImplementedError?"""
    function = getattr(thing, "__init__", thing) if isinstance(thing, type) else thing
    code = getattr(function, "__code__", None)
    return code is not None and code.co_names == ("NotImplementedError",)


def fill(monkeypatch: pytest.MonkeyPatch, module: str, name: str, stand_in: Callable[..., Any], *sample: Any) -> bool:
    """Put `stand_in` in place of `module.name` if that is still a stub: with a `sample`, if calling it with the sample
    raises NotImplementedError; with none, if its body only raises NotImplementedError.

    So a stand-in retires by itself as soon as the real function exists. Returns whether it was needed."""
    __import__(module)
    real = getattr(sys.modules[module], name)
    if not sample:
        if not is_stub(real):
            return False
    else:
        try:
            real(*sample)
        except NotImplementedError:
            pass
        except Exception:
            return False                                   # implemented; it only disliked the sample
        else:
            return False
    for loaded_name, loaded in list(sys.modules.items()):
        if loaded_name.partition(".")[0] == "easyv2v" and vars(loaded).get(name) is real:
            monkeypatch.setattr(loaded, name, stand_in)
    return True


def fill_all(monkeypatch: pytest.MonkeyPatch, module: str, stand_ins: dict[str, Callable[..., Any]]) -> list[str]:
    """fill() for several names of one module. Returns the names that were filled."""
    return [name for name, stand_in in stand_ins.items() if fill(monkeypatch, module, name, stand_in)]
