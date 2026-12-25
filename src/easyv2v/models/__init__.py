"""Voice models: the descriptors, the capability and behaviour table, and `Slot` for overriding it."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.models.capabilities import Slot as Slot
    from easyv2v.models.gemini_bidi import GeminiLive as GeminiLive
    from easyv2v.models.gemini_li import GeminiDuplex as GeminiDuplex
    from easyv2v.models.gpt_live import GPTLive as GPTLive
    from easyv2v.models.table import (
        Resolved as Resolved,
        model_row as model_row,
        register_model as register_model,
        resolve as resolve,
        resolve_model as resolve_model,
        voice_model as voice_model,
    )

# module -> the names it provides; nothing is imported before one of them is used
_EXPORTS: dict[str, str] = {
    "easyv2v.models.gpt_live": "GPTLive",
    "easyv2v.models.gemini_bidi": "GeminiLive",
    "easyv2v.models.gemini_li": "GeminiDuplex",
    "easyv2v.models.capabilities": "Slot",
    "easyv2v.models.table": "Resolved resolve model_row resolve_model register_model voice_model",
}
_HOME = {name: module for module, names in _EXPORTS.items() for name in names.split()}
__all__ = list(_HOME)


def __getattr__(name: str) -> Any:
    module = _HOME.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
