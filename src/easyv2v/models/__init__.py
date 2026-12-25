"""Voice models: the descriptors, the capability and behaviour table, and `Slot` for overriding it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from easyv2v._lazy import lazy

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
__getattr__, __dir__, _HOME = lazy(__name__, _EXPORTS)
__all__ = list(_HOME)
