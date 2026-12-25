"""Transports: how audio reaches the caller and comes back."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.transports.browser import BrowserTransport as BrowserTransport
    from easyv2v.transports.local import LocalTransport as LocalTransport
    from easyv2v.transports.memory import MemoryTransport as MemoryTransport
    from easyv2v.transports.twilio import TwilioTransport as TwilioTransport

# module -> the names it provides; nothing is imported before one of them is used
_EXPORTS: dict[str, str] = {
    "easyv2v.transports.local": "LocalTransport",
    "easyv2v.transports.browser": "BrowserTransport",
    "easyv2v.transports.twilio": "TwilioTransport",
    "easyv2v.transports.memory": "MemoryTransport",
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
