"""Transports: how audio reaches the caller and comes back."""

from __future__ import annotations

from typing import TYPE_CHECKING

from easyv2v._lazy import lazy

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
__getattr__, __dir__, _HOME = lazy(__name__, _EXPORTS)
__all__ = list(_HOME)
