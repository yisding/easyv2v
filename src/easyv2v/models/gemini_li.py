"""gemini-live-duplex-1 over Live Interactions, with its pure wire functions."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import ModelLink, SessionSetup, WireTap
    from easyv2v.models.socket import Connector


class GeminiDuplex:
    """Implements VoiceModel over Live Interactions. The key comes from `api_key` or GEMINI_API_KEY."""
    def __init__(self, model: str = "gemini-live-duplex-1", *, api_key: str | None = None, base_url: str | None = None,
                 connector: Connector | None = None) -> None:
        raise NotImplementedError("WP7")

    @property
    def name(self) -> str:
        raise NotImplementedError("WP7")

    def row(self, *, thinking_level: str | None = None) -> ModelRow:
        raise NotImplementedError("WP7")

    def check(self, setup: SessionSetup) -> None:
        raise NotImplementedError("WP7")

    async def connect(self, setup: SessionSetup, *, tap: WireTap, conn: int) -> ModelLink:
        raise NotImplementedError("WP7")
