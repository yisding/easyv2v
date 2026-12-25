"""GPT-Live over its WebSocket."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import ModelLink, SessionSetup, WireTap
    from easyv2v.models.socket import Connector


class GPTLive:
    """Implements VoiceModel for GPT-Live. The key comes from `api_key` or OPENAI_API_KEY."""
    def __init__(self, model: str = "gpt-live-1.2", *, api_key: str | None = None, base_url: str | None = None,
                 connector: Connector | None = None) -> None:
        raise NotImplementedError("WP6")

    @property
    def name(self) -> str:
        raise NotImplementedError("WP6")

    def row(self, *, thinking_level: str | None = None) -> ModelRow:
        raise NotImplementedError("WP6")

    def check(self, setup: SessionSetup) -> None:
        raise NotImplementedError("WP6")

    async def connect(self, setup: SessionSetup, *, tap: WireTap, conn: int) -> ModelLink:
        raise NotImplementedError("WP6")
