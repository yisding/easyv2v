"""One port for the page, health, TwiML and the WebSockets."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from easyv2v.transports.protocol import Transport

OnCall = Callable[["Transport"], Awaitable[object]]     # runs one call on its transport; the call is over when it returns


async def serve(mode: Literal["browser", "twilio"], on_call: OnCall, *, host: str = "127.0.0.1", port: int = 8765,
                token: str | None = None, max_calls: int = 10, **transport_options: Any) -> None:
    # serves until cancelled: builds one transport per accepted call and awaits on_call(transport).
    # E204 for a non-loopback host without a token; calls beyond max_calls are refused
    raise NotImplementedError("WP1")
