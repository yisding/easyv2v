"""A scripted caller over the memory transport."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from easyv2v.transports.protocol import Echo, Precision, Transport

TransportFault = Literal["late_cleared", "stall_playhead", "old_epoch_report", "marks_burst"]


class Caller:
    """A scripted caller over the memory transport, with a virtual playout clock."""
    transport: Transport
    def __init__(self, *, precision: Precision = "device", network_ms: int = 0, phone: bool = False,
                 echo: Echo = "headset", transport_faults: Sequence[TransportFault] = ()) -> None:
        raise NotImplementedError("WP1")

    async def says(self, text: str, *, over: bool = False) -> None:
        # over=True: talk over the voice
        raise NotImplementedError("WP1")

    async def hums(self, text: str = "mm-hm") -> None:
        raise NotImplementedError("WP1")

    async def coughs(self, ms: int = 400) -> None:
        # voiced energy with no words
        raise NotImplementedError("WP1")

    async def hears(self, contains: str, *, timeout_s: float = 30.0) -> float:
        # loop time it was played
        raise NotImplementedError("WP1")

    async def quiet(self, *, for_s: float = 1.0) -> None:
        raise NotImplementedError("WP1")

    async def presses(self, key: str) -> None:
        raise NotImplementedError("WP1")

    @property
    def heard_text(self) -> str:
        # decoded from played audio, not from our ledger
        raise NotImplementedError("WP1")
