"""What the player and the uplink need from a transport."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat

Precision = Literal["device", "client", "mark", "clock"]
Echo = Literal["headset", "aec", "open"]


@dataclass(frozen=True, slots=True)
class Playhead:
    """`cursor` counts samples of this transport's output format played in playback epoch `epoch`.
    An epoch ends at every clear(); the next starts at cursor 0. Within an epoch the cursor never goes backwards."""
    cursor: int
    at: float
    precision: Precision
    epoch: int = 0
    confirmed: bool = True       # False: interpolated between reports. Progress only; never evidence that a clip ended


@dataclass(frozen=True, slots=True)
class TransportInfo:
    name: str
    input_formats: tuple[AudioFormat, ...]        # preference order
    output_formats: tuple[AudioFormat, ...]
    precision: Precision
    lead_ms: int                                  # most audio the player may place beyond the playhead
    echo: Echo                                    # headset: full duplex. aec: raised gate. open: half duplex
    phone: bool = False                           # turns on the idle policy and the hang-up backstop
    actions: frozenset[str] = frozenset()         # e.g. {"hangup", "dtmf"}
    caller_id: str | None = None


@dataclass(frozen=True, slots=True)
class CallerAudio:
    pcm: bytes = field(repr=False); at: float = 0.0


@dataclass(frozen=True, slots=True)
class Played:
    head: Playhead                                # progress report; also the late, more exact report after clear()


@dataclass(frozen=True, slots=True)
class KeyPressed:                                 # a phone digit, or a page / keyboard button ("interrupt")
    key: str


@dataclass(frozen=True, slots=True)
class TransportClosed:
    reason: Literal["caller_left", "error", "closed"]


TransportEvent = CallerAudio | Played | KeyPressed | TransportClosed


class Transport(Protocol):
    @property
    def info(self) -> TransportInfo: ...
    async def open(self, input_format: AudioFormat, output_format: AudioFormat) -> None: ...
    def events(self) -> AsyncIterator[TransportEvent]: ...
    def write(self, pcm: bytes, *, mark: str | None = None) -> int: ...   # synchronous; returns the cursor after this frame, in
                                                     # the current epoch. `mark`: ask for a confirmed report when it has played
    def playhead(self) -> Playhead: ...              # best current estimate, rounded down
    def clear(self) -> Playhead: ...                 # synchronous: drop unplayed audio; returns the FINAL head of the epoch it
                                                     # ended; the next write() is at cursor 0 of epoch + 1
    async def perform(self, action: str, **args: Any) -> None: ...
    async def close(self) -> None: ...               # also called after an open() that failed or was cancelled: safe then too
    # optional (not part of the Protocol): async def gone(self) -> TransportClosed: returns when the caller has left. It may be
    # awaited before open(); without it a hang-up is noticed only once the provider has connected
    # optional, test transports only (not part of the Protocol): def ground_truth(self) -> str | None
