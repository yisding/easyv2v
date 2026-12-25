"""What a live probe is, and what it may use. A probe module lists its probes in a module-level tuple `PROBES`."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from easyv2v.session.session import Session


@dataclass(frozen=True, slots=True)
class ProbeResult:
    measured: Mapping[str, str]        # behaviour key -> the measured value, as text with its count ("19/20")
    verdict: Mapping[str, str]         # behaviour key -> "keep" | "change to ..." | "inconclusive"
    sessions: int
    notes: tuple[str, ...] = ()


class ProbeContext(Protocol):
    """What a probe may use. The runner (WP9) implements it; tests use FakeProbeContext from the support kit."""
    dry_run: bool
    limit: int | None                  # the most sessions the probe may open (--sessions); None: as many as it lists
    async def session(self, **session_options: Any) -> Session: ...        # a live session, or one over the provider's fake.
        # Not started: the probe enters it. Every option goes to Session; `model` may be a VoiceModel
    async def caller_audio(self, text: str) -> bytes: ...                  # cached spoken caller line, pcm16 at 24 kHz
    def spoken_within(self, session: Session, seconds: float) -> bool: ... # audio energy, not acks
    def log(self, line: str) -> None: ...


@dataclass(frozen=True, slots=True)
class Probe:
    id: str                            # "openai:D", "gem-2"
    question: str
    settles: tuple[str, ...]           # behaviour keys
    arms: tuple[str, ...]              # one line per arm, with its session count
    sessions: int
    est_usd: float
    run: Callable[[ProbeContext], Awaitable[ProbeResult]] = field(repr=False)
