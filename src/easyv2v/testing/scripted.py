"""`ScriptedVoiceModel`: a voice model for tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import ModelLink, ModelOp, SessionSetup, WireTap
    from easyv2v.testing.script import Fault, Quirk, Rule
    from easyv2v.types import Turn


class ScriptedVoiceModel:
    """Implements VoiceModel. A small reactive server on a virtual timeline, not a playlist."""
    def __init__(self, rules: Sequence[Rule] = (), *, like: str = "openai/gpt-live-1.2",
                 acts: Mapping[str, Any] | None = None,
                 quirks: Sequence[Quirk] | Literal["reported", "none"] = "reported",
                 obedience: float = 1.0, yield_ms: int = 1400, generation_ms: int = 800,
                 burst_x: float | None = None, ahead_ms: int | None = None,
                 faults: Sequence[Fault] = (), seed: int = 0, strict: bool = True) -> None:
        # generation_ms: delay from a request to speak to the first audio. burst_x: delivery speed of BURST rows
        # (None: the row's usual, about 5x). ahead_ms: how far ahead AHEAD rows deliver (None: about 2,500)
        raise NotImplementedError("WP5")

    @property
    def name(self) -> str:
        raise NotImplementedError("WP5")

    def row(self, *, thinking_level: str | None = None) -> ModelRow:
        raise NotImplementedError("WP5")

    def check(self, setup: SessionSetup) -> None:
        raise NotImplementedError("WP5")

    async def connect(self, setup: SessionSetup, *, tap: WireTap, conn: int) -> ModelLink:
        raise NotImplementedError("WP5")

    @property
    def ops(self) -> tuple[ModelOp, ...]:
        # everything the session asked of it, in order
        raise NotImplementedError("WP5")

    @property
    def truth(self) -> tuple[Turn, ...]:
        # ground truth: what it really generated
        raise NotImplementedError("WP5")

    def assert_done(self) -> None:
        # unused rules, unanswered hand-offs
        raise NotImplementedError("WP5")
