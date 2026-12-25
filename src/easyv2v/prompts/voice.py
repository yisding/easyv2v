"""The voice prompt, composed per prompt family."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.steering.store import DesiredState
    from easyv2v.types import Turn


def compose(desired: DesiredState, row: ModelRow, *, tag: str, has_agent: bool, greeting: str | None,
            history: tuple[Turn, ...] = ()) -> str:
    # pure; the start-time instructions.
    # Chooses the template by row.capabilities.prompt_family. `history` is used only when seed_form == "note" (6.9)
    raise NotImplementedError("WP2")


PROMPT_VERSION: Mapping[str, str] = {
    "openai-live": "openai-live/1", "gemini-bidi": "gemini-bidi/1", "gemini-duplex": "gemini-duplex/1",
}
