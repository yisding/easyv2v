"""The single synchronous owner of session state."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.session.ports import Input


class Core:
    """Handles one Input at a time, to completion. All session state changes here, on the event loop's thread."""
    def post(self, item: Input) -> None:
        # append; drain unless already draining
        raise NotImplementedError("WP4")
