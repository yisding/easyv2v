"""Finds the adapter for an agent object."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain


def detect(agent: object) -> Brain:
    # the ordered detection of 5.8; E104, E109
    raise NotImplementedError("WP3")


def stateless(agent: object, *, turns: int = 12) -> Brain:
    # in brains/detect.py: detect, then rebuild the adapter with
    # memory="window", window=turns
    raise NotImplementedError("WP3")
