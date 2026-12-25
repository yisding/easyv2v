"""Keeps one provider connection up, and replaces it when needed."""

from __future__ import annotations


class LinkSupervisor:
    """Connects, retries and replaces the provider session."""
