"""Assertions over a session, a rehearsal, a report or a journal."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.events import Event

Subject = Any


def assert_heard(subject: Subject, text: str, *, exact: bool = False) -> None:
    raise NotImplementedError("WP5")


def assert_not_heard(subject: Subject, text: str) -> None:
    # both use the journal's `played_words` record (ground truth from the memory transport) when it exists;
    # with a bare SessionReport or a journal without it they fall back to ledger turns and emit a UserWarning
    raise NotImplementedError("WP5")


def assert_receipt(subject: Subject, verb: str, state: str, *, count: int = 1) -> None:
    raise NotImplementedError("WP5")


def assert_event(subject: Subject, event: type[Event] | str, **fields: Any) -> None:
    # at least one such event
    raise NotImplementedError("WP5")


def assert_task(subject: Subject, task_id: str | None = None, *, origin: str | None = None,
                revision: int | None = None, status: str | None = None, told: str | None = None) -> None:
    raise NotImplementedError("WP5")


def assert_tool_denied(subject: Subject, name: str) -> None:
    raise NotImplementedError("WP5")


def assert_tool_ran(subject: Subject, name: str, *, times: int = 1) -> None:
    raise NotImplementedError("WP5")


def assert_wire(subject: Subject, types: Sequence[str], *, ordered: bool = True) -> None:
    # matches data["type"] (5.15)
    raise NotImplementedError("WP5")


def assert_steer_latency(subject: Subject, *, verb: str | None = None, within_ms: float | None = None,
                         p95_ms: float | None = None) -> None:
    # within_ms: every sample at or under it; fails with zero samples. p95_ms: needs 20 samples and says so otherwise
    raise NotImplementedError("WP5")


def assert_no_added_delay(subject: Subject) -> None:
    # fails if there were no turns to measure
    raise NotImplementedError("WP5")


def assert_every_handoff_answered(subject: Subject) -> None:
    raise NotImplementedError("WP5")


def assert_every_answer_told(subject: Subject) -> None:
    raise NotImplementedError("WP5")


def assert_longest_silence(subject: Subject, *, at_most_s: float, unexplained: bool = True) -> None:
    raise NotImplementedError("WP5")
