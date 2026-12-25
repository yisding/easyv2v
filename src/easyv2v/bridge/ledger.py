"""The task ledger. Pure."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from easyv2v.types import ActionRecord, TaskRecord, TaskStatus, Told


class TaskLedger:
    """Pure and synchronous. No I/O, no clock reads. The bridge and the gateway are its only writers."""
    def __init__(self, conversation_id: str) -> None:
        raise NotImplementedError("WP3")

    def open(self, request: str, *, origin: str, provider_id: str | None, stage_rev: int,
             parent: str | None = None) -> TaskRecord:
        raise NotImplementedError("WP3")

    def attach(self, task_id: str, provider_id: str) -> TaskRecord:
        # adopt a late or repeated hand-off
        raise NotImplementedError("WP3")

    def revise(self, task_id: str, request: str, *, provider_id: str | None = None) -> TaskRecord:
        # revision + 1
        raise NotImplementedError("WP3")

    def is_current(self, task_id: str, revision: int) -> bool:
        # asked before every append and every write
        raise NotImplementedError("WP3")

    def set_status(self, task_id: str, status: TaskStatus, *, answer: str | None = None,
                   asking: str | None = None) -> TaskRecord:
        raise NotImplementedError("WP3")

    def upsert_action(self, task_id: str, action: ActionRecord) -> None:
        raise NotImplementedError("WP3")

    def replay(self, task_id: str, key: str) -> ActionRecord | None:
        # a finished action with this key
        raise NotImplementedError("WP3")

    def write_admitted(self, task_id: str) -> bool:
        # the point of no return for restarts
        raise NotImplementedError("WP3")

    def write_in_flight(self, task_id: str) -> bool:
        # a write is running: "stopped" may not be said yet
        raise NotImplementedError("WP3")

    def key_namespace(self, task_id: str) -> str:
        # the root task's id: follow-ups share their parent's
        raise NotImplementedError("WP3")

    def set_told(self, task_id: str, told: Told, *, offered: bool = False) -> TaskRecord:
        raise NotImplementedError("WP3")

    def mark_answered(self, provider_id: str, how: Literal["answered", "joined", "withdrawn"] = "answered") -> bool:
        # False if that id was already closed. Exactly one close per provider id, whichever kind
        raise NotImplementedError("WP3")

    def unanswered(self) -> tuple[str, ...]:
        # provider ids still owed an answer
        raise NotImplementedError("WP3")

    def get(self, task_id: str) -> TaskRecord:
        raise NotImplementedError("WP3")

    @property
    def active(self) -> TaskRecord | None:
        # the one task not in a terminal status
        raise NotImplementedError("WP3")

    @property
    def queued(self) -> tuple[TaskRecord, ...]:
        # follow-ups waiting for the active one
        raise NotImplementedError("WP3")

    @property
    def all(self) -> tuple[TaskRecord, ...]:
        raise NotImplementedError("WP3")
