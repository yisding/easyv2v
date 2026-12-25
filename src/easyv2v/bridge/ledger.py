"""The task ledger. Pure."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

from easyv2v.types import ActionRecord, TaskRecord, TaskStatus, Told

_ENDED = frozenset({TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.STOPPED, TaskStatus.NOISE})
_FINISHED = frozenset({"ok", "failed", "unknown"})
_ADMITTED = _FINISHED | {"running"}


class TaskLedger:
    """Pure and synchronous. No I/O, no clock reads. The bridge and the gateway are its only writers."""
    def __init__(self, conversation_id: str) -> None:
        self.conversation_id = conversation_id
        self._tasks: dict[str, TaskRecord] = {}            # in the order they were opened
        self._ids: dict[str, str] = {}                     # provider id -> "open", or how it was closed

    def open(self, request: str, *, origin: str, provider_id: str | None, stage_rev: int,
             parent: str | None = None) -> TaskRecord:
        """A new task, SETTLING. While another task is active the new one is queued behind it."""
        if parent is not None:
            self.get(parent)                               # a follow-up needs an existing parent
        task: Any = {"id": f"t{len(self._tasks) + 1}", "origin": origin}
        record = TaskRecord(**task, revision=1, status=TaskStatus.SETTLING, told=Told.NOTHING, provider_ids=(),
                            request=request, stage_rev=stage_rev, parent=parent)
        self._tasks[record.id] = record
        return record if provider_id is None else self.attach(record.id, provider_id)

    def attach(self, task_id: str, provider_id: str) -> TaskRecord:
        """Make a provider id mean this task. An id means one task at a time, and a closed id stays closed."""
        record = self.get(task_id)
        for other in self.all:
            if other.id != task_id and provider_id in other.provider_ids:
                self._change(other.id, provider_ids=tuple(id for id in other.provider_ids if id != provider_id))
        self._ids.setdefault(provider_id, "open")
        if provider_id in record.provider_ids:
            return record
        return self._change(task_id, provider_ids=(*record.provider_ids, provider_id))

    def revise(self, task_id: str, request: str, *, provider_id: str | None = None) -> TaskRecord:
        """revision + 1 with a new request text. The old answer, its offers and an open question belong to the old
        revision. A task that had ended, but whose answer was still held, is open again."""
        record = self.get(task_id)
        status = {TaskStatus.ASKING: TaskStatus.RUNNING}.get(record.status, record.status)
        record = self._change(task_id, revision=record.revision + 1, request=request, answer=None, asking=None, offers=0,
                              status=TaskStatus.SETTLING if status in _ENDED else status)
        return record if provider_id is None else self.attach(task_id, provider_id)

    def set_request(self, task_id: str, request: str) -> TaskRecord:
        """The words of the same revision, when more of them arrived before its run started."""
        return self._change(task_id, request=request)

    def _at_stage(self, task_id: str, stage_rev: int) -> TaskRecord:
        """The stage its newest run was told about: a change after that may make the answer out of place."""
        return self._change(task_id, stage_rev=stage_rev)

    def is_current(self, task_id: str, revision: int) -> bool:
        """Asked before every append and every write."""
        return task_id in self._tasks and self._tasks[task_id].revision == revision

    def set_status(self, task_id: str, status: TaskStatus, *, answer: str | None = None,
                   asking: str | None = None) -> TaskRecord:
        """The first end wins: a task that has ended keeps its status until it is revised."""
        record = self.get(task_id)
        if record.status in _ENDED:
            return record
        return self._change(task_id, status=status, answer=record.answer if answer is None else answer,
                            asking=asking if status is TaskStatus.ASKING else None)

    def upsert_action(self, task_id: str, action: ActionRecord) -> None:
        """One record per call: the same call id, key and revision. Frameworks may use a call id again in a later run."""
        def same(other: ActionRecord) -> bool:
            return (other.call_id, other.key, other.revision) == (action.call_id, action.key, action.revision)

        actions = self.get(task_id).actions
        if any(same(other) for other in actions):
            actions = tuple(action if same(other) else other for other in actions)
        else:
            actions = (*actions, action)
        self._change(task_id, actions=actions)

    def replay(self, task_id: str, key: str) -> ActionRecord | None:
        """The newest finished action with this key, in this task or one that shares its namespace. Finished is ok, failed
        or unknown: the last two also mean that the tool was started."""
        root = self.key_namespace(task_id)
        return next((action for record in reversed(self.all) if self.key_namespace(record.id) == root
                     for action in reversed(record.actions) if action.key == key and action.status in _FINISHED), None)

    def write_admitted(self, task_id: str) -> bool:
        """The point of no return for restarts."""
        return any(action.effect != "read" and action.status in _ADMITTED for action in self.get(task_id).actions)

    def write_in_flight(self, task_id: str) -> bool:
        """A write is running: "stopped" may not be said yet."""
        return any(action.effect != "read" and action.status == "running" for action in self.get(task_id).actions)

    def key_namespace(self, task_id: str) -> str:
        """The root task's id: follow-ups share their parent's."""
        record = self.get(task_id)
        while record.parent is not None:
            record = self.get(record.parent)
        return record.id

    def set_told(self, task_id: str, told: Told, *, offered: bool = False) -> TaskRecord:
        return self._change(task_id, told=told, offers=self.get(task_id).offers + offered)

    def mark_answered(self, provider_id: str, how: Literal["answered", "joined", "withdrawn"] = "answered") -> bool:
        """False if that id was already closed. An id no task was opened for can be closed too, also once."""
        if self._ids.get(provider_id, "open") != "open":
            return False
        self._ids[provider_id] = how
        return True

    def unanswered(self) -> tuple[str, ...]:
        """Provider ids still owed an answer, oldest first."""
        return tuple(id for id, state in self._ids.items() if state == "open")

    def get(self, task_id: str) -> TaskRecord:
        return self._tasks[task_id]

    @property
    def active(self) -> TaskRecord | None:
        """The one task not in a terminal status; with follow-ups waiting, the oldest."""
        return next(iter(self._open()), None)

    @property
    def queued(self) -> tuple[TaskRecord, ...]:
        """Follow-ups waiting for the active one."""
        return self._open()[1:]

    @property
    def all(self) -> tuple[TaskRecord, ...]:
        return tuple(self._tasks.values())

    def _open(self) -> tuple[TaskRecord, ...]:
        return tuple(record for record in self.all if record.status not in _ENDED)

    def _change(self, task_id: str, **changes: Any) -> TaskRecord:
        record = self._tasks[task_id] = replace(self.get(task_id), **changes)
        return record
