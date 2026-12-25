"""Rebuilds the caller's request from our own transcript."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from easyv2v.brains.protocol import BrainTask
from easyv2v.prompts import text as wrap
from easyv2v.steering.directives import Note, StageNote
from easyv2v.text import promise_phrase
from easyv2v.types import Told

if TYPE_CHECKING:
    from easyv2v.profiles import BridgePolicy
    from easyv2v.steering.stages import StageMachine
    from easyv2v.types import ActionRecord, TaskRecord, Turn
    from easyv2v.view import ConversationView


@dataclass(frozen=True, slots=True)
class _Mark:
    """A place in the transcript: `count` turns, the last caller turn among them as far as `text`."""
    count: int = 0
    caller: int = -1                                       # index of that caller turn; -1: unknown
    text: str = ""


class RequestBuilder:
    """Two cursors, because they move at different moments: what the agent's thread remembers, and which caller words
    already belong to an earlier task."""
    def __init__(self, policy: BridgePolicy) -> None:
        self._policy = policy
        # Set by the session after construction. Without them: no guidance or allow-list in the task, and English.
        self.stages: StageMachine | None = None
        self.language = "en"
        self._ran = _Mark()                                # the agent's thread remembers everything up to here
        self._taken = _Mark()                              # caller words up to here belong to earlier tasks
        self._given = _Mark()                              # what the newest run was given
        self._seen = _Mark()                               # the same, and late fragments of those words
        self._first = True
        self._starts: dict[str, _Mark] = {}                # task -> where its request begins
        self._gave_up: set[str] = set()                    # unheard answers in the newest request
        self._reported: set[str] = set()                   # unheard answers the agent already knows about

    def build(self, record: TaskRecord, view: ConversationView, *, provider_request: str | None,
              optional: bool, replaces: str | None, already_done: Sequence[ActionRecord]) -> BrainTask:
        spoken = self._text(record, view)
        by_provider = not spoken and not record.request and bool(provider_request)
        self._gave_up = {task.id for task in view.tasks
                         if task.told is Told.GAVE_UP and task.answer and task.id != record.id} - self._reported
        stage = self.stages.current if self.stages is not None else None
        rules = [item.text for item in view.in_force if isinstance(item, StageNote)]
        addendum = self._policy.agent_addendum
        task = BrainTask(
            id=record.id, revision=record.revision, conversation_id=view.conversation_id, origin=record.origin,
            request=spoken or record.request or provider_request or "", provider_request=provider_request,
            request_from="provider" if by_provider else "transcript",
            new_turns=tuple(turn for _, turn in _after(view, self._ran)), transcript=view.turns,
            facts=self._facts(view), stage=view.stage, guidance=stage.guidance if stage else "".join(rules[-1:]),
            allowed_tools=stage.tool_names() if stage else None, already_done=tuple(already_done),
            replaces=replaces, optional=optional, deadline_s=self._policy.deadline_s, first=self._first,
            addendum=wrap.agent_addendum(self.language) if addendum == "" else addendum)
        self._given = self._seen = _mark(view)
        return task

    def mark_ran(self, turn_count: int) -> None:
        """A run finished and its thread remembers the first `turn_count` turns."""
        self._ran = self._given if self._given.count == turn_count else _Mark(turn_count)
        newest = self._seen if self._seen.count >= turn_count else self._ran
        if newest.count >= self._taken.count:
            self._taken = newest
        self._first = False
        self._reported |= self._gave_up

    def newer_than_last_run(self, view: ConversationView) -> bool:
        """Does our transcript hold caller words the agent has not seen?"""
        return any(turn.who == "caller" and turn.text.strip() for _, turn in _after(view, self._seen))

    def _start_over(self) -> None:
        """The next run gets a new thread, which remembers nothing."""
        self._ran, self._first = _Mark(), True

    def _take(self, view: ConversationView) -> None:
        """The words so far belong to a task that is settled or past changing: no later request repeats them."""
        self._taken = self._seen = _mark(view)

    def _late(self, view: ConversationView) -> None:
        """Late fragments of the words the newest run was given: context for the agent, never a request of their own."""
        self._seen = _mark(view)

    def _text(self, record: TaskRecord, view: ConversationView) -> str:
        """The caller's words for this task. A request from app code is what the app said, plus later caller words."""
        if record.origin == "app":
            return record.request
        start = self._starts.get(record.id)
        turns = _after(view, start or self._taken)
        kept = _caller_turns(turns, None if start else self.language)
        if kept and start is None:
            first = kept[0][0]
            self._starts[record.id] = self._taken if first < self._taken.count else _Mark(first)
        return " ... ".join(turn.text.strip() for _, turn in kept)

    def _facts(self, view: ConversationView) -> dict[str, str]:
        shared = getattr(view.facts, "shared", ())         # a plain mapping does not say: then nothing is
        facts = {name: str(value) for name, value in view.facts.items() if name in shared}
        facts |= {item.key: item.text for item in view.in_force if type(item) is Note and item.key}
        answers: Mapping[str, str | None] = {task.id: task.answer for task in view.tasks}
        return facts | {f"never heard by the caller (answer of task {id})": answers[id] or "" for id in sorted(self._gave_up)}


def _mark(view: ConversationView) -> _Mark:
    last = max((index for index, turn in enumerate(view.turns) if turn.who == "caller"), default=-1)
    return _Mark(len(view.turns), last, view.turns[last].text if last >= 0 else "")


def _after(view: ConversationView, mark: _Mark) -> list[tuple[int, Turn]]:
    """The turns after a mark, with their places. A caller turn that has grown since comes first, without its old part."""
    later = list(enumerate(view.turns))[mark.count:]
    if 0 <= mark.caller < min(mark.count, len(view.turns)):
        turn = view.turns[mark.caller]
        if turn.text.startswith(mark.text) and (rest := turn.text[len(mark.text):].strip()):
            later.insert(0, (mark.caller, replace(turn, text=rest)))
    return later


def _caller_turns(turns: Sequence[tuple[int, Turn]], stop_language: str | None) -> list[tuple[int, Turn]]:
    """The caller turns, back to the last thing the voice finished saying that was neither a question nor a promise: what
    came before was answered there. With no language, all of them (a revision keeps the whole request)."""
    kept: list[tuple[int, Turn]] = []
    for index, turn in reversed(turns):
        said = turn.text.strip()
        if turn.who == "caller":
            if said:
                kept.append((index, turn))
        elif (kept and stop_language is not None and turn.who == "assistant" and said and not turn.interrupted
              and not said.endswith(("?", "\uff1f", "\u061f")) and promise_phrase(said, stop_language) is None):
            break
    return kept[::-1]
