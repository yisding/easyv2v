"""Directives in force and the desired state of the provider session."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from easyv2v.prompts.text import state_card
from easyv2v.steering.directives import Guide, Note, StageNote

if TYPE_CHECKING:
    from easyv2v.models.protocol import ToolDecl
    from easyv2v.steering.directives import Directive
    from easyv2v.types import TaskRecord, Turn


@dataclass(frozen=True, slots=True)
class DesiredState:
    """What the provider session SHOULD look like. The client owns it. Reconnect = make it so. Never a message replay."""
    persona: str
    briefing: str
    language: str | None                        # None: the prompt has no "Speak ..." line
    stage: str | None
    stage_rev: int
    guidance: str
    in_force: tuple[Directive, ...]             # live session- and stage-lifetime Notes and Guides, in order
    shared_facts: Mapping[str, str]
    tools: tuple[ToolDecl, ...]                 # what the current stage exposes to the voice model
    agent_can: tuple[str, ...]                  # one phrase per capability: from the agent's tools, or Session(agent_can=)
    delegate_when: tuple[str, ...]              # from tool `when` conditions and Session(delegate_when=)
    dont_delegate_when: tuple[str, ...]
    heard: tuple[Turn, ...]                     # the conversation as HEARD
    open_tasks: tuple[TaskRecord, ...]


_KEPT = (Note, Guide, StageNote)                             # exact types: progress, cards and retractions pass by
_NO_TAG = "0"


@dataclass(frozen=True, slots=True)
class _Entry:
    receipt_id: str
    directive: Directive


class DirectiveStore:
    """What was asserted and still holds: notes and guides that outlive their delivery, in the order they were issued."""
    def __init__(self) -> None:
        self._entries: list[_Entry] = []

    def add(self, directive: Directive, receipt_id: str) -> Directive | None:
        # returns the one it replaces by key
        """Once-lifetime items and the runtime's own notes are not kept. A stage note replaces the one before it."""
        if type(directive) not in _KEPT or directive.lifetime == "once":
            return None
        entry, old = _Entry(receipt_id, directive), self._same_key(directive)
        if old is None:
            self._entries.append(entry)
            return None
        self._entries[self._entries.index(old)] = entry
        return old.directive

    def end(self, receipt_id: str) -> Directive | None:
        # returns it if a retraction is due
        """The caller decides whether the text ever left: a held directive needs no retraction."""
        entry = next((entry for entry in self._entries if entry.receipt_id == receipt_id), None)
        if entry is None:
            return None
        self._entries.remove(entry)
        return None if isinstance(entry.directive, StageNote) else entry.directive

    def end_stage(self, stage_rev: int) -> tuple[Directive, ...]:
        """End everything of the stage that was left when `stage_rev` began. Returns what is due a retraction; the stage
        note is not, because the next one says that it replaces it."""
        ended = [entry.directive for entry in self._entries if entry.directive.lifetime == "stage"]
        self._entries = [entry for entry in self._entries if entry.directive.lifetime != "stage"]
        return tuple(directive for directive in ended if not isinstance(directive, StageNote))

    def unchanged(self, directive: Directive) -> bool:
        # keyed note with identical text
        old = self._same_key(directive) if type(directive) is Note and directive.key is not None else None
        return old is not None and isinstance(old.directive, Note) and isinstance(directive, Note) and (
            old.directive.text == directive.text)

    @property
    def in_force(self) -> tuple[Directive, ...]:
        """Without the stage note: DesiredState.guidance holds that text."""
        return tuple(entry.directive for entry in self._entries if not isinstance(entry.directive, StageNote))

    def holds(self, receipt_id: str) -> bool:
        """Is the directive of this receipt still in force? (ReceiptBook.in_force)"""
        return any(entry.receipt_id == receipt_id for entry in self._entries)

    def state_card(self, desired: DesiredState) -> str:
        """The card without its control tag: lower() puts the tag of the connection in front, and a composed prompt can
        carry the text as it is."""
        return state_card(_NO_TAG, desired).removeprefix(card_tag(_NO_TAG))

    def _same_key(self, directive: Directive) -> _Entry | None:
        if isinstance(directive, StageNote):
            return next((entry for entry in self._entries if isinstance(entry.directive, StageNote)), None)
        return next((entry for entry in self._entries if directive.key is not None
                     and type(entry.directive) is type(directive) and entry.directive.key == directive.key), None)


def card_tag(tag: str) -> str:
    """How the state_card wrapper of 5.10 begins."""
    return f"[app {tag} state] "
