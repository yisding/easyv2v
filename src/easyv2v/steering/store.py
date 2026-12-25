"""Directives in force and the desired state of the provider session."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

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


class DirectiveStore:
    def __init__(self) -> None:
        raise NotImplementedError("WP2")

    def add(self, directive: Directive, receipt_id: str) -> Directive | None:
        # returns the one it replaces by key
        raise NotImplementedError("WP2")

    def end(self, receipt_id: str) -> Directive | None:
        # returns it if a retraction is due
        raise NotImplementedError("WP2")

    def end_stage(self, stage_rev: int) -> tuple[Directive, ...]:
        raise NotImplementedError("WP2")

    def unchanged(self, directive: Directive) -> bool:
        # keyed note with identical text
        raise NotImplementedError("WP2")

    @property
    def in_force(self) -> tuple[Directive, ...]:
        raise NotImplementedError("WP2")

    def state_card(self, desired: DesiredState) -> str:
        raise NotImplementedError("WP2")
