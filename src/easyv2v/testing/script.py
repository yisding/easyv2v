"""What a scripted voice does, as data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class Trigger:
    kind: Literal["start", "caller", "note", "guide", "tell", "answer", "stop_order", "silence", "at"]
    contains: str = ""
    seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class Reaction:
    kind: Literal["say", "hand_off", "promise", "call", "obey", "ignore", "read_aloud", "claim", "keep_talking"]
    text: str = ""
    ms: int = 0
    args: Mapping[str, Any] = field(default_factory=dict)


class Rule:
    """Built by on_*(); chain what the voice does. Rules match top down; each fires once unless .always().
    A rule is plain data (trigger, reactions, repeat), so the scripted model AND the fake provider servers can run it."""
    trigger: Trigger
    reactions: tuple[Reaction, ...]
    repeat: bool
    def __init__(self, trigger: Trigger, reactions: tuple[Reaction, ...] = (), repeat: bool = False) -> None:
        self.trigger = trigger
        self.reactions = reactions
        self.repeat = repeat

    def says(self, text: str, *, after_ms: int = 800, transcript: bool = True) -> Rule:
        # adds Reaction("say", text, after_ms, {"transcript": transcript})
        raise NotImplementedError("WP5")

    def hands_off(self, *, after_ms: int = 400, ack: str | None = "Let me check that.") -> Rule:
        # adds Reaction("hand_off", ack or "", after_ms); an empty text is a hand-off with no spoken acknowledgement
        raise NotImplementedError("WP5")

    def promises(self, text: str = "Sure, let me check that.") -> Rule:
        # says so, and never hands off: adds Reaction("promise", text)
        raise NotImplementedError("WP5")

    def calls(self, tool: str, **arguments: Any) -> Rule:
        # Gemini-shaped voices: adds Reaction("call", tool, 0, arguments)
        raise NotImplementedError("WP5")

    def obeys(self, *, after_ms: int = 400) -> Rule:
        # speaks the directive's own text, with our wrapper stripped: adds Reaction("obey", "", after_ms)
        raise NotImplementedError("WP5")

    def ignores(self) -> Rule:
        # acks, then carries on: the disobedient model. Adds Reaction("ignore")
        raise NotImplementedError("WP5")

    def reads_aloud(self) -> Rule:
        # speaks a note it was given: adds Reaction("read_aloud")
        raise NotImplementedError("WP5")

    def claims(self, text: str) -> Rule:
        # "I've cancelled it." with no call behind it: adds Reaction("claim", text)
        raise NotImplementedError("WP5")

    def keeps_talking(self, ms: int, *, pause_ms: int = 0) -> Rule:
        # slow to yield; pause_ms: a breath pause in the middle. Adds Reaction("keep_talking", "", ms, {"pause_ms": pause_ms})
        raise NotImplementedError("WP5")

    def always(self) -> Rule:
        # repeat=True
        raise NotImplementedError("WP5")


# Each on_*() and at() returns Rule(Trigger(kind)) with the kind of its name: "start", "caller", "note", "guide", "tell",
# "answer", "stop_order", "silence", "at". `contains` and `seconds` go into the fields of the same name.

def on_start() -> Rule:
    raise NotImplementedError("WP5")


def on_caller(contains: str = "") -> Rule:
    raise NotImplementedError("WP5")


def on_note(contains: str = "") -> Rule:
    raise NotImplementedError("WP5")


def on_guide(contains: str = "") -> Rule:
    raise NotImplementedError("WP5")


def on_tell(contains: str = "") -> Rule:
    raise NotImplementedError("WP5")


def on_answer(contains: str = "") -> Rule:
    raise NotImplementedError("WP5")


def on_stop_order() -> Rule:
    raise NotImplementedError("WP5")


def on_silence(seconds: float) -> Rule:
    raise NotImplementedError("WP5")


def at(seconds: float) -> Rule:
    raise NotImplementedError("WP5")


Quirk = Literal["note_at_turn_end_suppresses_handoff", "quiet_line_note_is_spoken", "unprompted_commentary_is_silent",
                "answer_while_caller_talks_is_lost", "rule_cuts_speech", "append_cancels_auto_ack", "yields_slowly",
                "context_update_ignored", "prefixed_tool_names", "claims_without_calling", "delegates_every_turn"]


FaultName = Literal["slow_start", "start_error", "never_ack", "late_ack", "ack_after_onset", "reject_op",
                    "reject_bound_answer", "drop_link", "drop_after_write", "expire", "compact", "mute_transcript",
                    "late_transcript", "drop_output_while_caller_speaks", "garble", "skip_handoff", "late_handoff",
                    "empty_handoff", "duplicate_work", "second_handoff_same_words", "swallow_answer", "ignore_status",
                    "late_interrupted", "never_yield", "ignore_stop", "withdraw_work", "no_reply", "go_away",
                    "speak_before_switch", "reorder_text"]


@dataclass(frozen=True, slots=True)
class Fault:
    name: FaultName
    at_s: float | None = None          # None: applies to the nth matching occurrence instead
    nth: int = 1
    ms: int = 0
