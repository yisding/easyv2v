"""The user's dial and the policies that do not depend on the voice model."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Literal

from easyv2v.errors import error
from easyv2v.text import did_you_mean

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip

Patience = Literal["brisk", "normal", "patient"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Profile:
    """The user's dial. Per-model values live in Behaviour, not here."""
    name: str
    patience: Patience = "normal"
    recover_handoffs: bool = True
    reoffer_unheard: bool = True
    confirm_writes: Literal["irreversible", "all"] = "irreversible"
    hold: Literal["never", "when_armed", "always"] = "when_armed"
    hold_ms: int = 1100
    hold_timeout: Literal["play", "drop"] = "play"              # held audio whose transcript is too late
    on_untranscribed: Literal["report", "armed", "table"] = "armed"
        # report: event only. armed: event, plus the row's gate action for two utterances after an interrupted
        # checked reading. table: always the action in the behaviour row
    on_false_claim: Literal["report", "correct"] = "report"
    on_runaway: Literal["reopen", "rebase"] = "reopen"
    def with_(self, **changes: Any) -> Profile:
        """A copy with some fields changed; a typo is E107."""
        known = [f.name for f in fields(self)]
        for name in changes:
            if name not in known:
                near = did_you_mean(name, known)
                raise error("E107", name=name, message=f"profile field {name!r} does not exist",
                            fix=f"use {near!r}" if near else f"use one of {', '.join(known)}")
        return replace(self, **changes)


FAST = Profile(name="fast", patience="brisk", hold="never", hold_ms=0, on_untranscribed="report")
BALANCED = Profile(name="balanced")
STRICT = Profile(name="strict", confirm_writes="all", hold="always", hold_timeout="drop", on_untranscribed="table",
                 on_false_claim="correct", on_runaway="rebase")


@dataclass(frozen=True, slots=True, kw_only=True)
class BridgePolicy:
    """How the voice and the agent are joined. Design values that do NOT depend on the voice model (those that do are
    behaviour keys, 5.3). Most apps never touch this."""
    new_speech: Literal["revise", "queue"] = "revise"
    write_quiet_ms: int = 700                     # commit guard: the caller must have been quiet this long
    write_settle_s: float = 3.0                   # commit guard: longest wait
    stop_settle_ms: int = 400                     # after a stop phrase: no more caller words this long = it was a stop
    repeat_update_s: float = 20.0                 # first repeat of the spoken update; then doubling
    max_updates: int | None = None                # None: until the deadline
    silence_cap_s: float = 12.0                   # nobody audible this long in an open task: the waiting clip, if any
    waiting_clip: Clip | None = None              # our own audio for that moment; None: speaker= is used if configured
    waiting_text: str = "One moment, I am still working on that."    # what speaker= synthesises
    progress_every_s: float = 3.0                 # silent progress coalescing
    deadline_s: float = 60.0                      # paused while the task is ASKING
    expire_after_turns: int = 3                   # caller turns before an unheard answer is given up
    max_answer_tokens: int = 400                  # the whole wrapped answer
    question_timeout_s: float = 20.0
    stop_phrases: tuple[str, ...] | None = None   # None = the built-in list for `language`
    agent_addendum: str | None = ""               # "" = built-in text; None = none

    def __post_init__(self) -> None:
        if self.new_speech not in ("revise", "queue"):
            raise error("E101", message=f"BridgePolicy(new_speech={self.new_speech!r}) is not known",
                        fix="use 'revise' or 'queue'")


@dataclass(frozen=True, slots=True, kw_only=True)
class IdlePolicy:
    after_s: float = 8.0
    max_prompts: int = 2
    then: Literal["end_call", "nothing"] = "end_call"
    goodbye: Clip | str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Limits:
    call_s: float = 3600.0
    idle_close_s: float | None = 120.0            # open time is billed even when nobody talks
