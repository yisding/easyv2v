"""Directors and monitors: code that watches a call and steers it."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from easyv2v.steering.directives import Directive, Guide, Note, Tell
from easyv2v.view import ConversationView

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.profiles import BridgePolicy, Profile
    from easyv2v.session.ports import Runtime


@dataclass(frozen=True, slots=True)
class GoToStage:
    name: str; reason: str = ""


@dataclass(frozen=True, slots=True)
class StopWork:                                   # the only action that cancels agent work
    reason: str = ""


@dataclass(frozen=True, slots=True)
class EndCall:
    reason: str = ""; after: Clip | str | None = None


Action = Directive | GoToStage | StopWork | EndCall


class Director(Protocol):
    """Off the audio path. Returning None is the normal answer."""
    async def review(self, view: ConversationView) -> Action | Sequence[Action] | None: ...


DirectorFn = Callable[[ConversationView], Action | Sequence[Action] | None | Awaitable[Action | Sequence[Action] | None]]
DirectorLike = Director | DirectorFn              # anything accepted as a director: an object with review(), or a function


@dataclass(frozen=True, slots=True, kw_only=True)
class DirectorPolicy:
    on: frozenset[str] = frozenset({"caller_turn"})     # subset of {"caller_turn", "assistant_turn", "tool", "stage"}
    settle_ms: int = 600                          # after the caller STOPS (utterance end), whatever the voice is doing
    min_interval_s: float = 2.0
    timeout_s: float = 6.0
    max_in_force: int = 4                         # more live guides from this director than this are refused (E408)
    spoken_every_s: float = 8.0                   # at most one spoken action per this interval
    may: tuple[type, ...] = (Note, Guide, Tell, GoToStage)     # allowed action types; a hard allow-list


def agent_director(agent: object, brief: str, *, policy: DirectorPolicy = DirectorPolicy()) -> Director:
    # a director may carry an optional `policy: DirectorPolicy` attribute; functions and plain objects get the default
    raise NotImplementedError("WP2")


@dataclass(frozen=True, slots=True)
class StopHeard:
    """Internal result of the stop-phrase reflex: the Core silences the output and tells the bridge (6.6 step 6)."""
    text: str


@dataclass(frozen=True, slots=True)
class Speech:
    """What a monitor sees: one side's current utterance so far."""
    text: str                                     # everything generated in this utterance so far
    new: str                                      # the fragment that just arrived
    heard: str                                    # what the caller has heard of it so far
    segment: int
    final: bool                                   # the last check of an utterance always has final=True
    lead_ms: int                                  # audio received but not yet played: time left to stop it
    stage: str | None


@dataclass(frozen=True, slots=True)
class Block:
    reason: str = ""
    then: Directive | None = None                 # usually Correct(...) or Say(clip)
    block_writes: bool = True                     # deny writes until the correction is terminal (10 s cap)


MonitorResult = Block | Action | Sequence[Action] | None


@dataclass(frozen=True, slots=True)
class Monitor:
    check: Callable[[Speech], MonitorResult | Awaitable[MonitorResult]]
    _: KW_ONLY
    name: str = ""
    hears: Literal["voice", "caller"] = "voice"   # "caller": a local reflex on partial transcripts
    mode: Literal["observe", "hold"] = "observe"
    arm_if: Callable[[ConversationView], bool] | None = None     # hold mode: when to pay for it
    stages: tuple[str, ...] | None = None
    timeout_ms: int = 800
    on_timeout: Literal["play", "drop"] | None = None   # hold mode, transcript or check too late. None = Profile.hold_timeout


class Oversight:
    """Runs directors and monitors. Owns no audio. Everything it decides comes back as Actions for the Core."""
    def __init__(self, directors: Sequence[DirectorLike], monitors: Sequence[Monitor], profile: Profile,
                 policy: BridgePolicy, row: ModelRow, language: str, runtime: Runtime) -> None:
        raise NotImplementedError("WP2")

    def on_voice_text(self, speech: Speech, view: ConversationView, now: float) -> tuple[Block | Action, ...]:
        raise NotImplementedError("WP2")

    def on_caller_partial(self, speech: Speech, view: ConversationView, now: float) -> tuple[Block | Action | StopHeard, ...]:
        raise NotImplementedError("WP2")

    def on_trigger(self, trigger: str, view: ConversationView, now: float) -> None:
        # arms each director's settle timer
        raise NotImplementedError("WP2")

    def on_timer(self, name: str, view: ConversationView, now: float) -> None:
        # "oversight:<director>": start the review
        raise NotImplementedError("WP2")

    def on_review(self, director: str, based_on: int, stage_rev: int, result: object, view: ConversationView,
                  now: float) -> tuple[Action, ...]:
        # applies the staleness rules
        raise NotImplementedError("WP2")

    def on_verdict(self, monitor: str, segment: int, result: object, now: float) -> tuple[Block | Action, ...]:
        raise NotImplementedError("WP2")

    def hold_wanted(self, view: ConversationView) -> bool:
        # any hold-mode monitor armed?
        raise NotImplementedError("WP2")

    def tripped(self, monitor: str, now: float) -> None:
        # arms that monitor for two utterances
        raise NotImplementedError("WP2")
