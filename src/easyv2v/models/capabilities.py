"""The two halves of a model row: what the wire allows, and how the model behaves."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

from easyv2v.audio.formats import AudioFormat
from easyv2v.errors import error
from easyv2v.text import did_you_mean
from easyv2v.types import Strength

if TYPE_CHECKING:
    from easyv2v.types import Floor, Grade


@dataclass(frozen=True, slots=True)
class Channel:
    """One thing the app can ask a connection for: what the WIRE allows."""
    strength: Strength
    acked: bool = False                                                # does success produce an event?
    max_tokens: int | None = None
    carrier: Literal["any_time", "open_call", "setup_only"] = "any_time"
    cuts_speech: Literal["no", "possible", "yes"] = "no"
    basis: Literal["documented", "conflicting", "inferred"] = "documented"


NO = Channel(Strength.UNSUPPORTED)


class OutputTiming(StrEnum):
    REALTIME = "realtime"  # continuous, silence included, arrives as it should be heard     (GPT-Live)
    AHEAD = "ahead"        # continuous, silence included, arrives up to 3 s early            (gemini-live-duplex-1)
    BURST = "burst"        # speech only, faster than real time, grouped in generations       (gemini-live-1, turn-based)


@dataclass(frozen=True, slots=True, kw_only=True)
class Capabilities:
    """Computed from the RESOLVED setup (provider + model + surface + thinking level), never from a name pattern."""
    provider: str                                  # "openai", "azure-openai", "gemini", "scripted"
    model: str
    surface: str                                   # "live-ws", "bidi", "live-interactions", "scripted"
    duplex: Literal["full", "turns"]
    # what code above the adapter may branch on instead of a name (import rule 2)
    prompt_family: Literal["openai-live", "gemini-bidi", "gemini-duplex", "generic"] = "generic"
    speech_text: Literal["raw", "wrapped"] = "wrapped"     # raw: the speech channel takes content as is (GPT-Live commentary).
                                                           # wrapped: requests share the caller's role and need tag + wrapper
    text_order: Literal["ordered", "unordered"] = "ordered"   # unordered: separate wire messages may be reordered (Bidi)
    # text into the voice model
    append_rule: Channel = NO
    append_fact: Channel = NO
    request_speech: Channel = NO
    replace_instructions: Channel = NO
    replace_tools: Channel = NO
    # stopping and forgetting
    cancel_generation: Channel = NO
    truncate_history: Channel = NO
    manual_turns: Channel = NO
    # work
    work: Literal["delegation", "function_call", "none"] = "none"     # how a hand-off arrives
    work_has_text: bool = False                    # GPT-Live: False. We rebuild the request
    voice_tools: bool = False                      # the voice model can itself call declared functions
    blocking_tools: bool = False                   # declared functions may be BLOCKING at the resolved thinking level
    tool_withdrawal: bool = False                  # WorkWithdrawn can arrive
    note_cancels_auto_ack: bool = False            # GPT-Live: thinking/commentary cancel ALL pending acknowledgements
    append_limit_tokens: int | None = None
    ack_delay_range_ms: tuple[int, int] | None = None
    # audio and observation
    output_timing: OutputTiming = OutputTiming.REALTIME
    provider_segments: bool = False                # the adapter reports generation boundaries
    silence_floor: float = 0.001                   # linear RMS; energy above it is speech
    reports_interruption: bool = False
    reports_idle: bool = False                     # ModelIdle events arrive
    transcript_times: bool = False
    transcript_complete: bool = False              # False: audio without transcript is known to occur
    # lifecycle
    continuous_input: bool = True
    idle_timeout_s: float | None = None            # the server closes after this long without input
    seed_roles: frozenset[str] = frozenset()       # subset of {"caller", "assistant", "app"}
    seed_form: Literal["turns", "note"] = "turns"  # note: history goes into the instructions plus ONE labelled user turn
    seed_max_messages: int | None = None
    seed_max_tokens: int | None = None
    instructions_max_tokens: int | None = None
    resume: Literal["none", "handle", "same_id"] = "none"
    make_before_break: bool = False                # two sessions may overlap during a planned rollover
    input_formats: tuple[AudioFormat, ...] = (AudioFormat(),)       # preference order
    output_formats: tuple[AudioFormat, ...] = (AudioFormat(),)
    one_format: bool = False                       # the same format must be used in both directions (GPT-Live)


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class Setting(Generic[T]):
    """One empirical value. `grade` reaches the caller through Plan.basis and Plan.probe."""
    value: T
    grade: Grade
    source: str                                    # pattern id or wire report, e.g. "N01 (gpt-live-1.1 only)"
    probe: str | None = None                       # the live probe OF THIS PROVIDER that would settle it, e.g. "openai:D"


@dataclass(frozen=True, slots=True)
class Slot:
    """When one kind of message may leave (6.4). Plain data, per model."""
    send_in: frozenset[Floor]
    cap_s: float | None                            # longest wait in floors that are in neither set; None = no cap
    at_cap: Literal["send", "expire"] = "send"     # send: goes anyway, marked forced
    hold_in: frozenset[Floor] = frozenset()        # floors where it waits without limit and rides with the next send


ByPatience = Mapping[str, Any]                     # keys "brisk", "normal", "patient"; a missing key falls back to "normal"


@dataclass(frozen=True, slots=True, kw_only=True)
class Behaviour:
    # delivery timing (6.4)
    note_slot: Setting[Slot | None]                # None = this model takes no such text
    guide_slot: Setting[Slot | None]
    tell_slot: Setting[Slot | None]
    say_slot: Setting[Slot]                        # a guaranteed clip: at its cap it takes the floor
    result_slot: Setting[Slot | None]              # an answer bound to an open provider id
    unbound_answer_slot: Setting[Slot | None]      # an answer with no open id: must be offered, so it never expires
    ack_window_s: Setting[float]                   # protect the model's own "let me check" from our appends
    speech_owed_s: Setting[float]                  # after asking for speech, nothing else that causes or cuts speech leaves
    speech_after_replace_s: Setting[float]         # after ReplaceInstructions, speech requests wait for ModelIdle or this long
    # channel map
    greeting_via: Setting[Literal["speech", "rule", "setup"]]
    unprompted_via: Setting[Literal["speech", "rule", "none"]]     # a spoken line that answers no hand-off, trusted text
    untrusted_unprompted_via: Setting[Literal["speech", "fact_then_rule", "none"]]   # the same, for agent or tool text
    correction_via: Setting[Literal["speech", "rule", "none"]]     # the fix after a stop order
    stage_via: Setting[Literal["rule", "replace", "fact", "none"]]
    rule_cuts_speech: Setting[bool]
    # bridge
    settle_ms: Setting[ByPatience]                 # longest wait for trailing caller words after a hand-off
    settle_quiet_ms: Setting[int]                  # caller text quiet this long ends the settle early
    empty_handoff_s: Setting[float]                # a hand-off with no words at all after this is NOISE
    recover_handoffs: Setting[bool]
    reply_grace_s: Setting[float]                  # caller quiet this long = "caller settled" (voice state ignored)
    handoff_grace_s: Setting[float]                # caller quiet this long, and both sides 500 ms = "exchange settled"
    reoffer_unheard: Setting[bool]
    spoken_window_s: Setting[float]                # no speech this long after a spoken append: not spoken
    update_after_s: Setting[float]                 # nobody audible this long in an open task: the spoken "still working"
    work_from_transcript: Setting[bool]            # duplex: do not wait for a function call
    allow_writes: Setting[bool]
    inline_answer_s: Setting[float | None]         # answer a provider call inside this, else send a receipt
    join_results_ms: Setting[int]                  # wait this long after a call for a sibling call in another frame
    repair_tool_names: Setting[bool]
    # turn-taking and playback
    ack_delay_ms: Setting[int | None]              # None = do not send the field
    eagerness: Setting[ByPatience | None]
    end_silence_ms: Setting[ByPatience | None]
    thinking_level: Setting[str | None]            # None = leave unset
    duplex_style: Setting[tuple[str, str] | None]  # (backchannel, interruption) frequency strings for the duplex prompt
    vad_prefix_ms: Setting[int | None]
    vad_sensitivity: Setting[tuple[str, str] | None]     # (start, end)
    barge_in: Setting[Literal["duck_then_flush", "flush_on_server", "duck_only", "cut_and_truncate"]]
    barge_confirm_ms: Setting[int]                 # sustained caller speech that turns a duck into a cut
    barge_dismiss_ms: Setting[int]                 # no caller words this long after the sound ended: it was noise, resume
    yield_cap_s: Setting[float]                    # after a cut, how long a model that never pauses stays fenced
    caller_text_quiet_ms: Setting[int]             # no caller transcript this long = the caller stopped (transports with no VAD)
    segment_gap_ms: Setting[int]                   # received silence that ends a segment (rows without provider segments)
    resume_dip_ms: Setting[int]                    # the dip the resume rule waits for
    reserve_ms: Setting[int]                       # playback reserve at each speech onset
    reserve_step_ms: Setting[int]                  # added per underrun
    reserve_max_ms: Setting[int]
    # evidence
    transcript_tail_s: Setting[float]              # an evidence window stays open this long after the utterance
    note_spoke_window_s: Setting[float]            # speech this soon after a note on a quiet line counts as "spoke"
    # health
    untranscribed_alarm_s: Setting[float]
    on_untranscribed: Setting[Literal["report", "close_gate", "rebase"]]
    stuck_ack_s: Setting[float | None]             # an acked channel that stays silent this long: ModelStuck
    runaway_after_s: Setting[float]                # still talking this long after a stop order we sent
    no_reply_s: Setting[float | None]              # no output this long after a real caller turn: nudge, then rebase
    greeting_deadline_s: Setting[float]

    def with_(self, **values: Any) -> Behaviour:
        """A copy with user overrides, recorded with grade "override"; a typo is E107."""
        known = [f.name for f in fields(self)]
        for name in values:
            if name not in known:
                near = did_you_mean(name, known)
                raise error("E107", name=name, message=f"behaviour key {name!r} does not exist",
                            fix=f"use {near!r}" if near else f"use one of {', '.join(known)}")
        return replace(self, **{name: Setting(value, "override", "override") for name, value in values.items()})


@dataclass(frozen=True, slots=True)
class ModelRow:
    capabilities: Capabilities
    behaviour: Behaviour
    known: bool = True                             # False: unknown name; the family row is used and W101 is printed once
