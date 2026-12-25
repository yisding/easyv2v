"""The one capability and behaviour table, and the only module that knows model names."""

from __future__ import annotations

import importlib
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Literal

from easyv2v.audio.formats import AudioFormat
from easyv2v.audio.resample import can_convert
from easyv2v.errors import error
from easyv2v.models.capabilities import Behaviour, Capabilities, Channel, ModelRow, OutputTiming, Setting, Slot
from easyv2v.models.protocol import SessionSetup
from easyv2v.text import did_you_mean
from easyv2v.types import Floor, Strength

if TYPE_CHECKING:
    from easyv2v.errors import EasyV2VError
    from easyv2v.models.protocol import SeedTurn, ToolDecl, VoiceModel
    from easyv2v.profiles import Profile
    from easyv2v.transports.protocol import TransportInfo


@dataclass(frozen=True, slots=True)
class Resolved:
    """Everything decided before the first byte: the row, the patience, and the four audio formats."""
    model: VoiceModel
    row: ModelRow
    patience: Literal["brisk", "normal", "patient"]
    model_in: AudioFormat
    model_out: AudioFormat
    transport_in: AudioFormat                      # what Transport.open() is given
    transport_out: AudioFormat
    def setup(self, *, instructions: str, seed: tuple[SeedTurn, ...] = (), tools: tuple[ToolDecl, ...] = (),
              has_agent: bool = False, voice: str | None = None, resume_token: str | None = None,
              extra: Mapping[str, Any] | None = None, language: str | None = None) -> SessionSetup:
        """Fill the row's values and run model.check()."""
        behaviour = self.row.behaviour
        setup = SessionSetup(
            model=self.row.capabilities.model, instructions=instructions, seed=seed, voice=voice,
            input_format=self.model_in, output_format=self.model_out, tools=tools, has_agent=has_agent,
            eagerness=self._sent(behaviour.eagerness), ack_delay_ms=self._sent(behaviour.ack_delay_ms),
            end_silence_ms=self._sent(behaviour.end_silence_ms), thinking_level=self._sent(behaviour.thinking_level),
            resume_token=resume_token, extra=dict(extra or {}),
            vad_prefix_ms=self._sent(behaviour.vad_prefix_ms), vad_sensitivity=self._sent(behaviour.vad_sensitivity),
            repair_tool_names=bool(self._sent(behaviour.repair_tool_names)), language=language,
        )
        self.model.check(setup)
        return setup

    def _sent(self, setting: Setting[Any]) -> Any:
        """The value that goes into the setup: chosen by patience, and None where the row does not have the setting."""
        if setting.source.startswith(_NOT_APPLICABLE):
            return None
        if isinstance(setting.value, Mapping):
            return setting.value.get(self.patience, setting.value.get("normal"))
        return setting.value

# ---- shipped capability rows (documented wire facts) -------------------------------------------------
_PCM24, _PCM16, _PCM8 = AudioFormat("pcm16", 24_000), AudioFormat("pcm16", 16_000), AudioFormat("pcm16", 8_000)
_LIVE_FORMATS = (_PCM24, _PCM16, AudioFormat("mulaw", 8_000), AudioFormat("alaw", 8_000))
_APPEND = Channel(Strength.ADVISORY, acked=True, max_tokens=500)
_NATIVE = Channel(Strength.NATIVE)
_NATIVE_CONFLICTING = Channel(Strength.NATIVE, basis="conflicting")


def _live_caps(provider: str, model: str) -> Capabilities:
    return Capabilities(
        provider=provider, model=model, surface="live-ws", duplex="full",
        prompt_family="openai-live", speech_text="raw", text_order="ordered",
        append_rule=replace(_APPEND, cuts_speech="yes"), append_fact=_APPEND, request_speech=_APPEND,
        work="delegation", note_cancels_auto_ack=True, append_limit_tokens=500, ack_delay_range_ms=(0, 800),
        output_timing=OutputTiming.REALTIME, silence_floor=0.0010, transcript_times=True,
        continuous_input=True, seed_roles=frozenset({"caller", "assistant", "app"}), seed_form="turns",
        seed_max_messages=128, seed_max_tokens=8_192, instructions_max_tokens=16_384, make_before_break=True,
        input_formats=_LIVE_FORMATS, output_formats=_LIVE_FORMATS, one_format=True,
    )


def _bidi_caps(model: str, thinking_level: str | None) -> Capabilities:
    return Capabilities(
        provider="gemini", model=model, surface="bidi", duplex="turns",
        prompt_family="gemini-bidi", speech_text="wrapped", text_order="unordered",
        append_fact=Channel(Strength.ADVISORY, cuts_speech="possible", basis="conflicting"), request_speech=_NATIVE,
        replace_instructions=_NATIVE_CONFLICTING, replace_tools=_NATIVE_CONFLICTING, manual_turns=_NATIVE,
        work="function_call", work_has_text=True, voice_tools=True,
        blocking_tools=thinking_level in (None, "minimal"),       # the server refuses BLOCKING above MINIMAL
        tool_withdrawal=True, output_timing=OutputTiming.BURST, provider_segments=True,
        reports_interruption=True, reports_idle=True, continuous_input=False, idle_timeout_s=120.0,
        seed_roles=frozenset({"caller"}), seed_form="note", seed_max_messages=1, seed_max_tokens=1_000,
        resume="handle", input_formats=(_PCM16, _PCM8), output_formats=(_PCM24,),
    )


def _duplex_caps(model: str) -> Capabilities:
    return Capabilities(
        provider="gemini", model=model, surface="live-interactions", duplex="full",
        prompt_family="gemini-duplex", speech_text="wrapped", text_order="ordered", replace_tools=_NATIVE,
        work="function_call", work_has_text=True, voice_tools=True, output_timing=OutputTiming.AHEAD,
        silence_floor=0.0010, continuous_input=True, idle_timeout_s=60.0,
        seed_roles=frozenset({"caller", "assistant"}), seed_form="turns", resume="same_id",
        input_formats=(_PCM16,), output_formats=(_PCM24,),
    )


def _turn_based_caps(model: str) -> Capabilities:
    return Capabilities(
        provider="scripted", model=model, surface="scripted", duplex="turns",
        prompt_family="generic", speech_text="wrapped", text_order="ordered",
        append_rule=_NATIVE, append_fact=_NATIVE, request_speech=_NATIVE, replace_instructions=_NATIVE,
        replace_tools=_NATIVE, cancel_generation=_NATIVE, truncate_history=_NATIVE, manual_turns=_NATIVE,
        work="function_call", work_has_text=True, voice_tools=True, blocking_tools=True,
        output_timing=OutputTiming.BURST, provider_segments=True, reports_interruption=True, reports_idle=True,
        continuous_input=False, seed_roles=frozenset({"caller", "assistant", "app"}), seed_form="turns",
        input_formats=(_PCM24,), output_formats=(_PCM24,),
    )

# ---- shipped behaviour rows ---------------------------------------------------------------------------
_NOT_APPLICABLE = "n/a: "                          # source prefix of a key this row never reads (the capability is absent)


def _c(value: Any) -> Setting[Any]:                # confirmed on this model
    return Setting(value, "confirmed", "")


def _doc(value: Any) -> Setting[Any]:              # documented for this model
    return Setting(value, "documented", "")


def _p(value: Any, probe: str) -> Setting[Any]:    # provisional: the probe would settle it
    return Setting(value, "provisional", "", probe)


def _d(value: Any, probe: str | None = None) -> Setting[Any]:      # our own design value
    return Setting(value, "design", "", probe)


def _na(value: Any) -> Setting[Any]:               # never read on this row: the nearest row's value
    return Setting(value, "design", _NOT_APPLICABLE)


_EVERY = Slot(frozenset(Floor), None)
_CLEAR = frozenset({Floor.WORKING, Floor.QUIET})
_AUDIBLE_OR_CLEAR = _CLEAR | {Floor.VOICE}
_NOTE_LIVE = Slot(frozenset({Floor.VOICE, Floor.WORKING}), 5.0, "send", hold_in=frozenset({Floor.QUIET}))
_ANSWER = Slot(_CLEAR, 5.0)
_GUIDE = Slot(_CLEAR, 8.0)
_TELL = Slot(_CLEAR, 15.0, "expire")
_SAY = Slot(_CLEAR, 15.0)
_EAGER = {"brisk": "medium", "normal": "medium", "patient": "low"}
_END_SILENCE = {"brisk": 500, "normal": 800, "patient": 1_200}

# key: (the Source column of 5.3 as printed, "" for "-"; gpt-live-1.2, gemini-live-1, gemini-live-duplex-1, turn-based)
_BEHAVIOUR: dict[str, tuple[Any, ...]] = {
    "note_slot": ("N01 (1.1 only), P22",
                  _p(_NOTE_LIVE, "openai:D, openai:G"), _p(_ANSWER, "gem-3"), _d(None), _d(_EVERY)),
    "guide_slot": ("P23 (gpt-live-1)", _p(_GUIDE, "openai:E"), _p(_GUIDE, "gem-3"), _d(None), _d(_EVERY)),
    "tell_slot": ("late speech is usually wrong speech",
                  _d(_TELL, "openai:B"), _d(_TELL, "gem-10"), _d(None), _d(_EVERY)),
    "say_slot": ("our own audio needs no model", _d(_SAY), _d(_SAY), _d(_SAY), _d(_EVERY)),
    "result_slot": ("N08", _p(Slot(_AUDIBLE_OR_CLEAR, 5.0), "openai:H"), _doc(_EVERY), _doc(_EVERY), _d(_EVERY)),
    "unbound_answer_slot": ("N08", _p(_ANSWER, "openai:H"), _p(_ANSWER, "gem-10"), _d(None), _d(_EVERY)),
    "ack_window_s": ("1.3-1.4 s to the spoken ack in OpenAI's cookbook run; 1.9 s in one team's",
                     _d(3.0, "openai:F"), _d(0.0), _d(0.0), _d(0.0)),
    "speech_owed_s": ("", _d(4.0), _d(4.0), _d(0.0), _d(0.0)),
    "speech_after_replace_s": ("Bidi streams are unordered", _na(1.0), _p(1.0, "gem-2"), _na(1.0), _d(0.0)),
    "greeting_via": ("P45: 44 of 44 on 1.1; two projects on 1.2",
                     _p("speech", "openai:A"), _p("speech", "gem-9"), _doc("setup"), _d("speech")),
    "unprompted_via": ("P21: reported not spoken as commentary by three projects on 1.2 (one 3 of 3, two without "
                       "counts); one project implies it usually is; open",
                       _p("rule", "openai:B"), _doc("speech"), _doc("none"), _d("speech")),
    "untrusted_unprompted_via": ("no project uses this shape; our inference from P21 and I18",
                                 _p("fact_then_rule", "openai:B arm 3"), _doc("speech"), _doc("none"), _d("speech")),
    "correction_via": ("P24: OpenAI's guardrails cookbook sends the recovery line as commentary after the stop",
                       _p("speech", "openai:B arm 4"), _doc("speech"), _doc("none"), _d("speech")),
    "stage_via": ("P25 (the app owns the stage; the channel is untested on 1.2), P26 (n=2 typed recordings)",
                  _p("rule", "openai:E arm 3"), _p("replace", "gem-2"), _doc("none"), _d("replace")),
    "rule_cuts_speech": ("P23 (gpt-live-1); Gemini docs conflict for notes",
                         _p(True, "openai:E"), _p(True, "gem-3"), _na(True), _d(False)),
    "settle_ms": ("P03 gap-fill: one project uses 350 ms; Bidi input transcripts arrive unordered",
                  _p({"normal": 350, "brisk": 120}, "openai:C"), _p({"normal": 250, "brisk": 0}, "gem-10"),
                  _d({"normal": 600}), _d({"normal": 0})),
    "settle_quiet_ms": ("GPT-Live reference: wait 100-200 ms", _d(120, "openai:C"), _d(120), _d(120), _d(0)),
    "empty_handoff_s": ("", _d(1.0, "openai:C"), _na(1.0), _na(1.0), _na(1.0)),
    "recover_handoffs": ("P36 (1, 1.1), P08", _p(True, "openai:C"), _p(True, "gem-10"), _doc(True), _d(True)),
    "reply_grace_s": ("P36: LiveKit uses 0.5 s", _p(0.6, "openai:C"), _p(0.6, "gem-10"), _d(0.6), _d(0.6)),
    "handoff_grace_s": ("P36: a constant in OpenAI's sample, not a measured delay",
                        _p(1.8, "openai:C"), _p(1.8, "gem-10"), _d(1.8), _d(1.8)),
    "reoffer_unheard": ("P37", _p(True, "openai:H"), _p(True, "gem-10"), _d(True), _d(True)),
    "spoken_window_s": ("P37: 4.5 s retry in one project",
                        _p(4.0, "openai:A, openai:B"), _p(4.0, "gem-9, gem-10"), _d(4.0), _d(4.0)),
    "update_after_s": ('P40: "one update before about 10 s" is a proposal', _d(6.0), _d(6.0), _d(6.0), _d(6.0)),
    "work_from_transcript": ("P08", _doc(False), _doc(False), _p(True, "gem-7"), _d(False)),
    "allow_writes": ("P08: 0 calls in 10 commands in an issue Google reproduced, 40 of 40 elsewhere; Google shipped a "
                     "fix on 2026-12-23",
                     _d(True), _d(True), _p(False, "gem-7"), _d(True)),
    "inline_answer_s": ("P06; N09 measured on gemini-3.8-live", _na(1.5), _p(1.5, "gem-5"), _na(1.5), _d(None)),
    "join_results_ms": ("P42 (older model)", _d(0), _p(150, "gem-11"), _d(0), _d(0)),
    "repair_tool_names": ("N13", _d(False), _p(True, "gem-11"), _d(False), _d(False)),
    "ack_delay_ms": ("P40: unresolved", _p(None, "openai:F"), _na(None), _na(None), _na(None)),
    "eagerness": ("P48 (measured on 1.2)", _c(_EAGER), _na(_EAGER), _na(_EAGER), _na(_EAGER)),
    "end_silence_ms": ("P51 (gemini-3.8-live)",
                       _na(_END_SILENCE), _p(_END_SILENCE, "gem-8"), _na(_END_SILENCE), _d(_END_SILENCE)),
    "thinking_level": ("P43; LiveKit's code warns the opposite. The duplex value is the Gemini reference's inferred "
                       "suggestion; the provider default is medium",
                       _na(None), _p(None, "gem-1"), _d("low", "gem-7"), _d(None)),
    "duplex_style": ('P20: a preset "until measured"',
                     _na(("LOW", "HIGH")), _na(("LOW", "HIGH")), _p(("LOW", "HIGH"), "gem-7"), _na(("LOW", "HIGH"))),
    "vad_prefix_ms": ("provider examples", _na(100), _p(100, "gem-8"), _na(100), _d(100)),
    "vad_sensitivity": ("provider examples",
                        _na(("HIGH", "HIGH")), _p(("HIGH", "HIGH"), "gem-8"), _na(("HIGH", "HIGH")), _d(("HIGH", "HIGH"))),
    "barge_in": ("P50; Google advises against hard cuts on duplex",
                 _p("duck_then_flush", "openai:Y"), _doc("flush_on_server"), _doc("duck_only"), _d("cut_and_truncate")),
    "barge_confirm_ms": ("", _d(320, "openai:Y"), _d(320), _d(1_200), _d(0)),
    "barge_dismiss_ms": ("the model's own slow yield rejected 30 of 30 background-speech probes",
                         _d(800, "openai:Y"), _d(800), _d(800), _d(800)),
    "yield_cap_s": ("", _d(3.0, "openai:Y"), _d(3.0), _d(3.0), _d(3.0)),
    "caller_text_quiet_ms": ("", _d(700, "openai:J"), _d(700), _d(700), _d(700)),
    "segment_gap_ms": ("how the model pauses is unmeasured", _d(400, "openai:J, openai:Y"), _na(400), _d(400), _na(400)),
    "resume_dip_ms": ("how the model pauses is unmeasured", _d(80, "openai:J, openai:Y"), _na(80), _d(80), _na(80)),
    "reserve_ms": ("P54; Google's duplex page", _p(100, "openai:J"), _d(0), _doc(250), _d(0)),
    "reserve_step_ms": ("P54 (partly confirmed)", _p(40, "openai:J"), _d(0), _d(0), _d(0)),
    "reserve_max_ms": ("P54 (partly confirmed)", _p(240, "openai:J"), _d(0), _d(250), _d(0)),
    "transcript_tail_s": ("transcripts arrive late; the lag is unmeasured",
                          _d(1.5, "openai:J"), _d(1.5, "gem-3"), _d(1.5), _d(1.5)),
    "note_spoke_window_s": ("the probe that found 6 of 6 used 3 s", _p(3.0, "openai:G"), _p(3.0, "gem-3"), _na(3.0), _d(3.0)),
    "untranscribed_alarm_s": ("P24, N12", _p(3.0, "openai:J"), _p(4.0, "gem-6"), _d(4.0), _d(4.0)),
    "on_untranscribed": ("P24, N12. Balanced only reports (3.4)",
                         _p("close_gate", "openai:J"), _p("rebase", "gem-6"), _d("report"), _d("report")),
    "stuck_ack_s": ("P37: acks seen in 0.5-2.1 s; one project treats 8 s as stuck",
                    _p(8.0, "openai:J"), _na(8.0), _na(8.0), _na(8.0)),
    "runaway_after_s": ("P24: 35 s seen without it", _d(6.0, "openai:E"), _d(6.0), _d(6.0), _d(6.0)),
    "no_reply_s": ("P66", _d(None), _p(10.0, "gem-11"), _d(10.0), _d(None)),
    "greeting_deadline_s": ("P45 (1.1); first word is 1.5-2 s",
                            _p(3.0, "openai:A"), _p(3.0, "gem-9"), _d(4.5), _d(3.0)),
}


def _column(index: int, **changed: Setting[Any]) -> Behaviour:
    cells: dict[str, Any] = {key: replace(cell[index], source=cell[index].source + cell[0]) for key, cell in _BEHAVIOUR.items()}
    return Behaviour(**{**cells, **changed})


_LIVE, _BIDI, _DUPLEX, _TURN_BASED = _column(1), _column(2), _column(3), _column(4)
_SPOKEN_ON_1_1: Setting[Any] = Setting("speech", "confirmed", "commentary was confirmed spoken on gpt-live-1.1")
_LIVE_1_1 = replace(_LIVE, unprompted_via=_SPOKEN_ON_1_1, untrusted_unprompted_via=_SPOKEN_ON_1_1)
_LIVE_AZURE = replace(_LIVE, eagerness=Setting(None, "confirmed", "speech_eagerness returned 400 on this endpoint"))

_SHIPPED: Mapping[tuple[str, str], Behaviour] = {
    ("openai", "gpt-live-1.2"): _LIVE,
    ("openai", "gpt-live-1.1"): _LIVE_1_1,
    ("azure-openai", "gpt-live-1.2"): _LIVE_AZURE,
    ("gemini", "gemini-live-1"): _BIDI,
    ("gemini", "gemini-live-duplex-1"): _DUPLEX,
    ("scripted", "turn-based"): _TURN_BASED,
}
_ADAPTERS: Mapping[str, tuple[str, str]] = {       # surface -> module and class, imported only when a call needs it
    "live-ws": ("easyv2v.models.gpt_live", "GPTLive"),
    "bidi": ("easyv2v.models.gemini_bidi", "GeminiLive"),
    "live-interactions": ("easyv2v.models.gemini_li", "GeminiDuplex"),
}
_THINKING_LEVELS = ("minimal", "low", "medium", "high")
_PATIENCE: tuple[Literal["brisk", "normal", "patient"], ...] = ("brisk", "normal", "patient")
_registered: dict[str, Callable[[str], VoiceModel]] = {}


def model_row(provider: str, model: str, *, thinking_level: str | None = None) -> ModelRow:
    """The shipped row, with no overrides. An unknown model of a known family gets the family's row, known=False."""
    behaviour = _SHIPPED.get((provider, model))
    known = behaviour is not None
    if behaviour is None:
        family = {"openai": _LIVE, "azure-openai": _LIVE_AZURE,
                  "gemini": _DUPLEX if "duplex" in model else _BIDI}.get(provider)
        if family is None:
            raise _unknown_model(f"{provider}/{model}")
        behaviour = replace(family, **{
            f.name: replace(getattr(family, f.name), grade="provisional") for f in fields(family)})
    if provider == "gemini":
        duplex = "duplex" in model
        caps = _duplex_caps(model) if duplex else _bidi_caps(model, thinking_level)
    else:
        caps = _turn_based_caps(model) if provider == "scripted" else _live_caps(provider, model)
    if thinking_level is not None and thinking_level != behaviour.thinking_level.value:
        behaviour = behaviour.with_(thinking_level=thinking_level)
    return ModelRow(caps, behaviour, known)


def resolve_model(name: str) -> tuple[str, str]:
    """ "gpt-live-1.2" -> ("openai", "gpt-live-1.2"). A bare name must be a shipped or registered one (E102)."""
    provider, slash, model = name.partition("/")
    if name in _registered:
        return (provider, model) if slash else ("custom", name)
    if slash and model and provider in {shipped for shipped, _ in _SHIPPED}:
        if provider == "scripted" and (provider, model) not in _SHIPPED:
            raise _unknown_model(name)
        return provider, model
    if not slash:
        for pair in [*_SHIPPED, *(tuple(full.split("/", 1)) for full in _registered if "/" in full)]:
            if pair[1] == name:
                return pair[0], pair[1]
    raise _unknown_model(name)


def register_model(name: str, build: Callable[[str], VoiceModel]) -> None:
    """Make `model="provider/model"` build your own VoiceModel. `build` gets the name without its provider."""
    _registered[name] = build


def voice_model(name: str | VoiceModel) -> VoiceModel:
    """The descriptor for a name. The adapter module is imported here and nowhere else."""
    if not isinstance(name, str):
        return name
    provider, model = resolve_model(name)
    build = _registered.get(name) or _registered.get(f"{provider}/{model}")
    if build is not None:
        return build(model)
    if provider == "azure-openai":
        raise error("E102", name=name, message=f"{name} has a row in the table, but this version ships no Azure adapter",
                    fix="pass a VoiceModel, or add one with easyv2v.models.register_model")
    if provider == "scripted":
        raise error("E102", name=name, message=f"{name} is a scripted voice and cannot be built from a name",
                    fix="pass easyv2v.testing.ScriptedVoiceModel(like=...) as model=")
    module, cls = _ADAPTERS[model_row(provider, model).capabilities.surface]
    descriptor: VoiceModel = getattr(importlib.import_module(module), cls)(model)
    return descriptor


def resolve(model: VoiceModel | str, *, profile: Profile, patience: str | None = None,
            overrides: Mapping[str, Any] | None = None, transport: TransportInfo) -> Resolved:
    """Turn user input into a row, a patience and four audio formats. Nothing is sent and nothing is opened."""
    descriptor = voice_model(model)                                             # step 1: the base row, thinking unset
    changes = dict(overrides or {})
    row = descriptor.row()
    row = replace(row, behaviour=row.behaviour.with_(**changes))                # step 2: overrides (E107)
    level = row.behaviour.thinking_level.value
    if level is not None:                                                       # step 3: the row for that thinking level
        row = descriptor.row(thinking_level=level)
        row = replace(row, behaviour=row.behaviour.with_(**changes))
    chosen = _check_patience(patience or profile.patience)                      # step 4
    model_in, model_out, transport_in, transport_out = _negotiate(row.capabilities, transport)     # step 5 (E103)
    _check_ack_delay(row)                                                       # step 6: ranges (E103, E110)
    if level is not None:
        _check_thinking(level, row.capabilities)
    if not row.known:
        name = f"{row.capabilities.provider}/{row.capabilities.model}"
        notice = error("W101", model=name, message=f"{name} is not in the table: its family's row is used and every "
                       "behaviour value is provisional", fix="check the model name, or run the live probes on it")
        warnings.warn(str(notice), UserWarning, stacklevel=2)
    return Resolved(descriptor, row, chosen, model_in, model_out, transport_in, transport_out)


def _negotiate(caps: Capabilities, info: TransportInfo) -> tuple[AudioFormat, AudioFormat, AudioFormat, AudioFormat]:
    """(model in, model out, transport in, transport out). Where nothing is shared, each side keeps its first format."""
    if caps.one_format:
        shared = next((f for f in caps.input_formats if f in caps.output_formats
                       and f in info.input_formats and f in info.output_formats), None)
        shared_in = shared_out = shared
    else:
        shared_in = next((f for f in caps.input_formats if f in info.input_formats), None)
        shared_out = next((f for f in caps.output_formats if f in info.output_formats), None)
    model_in, transport_in = shared_in or caps.input_formats[0], shared_in or info.input_formats[0]
    model_out, transport_out = shared_out or caps.output_formats[0], shared_out or info.output_formats[0]
    for source, target in ((transport_in, model_in), (model_out, transport_out)):
        if not can_convert(source, target):
            raise error("E103", source=source, target=target,
                        message=f"no conversion from {source.encoding} {source.rate} Hz to {target.encoding} {target.rate} Hz "
                        f"between transport {info.name!r} and {caps.provider}/{caps.model}",
                        fix="use a transport format the model takes, or one of 8, 16, 24 or 48 kHz")
    return model_in, model_out, transport_in, transport_out


def _check_thinking(level: str, caps: Capabilities) -> None:
    allowed: tuple[str, ...] = _THINKING_LEVELS
    if caps.prompt_family == "gemini-duplex":
        allowed = _THINKING_LEVELS[1:]
    elif caps.prompt_family == "openai-live":
        allowed = ()
    if level not in allowed:
        raise error("E110", value=level, allowed=allowed,
                    message=f"thinking_level={level!r} is not accepted by {caps.provider}/{caps.model}",
                    fix=f"use one of {', '.join(allowed)}" if allowed else "remove thinking_level from behaviour=")


def _check_ack_delay(row: ModelRow) -> None:
    delay, limits = row.behaviour.ack_delay_ms.value, row.capabilities.ack_delay_range_ms
    if delay is None or (limits is not None and limits[0] <= delay <= limits[1]):
        return
    raise error("E103", value=delay, allowed=limits,
                message=f"ack_delay_ms={delay} is outside what {row.capabilities.provider}/{row.capabilities.model} accepts",
                fix=f"use {limits[0]} to {limits[1]}" if limits else "remove ack_delay_ms from behaviour=")


def _check_patience(value: str) -> Literal["brisk", "normal", "patient"]:
    for known in _PATIENCE:
        if value == known:
            return known
    raise error("E101", value=value, message=f"patience={value!r} is not a patience",
                fix='use "brisk", "normal" or "patient"')


def _unknown_model(name: str) -> EasyV2VError:
    options = [f"{provider}/{model}" for provider, model in _SHIPPED] + list(_registered)
    near = did_you_mean(name, options + [option.partition("/")[2] for option in options])
    return error("E102", name=name, message=f"unknown voice model {name!r}" + (f"; did you mean {near!r}?" if near else ""),
                 fix=f"use one of {', '.join(options)}, or add your own with easyv2v.models.register_model")
