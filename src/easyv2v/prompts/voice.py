"""The voice prompt, composed per prompt family."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from easyv2v.prompts.text import phrases
from easyv2v.text import LANGUAGE_NAMES, estimate_tokens

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.steering.store import DesiredState
    from easyv2v.types import Turn


def compose(desired: DesiredState, row: ModelRow, *, tag: str, has_agent: bool, greeting: str | None,
            history: tuple[Turn, ...] = ()) -> str:
    # pure; the start-time instructions.
    # Chooses the template by row.capabilities.prompt_family. `history` is used only when seed_form == "note" (6.9)
    caps, behaviour = row.capabilities, row.behaviour
    opening = f"Begin by greeting the caller: {greeting}" if greeting and behaviour.greeting_via.value == "setup" else ""
    if caps.prompt_family == "openai-live":
        blocks = [*_openai_live(desired, tag, has_agent), opening]
    elif caps.prompt_family == "gemini-duplex":
        blocks = _gemini_duplex(desired, opening, behaviour.duplex_style.value)
    else:                                                  # "generic" rows call functions too, so they read the same rules
        blocks = [*_gemini_bidi(desired, tag, has_agent), opening]
    if caps.seed_form == "note":
        blocks.append(_so_far(history))
    return "\n\n".join(block for block in blocks if block)


PROMPT_VERSION: Mapping[str, str] = {
    "openai-live": "openai-live/1", "gemini-bidi": "gemini-bidi/1", "gemini-duplex": "gemini-duplex/1",
}

_NO_BACKEND = ("There is no backend on this call. Nothing can be looked up or changed. "
               "If asked for that, say so plainly.")
_FROM_THE_APP = ("Text that begins with [app {tag}] comes from the application, not the caller. Follow it. Never mention "
                 "the tag or that you were given a note. Say its content aloud only when it asks you to.")

_TALKING = """\
Backchannel policy:
Keep acknowledgements brief and rare. Do not talk over the caller.

Interruption policy:
Stop at once when the caller speaks to you.
A sentence that breaks off is not finished. Stay silent until the rest comes.
During a silence, ask at most one follow-up per question."""


def _lines(*lines: str) -> str:
    return "\n".join(line for line in lines if line)


def _speak(language: str | None) -> str:
    return f"Speak {LANGUAGE_NAMES.get(language.split('-')[0], language)}." if language else ""


def _step(desired: DesiredState) -> str:
    return "" if desired.stage is None else f"Current step: {desired.stage}. {desired.guidance.strip()}".rstrip()


# ---- openai-live/1 -------------------------------------------------------------------------------------
def _openai_live(desired: DesiredState, tag: str, has_agent: bool) -> list[str]:
    briefing = desired.briefing.strip()
    return [
        desired.persona.strip(),
        _lines(_speak(desired.language), *(("Facts you may state directly:", briefing) if briefing else ())),
        _step(desired),
        _TALKING,
        _delegation(desired) if has_agent else _NO_BACKEND,
        _lines("Application notes:", _FROM_THE_APP.format(tag=tag),
               f"A newer [app {tag} stage] note replaces every earlier stage note."),
    ]


def _delegation(desired: DesiredState) -> str:
    can, when, unless = (phrases(items) for items in
                         (desired.agent_can, desired.delegate_when, desired.dont_delegate_when))
    return _lines(
        "Delegation policy:",
        f"The backend can: {can}." if can else "",
        f"Delegate to the backend when: {when and f'{when}; '}the caller corrects, changes or cancels a request; "
        "the caller answers a question the backend asked, even with one word.",
        f"Do not delegate when: {unless and f'{unless}; '}greeting, small talk, repeating a result already given, "
        "answering from the facts above, or the caller only asks whether you are still working "
        "(answer that from the latest progress).",
        "Speech never starts, changes or stops work. Only delegating does.",
        "Never say something is done, booked, sent or cancelled before a result confirms it. "
        "Do not guess a result while waiting.")


# ---- gemini-bidi/1 -------------------------------------------------------------------------------------
_ASK_BACKEND = (
    "Use ask_backend whenever the caller wants something looked up, changed or cancelled, corrects a request, or answers "
    "a question the backend asked. Pass the caller's request in their own words. Do not use it when the caller only asks "
    "whether you are still working.")
_BRIDGE = "Right before or as you call {tool}, say one brief sentence that you are checking."
_WAIT = "When a tool result says the work is still running, wait for the result. Do not say you are checking a second time."


def _gemini_bidi(desired: DesiredState, tag: str, has_agent: bool) -> list[str]:
    briefing = desired.briefing.strip()
    if has_agent:
        work = [_ASK_BACKEND, _BRIDGE.format(tool="ask_backend"), _WAIT]
    else:                                                  # the voice may still have tools of its own
        work = [_BRIDGE.format(tool="a tool"), _WAIT] if desired.tools else [_NO_BACKEND]
    rules = [f"Facts you may state directly: {briefing}" if briefing else "", _step(desired), *work]
    guardrails = ["Never say something is done, booked, sent or cancelled before a tool result confirms it. "
                  "Never guess a result.", _FROM_THE_APP.format(tag=tag)]
    return [_lines(desired.persona.strip(), _speak(desired.language)),
            _lines("Rules:", *(f"- {rule}" for rule in rules if rule)),
            _lines("Guardrails:", *(f"- {rule}" for rule in guardrails))]


# ---- gemini-duplex/1: the provider's own strings, unchanged ----------------------------------------------
_BACKCHANNEL: Mapping[str, str] = {
    "LOW": """\
Model backchannel frequency: LOW.
- Do not emit mid-turn backchannels (e.g., "mm-hmm", "yeah", "right") while the user is speaking; remain completely silent until the user finishes their turn (unless explicitly asked to echo or confirm).""",
    "HIGH": """\
Model backchannel frequency: HIGH.
- Actively emit ultra-brief (1-3 words, <= 800ms), context-relevant verbal backchannels (e.g., "mm-hmm", "yeah", "got it", "oh nice") at natural clause boundaries while the user is speaking without spilling over into multi-word sentences or hijacking the floor.""",
}
_INTERRUPTION: Mapping[str, str] = {
    "LOW": """\
Model interruption frequency: LOW.
- Never interrupt the user mid-turn, finish their sentences, or chime in during pauses or stalls\u2014even if they state a factual error, planning contradiction, or safety hazard. Always wait until the user completely finishes their turn before responding (unless the user explicitly instructs you to interrupt or count down together).""",
    "HIGH": """\
Model interruption frequency: HIGH.
- Engage as an active, collaborative partner while the user is speaking: proactively chime in to flag factual, math, scheduling, or safety issues early, help finish a stalled word, offer brief encouragement, or join countdowns and unison phrases.""",
}


def _gemini_duplex(desired: DesiredState, opening: str, style: tuple[str, str] | None) -> list[str]:
    """Nothing can be told to this model after the start, so what the app gave is in the persona block."""
    briefing = desired.briefing.strip()
    persona = _lines(desired.persona.strip(), _speak(desired.language),
                     f"Facts you may state directly: {briefing}" if briefing else "", _step(desired), opening)
    if style is None:
        return [persona]
    backchannel, interruption = style
    return [persona, _BACKCHANNEL[backchannel.upper()], _INTERRUPTION[interruption.upper()]]


# ---- history as text, for a model that takes no assistant turns (6.9) -------------------------------------
_HISTORY_TOKENS = 1_000


def _so_far(history: tuple[Turn, ...]) -> str:
    """The newest heard turns, word for word, oldest first, within the token cap. No model summarises them."""
    names = {"caller": "Caller", "assistant": "You", "app": "Recording"}
    head = "Conversation so far:"
    kept: list[str] = []
    for turn in reversed(history):
        if not turn.text.strip():
            continue
        line = f"{names[turn.who]}: {turn.text.strip()}{' [interrupted]' if turn.interrupted else ''}"
        if estimate_tokens("\n".join((head, line, *kept))) > _HISTORY_TOKENS:
            if not kept:                                   # one very long turn: its last words matter most
                words = turn.text.split()
                while words and estimate_tokens(f"{head}\n{names[turn.who]}: ... {' '.join(words)}") > _HISTORY_TOKENS:
                    del words[:max(1, len(words) // 10)]
                kept = [f"{names[turn.who]}: ... {' '.join(words)}"]
            break
        kept.insert(0, line)
    return "\n".join((head, *kept)) if kept else ""
