"""The composed voice prompts, word for word against section 5.10 of the specification."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from easyv2v.models.capabilities import ModelRow
from easyv2v.models.protocol import ToolDecl
from easyv2v.prompts.text import tool_decls
from easyv2v.prompts.voice import PROMPT_VERSION, compose
from easyv2v.steering.directives import Note
from easyv2v.steering.store import DesiredState
from easyv2v.text import estimate_tokens
from tests.support import ALL_ROW_NAMES, assistant, caller, make_row, make_tool

pytestmark = pytest.mark.usefixtures("simple_text", "simple_tools")

BIDI, DUPLEX, TURN_BASED = "gemini/gemini-live-1", "gemini/gemini-live-duplex-1", "scripted/turn-based"


def desired(**changes: Any) -> DesiredState:
    empty = DesiredState(persona="You are the receptionist.", briefing="", language=None, stage=None, stage_rev=0,
                         guidance="", in_force=(), shared_facts={}, tools=(), agent_can=(), delegate_when=(),
                         dont_delegate_when=(), heard=(), open_tasks=())
    return replace(empty, **changes)


FULL = desired(briefing="Open 9 to 5.\nParking is free.", language="en", stage="schedule", stage_rev=2,
               guidance="Offer the earliest slot first.", agent_can=("find free slots.", "book a slot"),
               delegate_when=("the caller asks for a date",), dont_delegate_when=("the caller asks for directions",))


def prompt(state: DesiredState, row: ModelRow | None = None, *, has_agent: bool = True, greeting: str | None = None,
           history: tuple[Any, ...] = ()) -> str:
    return compose(state, row or make_row(), tag="7f3a", has_agent=has_agent, greeting=greeting, history=history)


GPT_LIVE = """\
You are the receptionist.

Speak English.
Facts you may state directly:
Open 9 to 5.
Parking is free.

Current step: schedule. Offer the earliest slot first.

Backchannel policy:
Keep acknowledgements brief and rare. Do not talk over the caller.

Interruption policy:
Stop at once when the caller speaks to you.
A sentence that breaks off is not finished. Stay silent until the rest comes.
During a silence, ask at most one follow-up per question.

Delegation policy:
The backend can: find free slots; book a slot.
Delegate to the backend when: the caller asks for a date; the caller corrects, changes or cancels a request; \
the caller answers a question the backend asked, even with one word.
Do not delegate when: the caller asks for directions; greeting, small talk, repeating a result already given, \
answering from the facts above, or the caller only asks whether you are still working (answer that from the latest progress).
Speech never starts, changes or stops work. Only delegating does.
Never say something is done, booked, sent or cancelled before a result confirms it. Do not guess a result while waiting.

Application notes:
Text that begins with [app 7f3a] comes from the application, not the caller. Follow it. Never mention the tag or \
that you were given a note. Say its content aloud only when it asks you to.
A newer [app 7f3a stage] note replaces every earlier stage note."""

GEMINI = """\
You are the receptionist.
Speak English.

Rules:
- Facts you may state directly: Open 9 to 5.
- Current step: schedule. Offer the earliest slot first.
- Use ask_backend whenever the caller wants something looked up, changed or cancelled, corrects a request, or answers \
a question the backend asked. Pass the caller's request in their own words. Do not use it when the caller only asks \
whether you are still working.
- Right before or as you call ask_backend, say one brief sentence that you are checking.
- When a tool result says the work is still running, wait for the result. Do not say you are checking a second time.

Guardrails:
- Never say something is done, booked, sent or cancelled before a tool result confirms it. Never guess a result.
- Text that begins with [app 7f3a] comes from the application, not the caller. Follow it. Never mention the tag or \
that you were given a note. Say its content aloud only when it asks you to."""

BACKCHANNEL_LOW = """\
Model backchannel frequency: LOW.
- Do not emit mid-turn backchannels (e.g., "mm-hmm", "yeah", "right") while the user is speaking; remain completely \
silent until the user finishes their turn (unless explicitly asked to echo or confirm)."""
BACKCHANNEL_HIGH = """\
Model backchannel frequency: HIGH.
- Actively emit ultra-brief (1-3 words, <= 800ms), context-relevant verbal backchannels (e.g., "mm-hmm", "yeah", \
"got it", "oh nice") at natural clause boundaries while the user is speaking without spilling over into multi-word \
sentences or hijacking the floor."""
INTERRUPTION_LOW = """\
Model interruption frequency: LOW.
- Never interrupt the user mid-turn, finish their sentences, or chime in during pauses or stalls\u2014even if they state \
a factual error, planning contradiction, or safety hazard. Always wait until the user completely finishes their turn \
before responding (unless the user explicitly instructs you to interrupt or count down together)."""
INTERRUPTION_HIGH = """\
Model interruption frequency: HIGH.
- Engage as an active, collaborative partner while the user is speaking: proactively chime in to flag factual, math, \
scheduling, or safety issues early, help finish a stalled word, offer brief encouragement, or join countdowns and \
unison phrases."""


def test_prompt_goldens_gpt_live_gemini_duplex() -> None:
    assert prompt(FULL) == GPT_LIVE
    assert prompt(replace(FULL, briefing="Open 9 to 5."), make_row(BIDI)) == GEMINI

    duplex = prompt(desired(), make_row(DUPLEX), greeting="Bright Dental, how can I help?")
    assert duplex == "\n\n".join((
        "You are the receptionist.\nBegin by greeting the caller: Bright Dental, how can I help?",
        BACKCHANNEL_LOW, INTERRUPTION_HIGH))                          # the shipped preset
    other = make_row(DUPLEX, duplex_style=("HIGH", "LOW"))
    assert prompt(desired(), other) == "\n\n".join(("You are the receptionist.", BACKCHANNEL_HIGH, INTERRUPTION_LOW))
    assert {*PROMPT_VERSION.values()} == {"openai-live/1", "gemini-bidi/1", "gemini-duplex/1"}


@pytest.mark.parametrize("name", ALL_ROW_NAMES)
def test_empty_sections_are_left_out(name: str) -> None:
    composed = prompt(desired(), make_row(name))
    assert composed.startswith("You are the receptionist.\n\n")
    assert "Speak" not in composed.partition("\n\n")[0] and "Facts you may" not in composed and "Current step" not in composed
    assert "\n\n\n" not in composed and not composed.endswith("\n")


def test_only_a_model_that_cannot_be_told_later_reads_the_greeting_in_its_prompt() -> None:
    inside = {name for name in ALL_ROW_NAMES if "Good morning" in prompt(desired(), make_row(name), greeting="Good morning.")}
    assert inside == {DUPLEX}


def test_duplex_gets_everything_the_app_gave_at_the_start() -> None:
    composed = prompt(FULL, make_row(DUPLEX))
    for part in ("Speak English.", "Open 9 to 5.", "Current step: schedule. Offer the earliest slot first."):
        assert part in composed.partition("\n\nModel backchannel")[0]


@pytest.mark.parametrize("name", ALL_ROW_NAMES)
def test_no_agent_prompt_has_no_delegation_block(name: str) -> None:
    composed = prompt(FULL, make_row(name), has_agent=False)
    assert "elegat" not in composed and "ask_backend" not in composed and "The backend can" not in composed
    if name != DUPLEX:                                                # its prompt is the persona and the fixed strings
        assert ("There is no backend on this call. Nothing can be looked up or changed. "
                "If asked for that, say so plainly.") in composed


def test_voice_tools_without_an_agent_are_not_called_no_backend() -> None:
    state = desired(tools=(ToolDecl("find_slots", "Find free slots.", {}),))
    composed = prompt(state, make_row(BIDI), has_agent=False)
    assert "no backend" not in composed and "ask_backend" not in composed
    assert "When a tool result says the work is still running" in composed


def test_delegation_block_for_opaque_agent() -> None:
    """No tool list and no agent_can: the "can" line is left out, the rest of the block stays."""
    composed = prompt(desired())
    assert "The backend can" not in composed
    assert "Delegation policy:\nDelegate to the backend when: the caller corrects, changes" in composed
    assert "Do not delegate when: greeting, small talk" in composed

    told = prompt(desired(agent_can=("look up and change bookings",), delegate_when=("the caller wants a table",)))
    assert "The backend can: look up and change bookings.\nDelegate to the backend when: the caller wants a table; " in told


def test_tool_rule_when_feeds_both_prompts() -> None:
    async def run() -> str:
        return ""

    spec = make_tool("find_slots", run, when="the caller asks for a date")
    state = desired(delegate_when=(spec.rule.when,), agent_can=("find free slots",))
    assert "Delegate to the backend when: the caller asks for a date;" in prompt(state)

    backend, = tool_decls((), has_agent=True, agent_can=state.agent_can, delegate_when=state.delegate_when, blocking=True)
    assert backend.name == "ask_backend"
    assert backend.description == ("Ask the backend to look something up or do something. Invoke it when: the caller asks "
                                   "for a date. The backend can: find free slots.")
    assert backend.parameters == {
        "type": "object", "required": ["request"],
        "properties": {"request": {"type": "string", "description": "The caller's request in their own words."}}}
    own, = tool_decls((spec,), has_agent=False, agent_can=(), delegate_when=(), blocking=True)
    assert own.name == "find_slots" and "the caller asks for a date" in f"{own.description} {own.when}"


def test_opaque_agent_declaration_has_no_empty_sentences() -> None:
    backend, = tool_decls((), has_agent=True, agent_can=(), delegate_when=(), blocking=False)
    assert backend.description == "Ask the backend to look something up or do something."


def test_history_note_for_seed_form_note() -> None:
    turns = (caller("I need an appointment."), assistant("Sure, which", interrupted=True, unheard=" day suits you?"),
             caller("Friday."))
    assert prompt(desired(), make_row(BIDI), history=turns).endswith(
        "\n\nConversation so far:\nCaller: I need an appointment.\nYou: Sure, which [interrupted]\nCaller: Friday.")
    for name in ALL_ROW_NAMES:
        if name != BIDI:
            assert "Conversation so far" not in prompt(desired(), make_row(name), history=turns)
    assert "Conversation so far" not in prompt(desired(), make_row(BIDI))


def test_history_keeps_the_newest_turns_within_the_cap() -> None:
    turns = tuple(caller(f"Sentence number {n} of a very long story about a tooth.") for n in range(300))
    section = prompt(desired(), make_row(BIDI), history=turns).partition("Conversation so far:")[2]
    kept = section.strip().splitlines()
    assert kept[-1].startswith("Caller: Sentence number 299 ") and 10 < len(kept) < 300
    assert [line.split()[3] for line in kept] == [str(n) for n in range(300 - len(kept), 300)]
    assert estimate_tokens("Conversation so far:" + section) <= 1_000

    one, = prompt(desired(), make_row(BIDI), history=(caller("word " * 5_000 + "end"),)).partition(
        "Conversation so far:")[2].strip().splitlines()
    assert one.startswith("Caller: ... word") and one.endswith(" end") and estimate_tokens(one) <= 1_000


def test_directives_in_force_are_not_in_the_instructions() -> None:
    """They travel in the state card: the instructions are a rule channel, and some of these texts are untrusted."""
    state = desired(in_force=(Note("tier is gold", trusted=False),), shared_facts={"tier": "gold"})
    assert all("gold" not in prompt(state, make_row(name)) for name in ALL_ROW_NAMES)
