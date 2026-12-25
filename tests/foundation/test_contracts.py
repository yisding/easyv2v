"""Directives, events and profiles: the data that every component shares."""

from __future__ import annotations

import inspect
import re
from dataclasses import MISSING, FrozenInstanceError, fields, is_dataclass
from typing import Any

import pytest

from easyv2v import events
from easyv2v.audio import formats
from easyv2v.audio.formats import Clip
from easyv2v.errors import EasyV2VError, error
from easyv2v.events import EVENTS, Event, journal_name
from easyv2v.models.capabilities import Behaviour
from easyv2v.profiles import BALANCED, FAST, STRICT, Profile
from easyv2v.steering import directives as d
from easyv2v.steering.receipts import ReceiptState
from easyv2v.types import Strength
from tests.foundation import spec
from tests.support import make_clip, make_row
from tests.support.build import BIDI, LIVE

INTERNAL = (d.ProgressNote, d.StateCard, d.StageNote, d.Retraction, d.AnswerLine, d.QuestionLine, d.StatusLine,
            d.GreetingLine, d.ReofferLine, d.IdleLine, d.StopOrder, d.HeardNote)
PUBLIC = (d.Note, d.Guide, d.Tell, d.Say, d.Silence, d.Correct)


def _all_directives() -> set[type[d.Directive]]:
    return {item for item in vars(d).values()
            if inspect.isclass(item) and issubclass(item, d.Directive) and item is not d.Directive}


# ---- directives ----------------------------------------------------------------------------------------

def test_directive_defaults_kinds_and_prewrapped() -> None:
    assert _all_directives() == {*PUBLIC, *INTERNAL}
    for cls in PUBLIC + INTERNAL:                           # the base defaults, unless the class sets its own below
        one = cls()
        assert (one.key, one.max_wait_s, one.expect, one.otherwise, one.based_on) == (None,) * 5
        assert (one.task_id, one.task_rev, one.work_id, one.work_name) == (None,) * 4
        assert (one.min_strength, one.source) == (Strength.ADVISORY, "app")
        with pytest.raises(FrozenInstanceError):
            one.key = "k"                                   # type: ignore[misc]

    assert {cls: cls().lifetime for cls in PUBLIC} == {
        d.Note: "session", d.Guide: "stage", d.Tell: "once", d.Say: "once", d.Silence: "once", d.Correct: "once"}
    assert {cls: cls().when for cls in PUBLIC} == {
        d.Note: "soon", d.Guide: "soon", d.Tell: "soon", d.Say: "soon", d.Silence: "now", d.Correct: "now"}
    assert {cls: cls().retry for cls in PUBLIC} == {
        d.Note: 0, d.Guide: 0, d.Tell: 1, d.Say: 0, d.Silence: 0, d.Correct: 0}
    say, silence, correct = d.Say("Hello."), d.Silence(), d.Correct("No.")
    assert (say.line, say.exact, say.interruptible, say.replay_of) == ("Hello.", "guaranteed", True, None)
    assert (silence.reason, silence.until) == ("app", "next_onset")
    assert (correct.text, correct.clip) == ("No.", None)
    assert d.Note("x").text == d.Guide("x").text == d.Tell("x").text == "x"     # the text is the one positional argument
    for spoken in (d.AnswerLine, d.QuestionLine, d.StatusLine, d.GreetingLine, d.ReofferLine, d.IdleLine):
        assert spoken("x").retry == 0                       # their owners do the one re-offer themselves

    assert {cls: d.kind_of(cls()) for cls in PUBLIC + INTERNAL} == {
        d.Note: d.Kind.NOTE, d.Guide: d.Kind.GUIDE, d.Tell: d.Kind.TELL, d.Say: d.Kind.SAY,
        d.Silence: d.Kind.SILENCE, d.Correct: d.Kind.CORRECT, d.ProgressNote: d.Kind.NOTE, d.StateCard: d.Kind.NOTE,
        d.HeardNote: d.Kind.NOTE, d.Retraction: d.Kind.GUIDE, d.StageNote: d.Kind.STAGE, d.AnswerLine: d.Kind.ANSWER,
        d.QuestionLine: d.Kind.QUESTION, d.StatusLine: d.Kind.STATUS, d.GreetingLine: d.Kind.GREETING,
        d.ReofferLine: d.Kind.TELL, d.IdleLine: d.Kind.TELL, d.StopOrder: d.Kind.STOP}
    assert set(d.PREWRAPPED) == {d.ProgressNote, d.AnswerLine, d.QuestionLine, d.StatusLine, d.ReofferLine, d.IdleLine,
                                 d.StopOrder, d.HeardNote}


def test_internal_kinds_trust_is_fixed() -> None:
    for cls in (d.AnswerLine, d.QuestionLine):
        assert cls("x").trusted is False
        assert cls("x", trusted=True).trusted is False      # never left to the issuer's judgement
    for trusted in (d.GreetingLine, d.ReofferLine, d.IdleLine, d.StopOrder, d.StatusLine):
        assert trusted("x").trusted is True
    assert d.StatusLine("x", trusted=False).trusted is False            # it quotes a question
    assert d.HeardNote("x").trusted is False
    assert d.HeardNote("x", trusted=True).trusted is True   # it quotes a trusted clip


def test_expect_builders(simple_text: None) -> None:
    assert d.mentions("3 pm", "three").match("Is three all right?")
    assert not d.mentions("3 pm").match("At 4 pm.")
    assert d.matches(r"\border \d+").match("Your order 42 is here")
    assert d.never(d.mentions("refund")).polarity == "must_not"
    assert d.conveys("Your order 42 arrives Tuesday").match("It should arrive on Tuesday, that is order forty two.")
    assert not d.carries(["Thursday", "9:30"]).match("Shall I book Thursday?")
    # a possessive ending is not a different word, in either direction
    assert d.conveys("Call Dana").match("I will ring Dana's office") and d.carries(["Dana's"]).match("Is this Dana?")
    assert not d.conveys("Call Dana").match("I will ring Daniel's office")
    assert not d.words_of("call Dana").match("call Dana's")              # word for word stays word for word
    # an empty value cannot be heard, so it is not asked for; with nothing to check, a word or two is not enough
    assert d.carries(["Thursday", "", " "]).match("Shall I book Thursday?")
    assert d.carries([""]).match("Shall I book it?") and not d.carries([""]).match("Um")
    assert d.any_speech().match("Hello there, welcome") and not d.any_speech().match("Hello")
    assert d.words_of(make_clip("Say exactly this.")).match("say exactly this")
    assert d.judged("polite", lambda heard: "please" in heard).match("yes please")
    assert d.mentions("x").window == d.Window(utterances=1, seconds=15.0)


# ---- events --------------------------------------------------------------------------------------------

def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _listed_events() -> dict[str, dict[str, str]]:
    """Event -> field -> the type the table gives, "" when it leaves it to the naming rule."""
    _, rows = spec.table("Group", after="### 5.14")
    found: dict[str, dict[str, str]] = {}
    for _, cells in rows:
        for name, inside in re.findall(r"`(\w+)\(([^`]*)\)`", cells):
            pieces = re.split(r", (?![^\[]*\])", inside) if inside else []
            found[name] = {piece.partition(":")[0].strip(): piece.partition(":")[2].strip() for piece in pieces}
    return found


NOT_ALWAYS_KNOWN = {"last_voiced_at", "answer_ms", "first_word_ms"}         # every other field must be given


def _obvious_type(name: str) -> set[str]:
    if name.endswith(("_ms", "_s", "_at")):
        return {"float", "float | None"}
    return {"str", "str | None", "int", "bool", "float"}


def test_events_are_frozen_and_named() -> None:
    listed = _listed_events()
    assert len(listed) > 45
    assert {cls.__name__: list(cls.__annotations__) for cls in EVENTS.values()} == {
        name: list(columns) for name, columns in listed.items()}
    assert list(Event.__annotations__) == ["session_id", "seq", "at", "cause", "estimated"]
    for name, cls in EVENTS.items():
        assert is_dataclass(cls) and issubclass(cls, Event) and getattr(events, cls.__name__) is cls
        assert name == journal_name(cls) == _snake(cls.__name__)
        for field, printed in listed[cls.__name__].items():
            declared = str(cls.__annotations__[field]).replace("'", '"')
            if printed.startswith('"'):
                assert declared == "Literal[" + printed.replace(" | ", ", ") + "]", (name, field)
            elif printed:
                assert declared == printed, (name, field)
            else:
                assert declared in _obvious_type(field), (name, field, declared)
        assert not hasattr(cls(**dict.fromkeys(listed[cls.__name__])), "__dict__")
        with pytest.raises(FrozenInstanceError):
            cls(**dict.fromkeys(listed[cls.__name__])).seq = 1
        optional = {field.name for field in fields(cls) if field.default is not MISSING} - set(Event.__annotations__)
        assert all(field in NOT_ALWAYS_KNOWN for field in optional), (name, optional)


def test_event_names_do_not_collide_with_directives_or_checks() -> None:
    checks = {name for name, item in vars(d).items() if inspect.isfunction(item) and item.__module__ == d.__name__}
    assert {"mentions", "matches", "conveys", "carries", "any_speech", "words_of", "never", "judged"} <= checks
    taken = {_snake(cls.__name__) for cls in _all_directives()} | {str(kind) for kind in d.Kind} | checks
    taken |= {str(state) for state in ReceiptState} | {"expect", "window", "directive"}
    assert not taken & set(EVENTS)
    classes = {cls.__name__ for cls in EVENTS.values()}
    exported = __import__("easyv2v")._HOME
    assert not classes & set(exported), "an event class would hide a top-level name"


# ---- profiles ------------------------------------------------------------------------------------------

PROFILE_TABLE = {                                          # 3.4: field -> (row title, printed cells, values)
    "recover_handoffs": ("`recover_handoffs`", ("on", "on", "on"), (True, True, True)),
    "reoffer_unheard": ("`reoffer_unheard`", ("on", "on", "on"), (True, True, True)),
    "confirm_writes": ("`confirm_writes`", ("irreversible", "irreversible", "all writes"),
                       ("irreversible", "irreversible", "all")),
    "hold": ("`hold` / `hold_ms`", ("never / 0", "when_armed / 1,100", "always / 1,100"),
             ("never", "when_armed", "always")),
    "hold_ms": ("`hold` / `hold_ms`", ("never / 0", "when_armed / 1,100", "always / 1,100"), (0, 1_100, 1_100)),
    "hold_timeout": ("`hold_timeout`", ("-", "play", "drop"), (None, "play", "drop")),
    "on_untranscribed": ("`on_untranscribed`", ("report", "armed", "the model row's action"),
                         ("report", "armed", "table")),
    "on_false_claim": ("`on_false_claim`", ("report", "report", "correct"), ("report", "report", "correct")),
    "on_runaway": ("`on_runaway`", ("reopen", "reopen", "rebase"), ("reopen", "reopen", "rebase")),
    "patience": ("`patience`", ("brisk", "normal", "normal"), ("brisk", "normal", "normal")),
}


def test_profiles_match_spec_table() -> None:
    lines = spec.table("", after="### 3.4")[1]
    header = spec.table("", after="### 3.4")[0]
    assert header == ["", "`fast`", "**`balanced`** (default)", "`strict`"]
    profiles = (FAST, BALANCED, STRICT)
    assert [profile.name for profile in profiles] == ["fast", "balanced", "strict"]
    assert {*PROFILE_TABLE, "name"} == {field.name for field in fields(Profile)}
    titles = set()
    for name, (title, printed, values) in PROFILE_TABLE.items():
        row = next(line for line in lines if line[0].startswith(title))
        titles.add(row[0])
        for cell, words, profile, value in zip(row[1:], printed, profiles, values, strict=True):
            assert cell.replace("**", "").startswith(words), (name, cell)
            if value is not None:
                assert getattr(profile, name) == value, (profile.name, name)
    assert {line[0] for line in lines if line[0].startswith("`")} == titles, "a row of the table is not compared"

    # what patience means per model is in the same table: "medium, 120 ms / 500 ms" and "medium, 350 ms / 800 ms"
    live: Behaviour = make_row(LIVE).behaviour
    bidi: Behaviour = make_row(BIDI).behaviour
    for profile, settle, silence in ((FAST, 120, 500), (BALANCED, 350, 800), (STRICT, 350, 800)):
        eagerness: Any = live.eagerness.value
        end_silence: Any = bidi.end_silence_ms.value
        assert eagerness[profile.patience] == "medium"
        assert live.settle_ms.value[profile.patience] == settle
        assert end_silence[profile.patience] == silence


def test_profile_with_checks_names() -> None:
    custom = BALANCED.with_(hold="always")
    assert custom.hold == "always" and custom.recover_handoffs and BALANCED.hold == "when_armed"
    with pytest.raises(EasyV2VError) as raised:
        BALANCED.with_(hold_mss=900)
    assert raised.value.code == "EASYV2V_E107" and "hold_ms" in str(raised.value)


def test_clip_id_and_length() -> None:
    clip = make_clip("one two", id="")
    assert clip.id and clip.id == make_clip("one two").id != make_clip("one three").id
    assert clip.seconds == pytest.approx(0.6)
    assert Clip("x", clip.pcm, clip.format, "named").id == "named"


def test_directives_reexport_clip_and_speaker() -> None:
    """5.1: Clip and Speaker live in audio/formats.py, and steering/directives.py re-exports both at run time."""
    assert d.Clip is formats.Clip and d.Speaker is formats.Speaker


# ---- coded errors ---------------------------------------------------------------------------------------

def test_every_code_of_the_spec_is_registered() -> None:
    """Every code of the table in 5.16 can be built, in its short and its full form. The texts are another package's."""
    _, rows = spec.table("Code", after="### 5.16")
    codes = [code for row in rows for code in row[0].split(" / ")]
    assert len(codes) == len(set(codes)) > 40 and all(re.fullmatch(r"[EW]\d{3}", code) for code in codes)
    for code in codes:
        assert error(code).code == error("EASYV2V_" + code).code == "EASYV2V_" + code
    for used in ("E101", "E102", "E103", "E107", "E110", "W101"):          # the codes the frozen files raise
        assert used in codes
    with pytest.raises((LookupError, ValueError, AssertionError)):
        error("E999")                                       # an unknown code is a bug, not an error for the user


def test_error_takes_message_and_fix_from_the_caller() -> None:
    """The frozen files (models/table.py, models/capabilities.py, profiles.py) pass `message=` and `fix=`, because
    only they know the value and its nearest spelling. Those two replace the registry's text; the rest is context."""
    made = error("E107", name="note_slott", message="behaviour key 'note_slott' does not exist", fix="use 'note_slot'")
    assert (made.code, made.message, made.fix) == (
        "EASYV2V_E107", "behaviour key 'note_slott' does not exist", "use 'note_slot'")
    assert dict(made.context) == {"name": "note_slott"}
    text = str(made)
    assert text.startswith("EASYV2V_E107: behaviour key 'note_slott' does not exist")
    assert "Fix: use 'note_slot'" in text and "easyv2v explain E107" in text
