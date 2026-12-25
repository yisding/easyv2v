"""Directives: what can be asked of a voice, and how compliance is checked."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from enum import StrEnum
from typing import Literal

from easyv2v import text as _text
from easyv2v.audio.formats import Clip as Clip, Speaker as Speaker  # defined in audio/formats.py, re-exported here
from easyv2v.types import Strength

When = Literal["soon", "now"]
Lifetime = Literal["once", "stage", "session"]
Source = Literal["app", "stage", "director", "monitor", "agent", "runtime"]


@dataclass(frozen=True, slots=True)
class Window:
    utterances: int = 1                             # assistant utterances that START after placement
    seconds: float = 15.0                           # hard limit


@dataclass(frozen=True, slots=True)
class Expect:
    """A check over assistant text the caller HEARD. `must_not` can be violated but never proven."""
    label: str
    match: Callable[[str], bool]
    polarity: Literal["must", "must_not"] = "must"
    window: Window = Window()


_CONTENT_SHARE = 0.5                                # conveys: how many of the key words must be heard
_FEW_WORDS = 3                                      # conveys: with no key words, an utterance this long counts


def _canonical(text: str, language: str = "en") -> str:
    """Normalised words with digits for number words, padded so that whole words can be found with `in`."""
    return f" {_text.normalise(_text.number_words_to_digits(text, language))} "


def _loose(text: str, language: str = "en") -> str:
    """_canonical without possessive endings: "Dana's office" carries "Dana"."""
    return re.sub(r"['\u2019]s(?= )", "", _canonical(text, language))


def _same_amount(value: str, said: str) -> bool:
    """Is it a number that was said with other decimals? 49.9 is "49.90"."""
    return re.fullmatch(r" \d+(\.\d+)? ", value) is not None and any(
        re.fullmatch(r"\d+\.\d+", word) and float(word) == float(value) for word in said.split())


def mentions(*phrases: str, window: Window = Window()) -> Expect:
    """Any of the phrases, after text normalisation."""
    def match(heard: str) -> bool:
        said = f" {_text.normalise(heard)} "
        return any(f" {_text.normalise(phrase)} " in said for phrase in phrases)

    return Expect(f"mentions {' or '.join(map(repr, phrases))}", match, window=window)


def matches(pattern: str, *, window: Window = Window()) -> Expect:
    """A regular expression, searched in the heard text as it was transcribed."""
    regex = re.compile(pattern)
    return Expect(f"matches {pattern!r}", lambda heard: regex.search(heard) is not None, window=window)


def conveys(text: str, *, language: str = "en", window: Window = Window()) -> Expect:
    """Every number and name of `text`, and at least half of its other key words, in one utterance. The default for Tell."""
    def match(heard: str) -> bool:
        if _text.clashes(text, heard, language):
            return False
        said = _loose(heard, language)
        keys = {_loose(word, language) for word in _text.key_words(text, language)}
        if not keys:
            return len(said.split()) >= _FEW_WORDS
        values = {_loose(word, language) for word in _text.key_values(text, language)}
        others = keys - values
        return (all(value in said for value in values)
                and sum(key in said for key in others) >= _CONTENT_SHARE * len(others))

    return Expect(f"conveys {text!r}", match, window=window)


def carries(values: Sequence[str], *, language: str = "en", window: Window = Window()) -> Expect:
    """Every value, in one utterance. A value without a word (an empty argument) is skipped; with no value left,
    any utterance of a few words counts, as for conveys()."""
    def match(heard: str) -> bool:
        if _text.clashes(" ".join(values), heard, language):
            return False
        said = _loose(heard, language)
        wanted = [found for found in (_loose(value, language) for value in values) if found.strip()]
        return all(found in said or _same_amount(found, said) for found in wanted) if wanted else len(said.split()) >= _FEW_WORDS

    return Expect(f"carries {', '.join(values)}", match, window=window)


def any_speech(*, min_words: int = 3, window: Window = Window()) -> Expect:
    """Any utterance of at least `min_words` words. The default for a greeting."""
    return Expect("any speech", lambda heard: len(_text.normalise(heard).split()) >= min_words, window=window)


def words_of(line: Clip | str, *, max_wer: float = 0.0, window: Window = Window()) -> Expect:
    """Word for word, within `max_wer`."""
    wanted = line if isinstance(line, str) else line.text

    def match(heard: str) -> bool:
        return _text.wer(_canonical(wanted).strip(), _canonical(heard).strip()) <= max_wer

    return Expect(f"the words {wanted!r}", match, window=window)


def never(inner: Expect) -> Expect:
    """The same check, turned around: a match is a violation."""
    return replace(inner, label=f"never {inner.label}", polarity="must_not")


def judged(label: str, fn: Callable[[str], bool], *, window: Window = Window()) -> Expect:
    """Your own function over the heard text."""
    return Expect(label, fn, window=window)


@dataclass(frozen=True, slots=True, kw_only=True)
class Directive:
    key: str | None = None              # a newer directive of the same class and key supersedes this one
    when: When = "soon"                 # "soon": the delivery engine picks the moment. "now": may cut speech
    lifetime: Lifetime = "once"
    max_wait_s: float | None = None     # longest wait for a moment; None = the slot's cap in the behaviour table
    expect: Expect | None = None        # how compliance is observed; None = never claimed (Tell has its own default)
    retry: int = 0                      # re-sends after FAILED or CUT_OFF
    otherwise: Directive | None = None  # issued when retries are exhausted
    min_strength: Strength = Strength.ADVISORY    # refuse rather than lower below this
    based_on: int | None = None         # caller_rev the author saw; a stale spoken directive is cancelled
    source: Source = "app"
    trusted: bool = True                # False (written by a model or a third party) => never placed on a rule channel
    task_id: str | None = None          # set by the bridge: the delivery engine checks the task revision before writing
    task_rev: int | None = None
    work_id: str | None = None          # set by the bridge: the open provider hand-off id this text may ride on
    work_name: str | None = None        # the function name of that id, where the wire needs it (Gemini)


@dataclass(frozen=True, slots=True)
class Note(Directive):                  # a fact the model should know; normally not spoken
    text: str = ""
    _: KW_ONLY
    lifetime: Lifetime = "session"


@dataclass(frozen=True, slots=True)
class Guide(Directive):                 # how to behave from now on
    text: str = ""
    _: KW_ONLY
    lifetime: Lifetime = "stage"        # "session" when the app has no stages


@dataclass(frozen=True, slots=True)
class Tell(Directive):                  # say this, in your own words
    text: str = ""
    _: KW_ONLY
    retry: int = 1


@dataclass(frozen=True, slots=True)
class Say(Directive):                   # say exactly this
    line: Clip | str = ""
    _: KW_ONLY
    exact: Literal["guaranteed", "checked"] = "guaranteed"
    interruptible: bool = True
    replay_of: str | None = None        # set by the runtime when it replays an after_heard clip


@dataclass(frozen=True, slots=True)
class Silence(Directive):               # stop what the caller is hearing
    reason: str = "app"
    _: KW_ONLY
    when: When = "now"
    until: Literal["next_onset", "resume"] = "next_onset"


@dataclass(frozen=True, slots=True)
class Correct(Directive):               # Silence, then put it right
    text: str = ""
    _: KW_ONLY
    clip: Clip | None = None            # exact replacement speech; required where the model takes no text
    when: When = "now"


# ---- internal kinds, produced by the runtime and the bridge; same queue, same receipts ----------------
@dataclass(frozen=True, slots=True)
class ProgressNote(Note):
    """Silent task progress; coalesced, latest wins per task."""


@dataclass(frozen=True, slots=True)
class StateCard(Note):
    """Stage, shared facts, directives in force and open tasks, after compaction."""


@dataclass(frozen=True, slots=True)
class StageNote(Guide):
    """The full stage note, with the revision it belongs to. It replaces all earlier stage guidance."""


@dataclass(frozen=True, slots=True)
class Retraction(Guide):
    """Withdraws one earlier piece of guidance."""


@dataclass(frozen=True, slots=True)
class AnswerLine(Tell):
    """A finished task's answer (untrusted text, fenced as data)."""
    _: KW_ONLY
    retry: int = 0
    trusted: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "trusted", False)      # fixed: an agent wrote the text


@dataclass(frozen=True, slots=True)
class QuestionLine(Tell):
    """A question to the caller for an approval."""
    _: KW_ONLY
    retry: int = 0
    trusted: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "trusted", False)      # fixed: the text quotes tool arguments


@dataclass(frozen=True, slots=True)
class StatusLine(Tell):
    """The one spoken "still working", built from the ledger. Untrusted when it quotes a question."""
    _: KW_ONLY
    retry: int = 0


@dataclass(frozen=True, slots=True)
class GreetingLine(Tell):
    """What to say at the start; checked with any_speech()."""
    _: KW_ONLY
    retry: int = 0


@dataclass(frozen=True, slots=True)
class ReofferLine(Tell):
    """"If you have not already told the caller ..."; trusted, carries no agent text."""
    _: KW_ONLY
    retry: int = 0


@dataclass(frozen=True, slots=True)
class IdleLine(Tell):
    """The idle prompt; trusted."""
    _: KW_ONLY
    retry: int = 0


@dataclass(frozen=True, slots=True)
class StopOrder(Guide):
    """The constant stop instruction of the silence and correct sequences; trusted."""
    _: KW_ONLY
    lifetime: Lifetime = "once"


@dataclass(frozen=True, slots=True)
class HeardNote(Note):
    """What the caller did or did not hear (not_heard, clip_heard); untrusted unless it quotes a trusted clip."""
    _: KW_ONLY
    trusted: bool = False


class Kind(StrEnum):
    NOTE = "note"; GUIDE = "guide"; STAGE = "stage"; TELL = "tell"; QUESTION = "question"
    ANSWER = "answer"; STATUS = "status"; GREETING = "greeting"; SAY = "say"; SILENCE = "silence"; CORRECT = "correct"
    STOP = "stop_order"


_KINDS: tuple[tuple[type[Directive], Kind], ...] = (       # most specific first
    (StageNote, Kind.STAGE), (StopOrder, Kind.STOP), (AnswerLine, Kind.ANSWER), (QuestionLine, Kind.QUESTION),
    (StatusLine, Kind.STATUS), (GreetingLine, Kind.GREETING), (Note, Kind.NOTE), (Guide, Kind.GUIDE), (Tell, Kind.TELL),
    (Say, Kind.SAY), (Silence, Kind.SILENCE), (Correct, Kind.CORRECT),
)


def kind_of(directive: Directive) -> Kind:
    """ProgressNote, StateCard, HeardNote -> NOTE; Retraction -> GUIDE; StageNote -> STAGE; ReofferLine, IdleLine -> TELL;
    StopOrder -> STOP."""
    for cls, kind in _KINDS:
        if isinstance(directive, cls):
            return kind
    raise TypeError(f"{type(directive).__name__} is not a kind of directive")


PREWRAPPED: tuple[type[Directive], ...] = (ProgressNote, AnswerLine, QuestionLine, StatusLine, ReofferLine, IdleLine,
                                           StopOrder, HeardNote)   # their text is final: lower() adds no wrapper (5.10)
