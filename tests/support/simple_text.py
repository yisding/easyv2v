"""Stand-ins for easyv2v.text, English only and deliberately plain: enough for the tests of other packages.

Use the `simple_text` fixture (tests/conftest.py). It fills only what is still a stub, so the real functions take over
when they exist. Do not test text matching against these; tests/leaf does that against the real module."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import pytest

from tests.support.stand_in import fill

_NUMBERS: Mapping[str, str] = {word: str(value) for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen".split())} | {word: str(value * 10) for value, word in enumerate(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_STOP_WORDS = frozenset("about after again could every going other please should still their there these thing think "
                        "those today under wants where which while would".split())
_SMALL_WORDS = frozenset("a an and are at be can do for from have i in is it me my no not of ok okay on or so that the "
                         "this to uh um was we what will with yes you your".split())
_STOP_PHRASES = ("stop", "wait", "hold on", "never mind", "cancel that", "be quiet")
_STATUS = ("done yet", "still there", "how long", "any news", "are you there")
_YES = ("yes", "yeah", "yep", "sure", "please do", "go ahead", "correct")
_NO = ("no", "nope", "don't", "do not", "stop", "cancel")
_PROMISES = ("let me check", "let me look", "i'll check", "i'll book", "one moment")
_CLAIMS = ("i've booked", "i've cancelled", "you're booked", "that's cancelled", "it's done", "i've refunded")
_CORRECTIONS = ("actually", "i mean", "no wait", "sorry", "instead")
_FAREWELLS = ("goodbye", "bye", "have a nice day", "take care")
_BACKCHANNELS = frozenset({"mm-hm", "mhm", "uh-huh", "hmm"})
_BACKCHANNELS_WHILE_AUDIBLE = frozenset({"right", "okay", "ok", "yeah", "sure"})


def has_table(language: str) -> bool:
    return language.split("-")[0] == "en"


def normalise(text: str) -> str:
    kept = re.sub(r"[^\w\s'-]", " ", text.replace("\u2019", "'").lower())
    return " ".join(word.strip("'-") for word in kept.split() if word.strip("'-"))


def number_words_to_digits(text: str, language: str = "en") -> str:
    def digits(found: re.Match[str]) -> str:
        tens, unit = found.group(1), found.group(2)
        return str(int(_NUMBERS[tens.lower()]) + int(_NUMBERS[unit.lower()]))
    words = "|".join(_NUMBERS)
    text = re.sub(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[ -]"
                  r"(one|two|three|four|five|six|seven|eight|nine)\b", digits, text, flags=re.I)
    return re.sub(rf"\b({words})\b", lambda found: _NUMBERS[found.group(1).lower()], text, flags=re.I)


def key_words(text: str, language: str = "en") -> list[str]:
    found: list[str] = []
    starts_sentence = True
    for raw in number_words_to_digits(text, language).split():
        word = normalise(raw)
        name = raw[:1].isupper() and not starts_sentence and word != "i"
        long = len(word) >= 5 and word not in _STOP_WORDS
        if word and word not in found and (name or long or any(char.isdigit() for char in word)):
            found.append(word)
        starts_sentence = raw.endswith((".", "!", "?"))
    return found


def wer(reference: str, hypothesis: str) -> float:
    wanted, said = normalise(reference).split(), normalise(hypothesis).split()
    row = list(range(len(said) + 1))
    for i, word in enumerate(wanted, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(said, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (word != other))
    return row[-1] / len(wanted) if wanted else float(bool(said))


def estimate_tokens(text: str) -> int:
    return (len(text.encode()) + 2) // 3


def sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def trailing_question(text: str, language: str = "en") -> str | None:
    parts = sentences(text)
    return parts[-1] if parts and parts[-1].endswith("?") else None


def strip_tag(text: str, tag: str) -> str:
    return re.sub(rf"\[app {re.escape(tag)}\]\s*", "", text)


def is_backchannel(text: str, language: str = "en", *, voice_audible: bool = False) -> bool:
    said = normalise(text)
    return said in _BACKCHANNELS or (voice_audible and said in _BACKCHANNELS_WHILE_AUDIBLE)


def stop_phrase(text: str, language: str = "en", extra: Sequence[str] | None = None) -> Literal["none", "begins", "only"]:
    said = normalise(text)
    for phrase in (_STOP_PHRASES if extra is None else [normalise(item) for item in extra]):
        if said == phrase:
            return "only"
        if said.startswith(phrase + " "):
            return "begins"
    return "none"


def status_question(text: str, language: str = "en") -> bool:
    return _first(text, _STATUS) is not None


def yes_no(text: str, language: str = "en") -> Literal["yes", "no", "unclear"]:
    said = normalise(text)
    yes, no = _first(said, _YES) is not None, _first(said, _NO) is not None
    if " but " in f" {said} " or yes == no:
        return "unclear"
    return "yes" if yes else "no"


def promise_phrase(text: str, language: str = "en") -> str | None:
    return _first(text, _PROMISES)


def claim_phrase(text: str, language: str = "en") -> str | None:
    return _first(text, _CLAIMS)


def correction_marker(text: str, language: str = "en") -> bool:
    return _first(text, _CORRECTIONS) is not None


def farewell(text: str, language: str = "en") -> bool:
    return _first(text, _FAREWELLS) is not None


def has_content_word(text: str, language: str = "en") -> bool:
    return any(word not in _SMALL_WORDS for word in normalise(text).split())


def _first(text: str, phrases: Sequence[str]) -> str | None:
    said = f" {normalise(text)} "
    return next((phrase for phrase in phrases if f" {phrase} " in said), None)


SAMPLES: Mapping[str, tuple[Any, ...]] = {                 # a harmless call of each function
    "has_table": ("en",), "normalise": ("a",), "number_words_to_digits": ("a",), "key_words": ("a",), "wer": ("a", "a"),
    "estimate_tokens": ("a",), "sentences": ("a",), "trailing_question": ("a",), "strip_tag": ("a", "t"),
    "is_backchannel": ("a",), "stop_phrase": ("a",), "status_question": ("a",), "yes_no": ("a",),
    "promise_phrase": ("a",), "claim_phrase": ("a",), "correction_marker": ("a",), "farewell": ("a",),
    "has_content_word": ("a",),
}


def install(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fill what is still a stub, for one test. Returns the names that were filled."""
    return [name for name, sample in SAMPLES.items()
            if fill(monkeypatch, "easyv2v.text", name, globals()[name], *sample)]
