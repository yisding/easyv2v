"""Text matching: normalising, key words, sentence splitting and the per-language phrase detectors. All pure."""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

LANGUAGE_NAMES: Mapping[str, str] = {
    "ar": "Arabic", "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "fi": "Finnish", "fr": "French", "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "no": "Norwegian", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sv": "Swedish", "th": "Thai", "tr": "Turkish",
    "uk": "Ukrainian", "vi": "Vietnamese", "zh": "Chinese",
}


def has_table(language: str) -> bool:
    # are phrase tables shipped for this language?
    raise NotImplementedError("WP0b")


def normalise(text: str) -> str:
    # case, punctuation, whitespace
    raise NotImplementedError("WP0b")


def number_words_to_digits(text: str, language: str = "en") -> str:
    # 0-99
    raise NotImplementedError("WP0b")


def key_words(text: str, language: str = "en") -> list[str]:
    # numbers, names, long non-stop words
    raise NotImplementedError("WP0b")


def wer(reference: str, hypothesis: str) -> float:
    raise NotImplementedError("WP0b")


def estimate_tokens(text: str) -> int:
    # conservative: never below the true count
    raise NotImplementedError("WP0b")


def sentences(text: str) -> list[str]:
    raise NotImplementedError("WP0b")


def trailing_question(text: str, language: str = "en") -> str | None:
    # the last sentence, if it is a question
    raise NotImplementedError("WP0b")


def strip_tag(text: str, tag: str) -> str:
    # remove our control tag from a caller transcript
    raise NotImplementedError("WP0b")


def did_you_mean(name: str, options: Iterable[str]) -> str | None:
    near = difflib.get_close_matches(name, list(options), n=1)
    return near[0] if near else None


# Phrase detectors, from per-language tables. With no table they return the "nothing found" value.
def is_backchannel(text: str, language: str = "en", *, voice_audible: bool = False) -> bool:
    raise NotImplementedError("WP0b")


def stop_phrase(text: str, language: str = "en", extra: Sequence[str] | None = None) -> Literal["none", "begins", "only"]:
    raise NotImplementedError("WP0b")


def status_question(text: str, language: str = "en") -> bool:
    raise NotImplementedError("WP0b")


def yes_no(text: str, language: str = "en") -> Literal["yes", "no", "unclear"]:
    raise NotImplementedError("WP0b")


def promise_phrase(text: str, language: str = "en") -> str | None:
    raise NotImplementedError("WP0b")


def claim_phrase(text: str, language: str = "en") -> str | None:
    raise NotImplementedError("WP0b")


def correction_marker(text: str, language: str = "en") -> bool:
    raise NotImplementedError("WP0b")


def farewell(text: str, language: str = "en") -> bool:
    raise NotImplementedError("WP0b")


def has_content_word(text: str, language: str = "en") -> bool:
    raise NotImplementedError("WP0b")
