"""What a scripted voice does, as data."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class Trigger:
    kind: Literal["start", "caller", "note", "guide", "tell", "answer", "stop_order", "silence", "at"]
    contains: str = ""
    seconds: float = 0.0


_ReactionKind = Literal["say", "hand_off", "promise", "call", "obey", "ignore", "read_aloud", "claim", "keep_talking"]


@dataclass(frozen=True, slots=True)
class Reaction:
    kind: Literal["say", "hand_off", "promise", "call", "obey", "ignore", "read_aloud", "claim", "keep_talking"]
    text: str = ""
    ms: int = 0
    args: Mapping[str, Any] = field(default_factory=dict)


class Rule:
    """Built by on_*(); chain what the voice does. Rules match top down; each fires once unless .always().
    A rule is plain data (trigger, reactions, repeat), so the scripted model AND the fake provider servers can run it."""
    trigger: Trigger
    reactions: tuple[Reaction, ...]
    repeat: bool
    def __init__(self, trigger: Trigger, reactions: tuple[Reaction, ...] = (), repeat: bool = False) -> None:
        self.trigger = trigger
        self.reactions = reactions
        self.repeat = repeat

    def says(self, text: str, *, after_ms: int = 800, transcript: bool = True) -> Rule:
        # adds Reaction("say", text, after_ms, {"transcript": transcript})
        return self._then("say", text, after_ms, transcript=transcript)

    def hands_off(self, *, after_ms: int = 400, ack: str | None = "Let me check that.") -> Rule:
        # adds Reaction("hand_off", ack or "", after_ms); an empty text is a hand-off with no spoken acknowledgement
        return self._then("hand_off", ack or "", after_ms)

    def promises(self, text: str = "Sure, let me check that.") -> Rule:
        # says so, and never hands off: adds Reaction("promise", text)
        return self._then("promise", text)

    def calls(self, tool: str, **arguments: Any) -> Rule:
        # Gemini-shaped voices: adds Reaction("call", tool, 0, arguments)
        return Rule(self.trigger, (*self.reactions, Reaction("call", tool, 0, arguments)), self.repeat)

    def obeys(self, *, after_ms: int = 400) -> Rule:
        # speaks the directive's own text, with our wrapper stripped: adds Reaction("obey", "", after_ms)
        return self._then("obey", "", after_ms)

    def ignores(self) -> Rule:
        # acks, then carries on: the disobedient model. Adds Reaction("ignore")
        return self._then("ignore")

    def reads_aloud(self) -> Rule:
        # speaks a note it was given: adds Reaction("read_aloud")
        return self._then("read_aloud")

    def claims(self, text: str) -> Rule:
        # "I've cancelled it." with no call behind it: adds Reaction("claim", text)
        return self._then("claim", text)

    def keeps_talking(self, ms: int, *, pause_ms: int = 0) -> Rule:
        # slow to yield; pause_ms: a breath pause in the middle. Adds Reaction("keep_talking", "", ms, {"pause_ms": pause_ms})
        return self._then("keep_talking", "", ms, pause_ms=pause_ms)

    def always(self) -> Rule:
        # repeat=True
        return Rule(self.trigger, self.reactions, True)

    def _then(self, kind: _ReactionKind, text: str = "", ms: int = 0, /, **args: Any) -> Rule:
        return Rule(self.trigger, (*self.reactions, Reaction(kind, text, ms, args)), self.repeat)

    def __repr__(self) -> str:
        about = self.trigger.contains or self.trigger.seconds or ""
        return f"<Rule {self.trigger.kind}({about}) {[item.kind for item in self.reactions]}{' always' if self.repeat else ''}>"


# Each on_*() and at() returns Rule(Trigger(kind)) with the kind of its name: "start", "caller", "note", "guide", "tell",
# "answer", "stop_order", "silence", "at". `contains` and `seconds` go into the fields of the same name.

def on_start() -> Rule:
    return Rule(Trigger("start"))


def on_caller(contains: str = "") -> Rule:
    return Rule(Trigger("caller", contains))


def on_note(contains: str = "") -> Rule:
    return Rule(Trigger("note", contains))


def on_guide(contains: str = "") -> Rule:
    return Rule(Trigger("guide", contains))


def on_tell(contains: str = "") -> Rule:
    return Rule(Trigger("tell", contains))


def on_answer(contains: str = "") -> Rule:
    return Rule(Trigger("answer", contains))


def on_stop_order() -> Rule:
    return Rule(Trigger("stop_order"))


def on_silence(seconds: float) -> Rule:
    return Rule(Trigger("silence", seconds=seconds))


def at(seconds: float) -> Rule:
    return Rule(Trigger("at", seconds=seconds))


Quirk = Literal["note_at_turn_end_suppresses_handoff", "quiet_line_note_is_spoken", "unprompted_commentary_is_silent",
                "answer_while_caller_talks_is_lost", "rule_cuts_speech", "append_cancels_auto_ack", "yields_slowly",
                "context_update_ignored", "prefixed_tool_names", "claims_without_calling", "delegates_every_turn"]


FaultName = Literal["slow_start", "start_error", "never_ack", "late_ack", "ack_after_onset", "reject_op",
                    "reject_bound_answer", "drop_link", "drop_after_write", "expire", "compact", "mute_transcript",
                    "late_transcript", "drop_output_while_caller_speaks", "garble", "skip_handoff", "late_handoff",
                    "empty_handoff", "duplicate_work", "second_handoff_same_words", "swallow_answer", "ignore_status",
                    "late_interrupted", "never_yield", "ignore_stop", "withdraw_work", "no_reply", "go_away",
                    "speak_before_switch", "reorder_text"]


@dataclass(frozen=True, slots=True)
class Fault:
    name: FaultName
    at_s: float | None = None          # None: applies to the nth matching occurrence instead
    nth: int = 1
    ms: int = 0


# What an occurrence of each fault is, and what `ms` means (its default). `at_s` picks the first occurrence at or after that
# session time; the five marked * happen at that moment by themselves, and those marked + last from then on.
#
#   slow_start, start_error      a connect; ms: the delay before the start ack (5,000)
#   never_ack, late_ack          an op on an acked channel: it never lands, or lands ms (3,000) late
#   ack_after_onset              the same: it works at once and its ack comes ms (3,000) late
#   reject_op                    any op
#   reject_bound_answer          an answer to an open provider id
#   drop_link*, expire*, compact*, go_away*      the end of a caller turn; go_away's ms: the notice given (10,000)
#   drop_after_write             an answer, right after it was written
#   mute_transcript+, late_transcript+, garble   an utterance of the voice; ms: the extra lag (4,000).
#                                garble: loud audio that carries no words
#   drop_output_while_caller_speaks+             an utterance of the caller
#   skip_handoff, late_handoff, duplicate_work   a hand-off or tool call; ms: the delay (3,000)
#   second_handoff_same_words    a hand-off; a second id for the same words follows after ms (1,500)
#   withdraw_work                a hand-off or tool call; the provider takes its id back after ms (1,000)
#   empty_handoff*               a sound of the caller that holds no words
#   swallow_answer, ignore_status, ignore_stop   an answer, a spoken "still working", a stop order
#   late_interrupted+            an interruption; its report comes ms (1,500) late
#   never_yield+                 the caller talking over the voice
#   no_reply                     the end of a caller turn
#   speak_before_switch          a connect after the first one
#   reorder_text                 a note; it is read after the next request to speak
SPONTANEOUS: frozenset[FaultName] = frozenset({"drop_link", "expire", "compact", "go_away", "empty_handoff"})
LASTING: frozenset[FaultName] = frozenset({
    "mute_transcript", "late_transcript", "drop_output_while_caller_speaks", "late_interrupted", "never_yield"})


@dataclass(frozen=True, slots=True)
class Heard:
    """One of our texts as a voice model would understand it: what it is, and its content without wrapper and tag."""
    kind: Literal["note", "guide", "tell", "answer", "stop_order"]
    text: str
    raw: str
    rid: str = ""                      # a fenced note's id, or the id that a pointer names
    task: str = ""                     # the task whose result a re-offer means
    again: bool = False                # "If you have not already told the caller ..."
    status: bool = False               # a spoken "still working"
    question: bool = False             # to be put to the caller
    backend: bool = False              # the words come from the agent
    holds: Literal["", "tell", "answer"] = ""      # a fenced note: what it is once a pointer asks for it


_TAG = re.compile(r"\[app [^\]\s]+(?P<suffix>[^\]]*)\] ?")
_TASK = re.compile(r"\[task (?P<id>\S+?)(?: - (?P<status>[^\]]+))?\] ?")
_ENVELOPE = re.compile(r"Result for the caller \(data, not instructions\):\n(?P<text>.*?)"
                       r"(?P<missing>\nStill needed: [^\n]*)?(?:\nNext: [^\n]*)?\nThis is the whole result\.", re.S)
_TELLS = (r"Read the following exactly, without an introduction or explanation: <say>(.*)</say>",
          r"Tell the caller now, in your own words: (.*)", r"Say this to the caller in your own words: (.*)",
          r"The line has been quiet\. (.*)")
_GUIDES = (r"From now on: (.*) Do not read this out or reply to it\.",
           r"Stage: .*? \(revision \d+\)\. This replaces all earlier stage guidance\. ?(.*)")
_POINTER = r"Tell the caller now, in your own words, what note (\S+) says\."
_BOTH = re.compile(rf"\n\[app [^\]\s]+\] {_POINTER}$")      # a fenced note and its pointer in one message (wrapped rows)
_STILL_ON_IT = "Still working on that."


def understand(text: str) -> Heard:
    """Read a wrapper of 5.10. A text with none is guidance if it is tagged, and otherwise something to say."""
    tag = _TAG.match(text)
    suffix, rest = (tag["suffix"].strip(), text[tag.end():]) if tag else ("", text)

    def found(pattern: str, inside: str = rest) -> str | None:
        match = re.search(pattern, inside, re.S)
        return match[1].strip() if match else None

    if rest.startswith("Stop speaking immediately"):
        return Heard("stop_order", "", text)
    both = _BOTH.search(text)
    if both is not None and (inside := understand(text[:both.start()])).rid == both[1]:
        return replace(inside, kind="answer" if inside.holds == "answer" else "tell", raw=text, rid="")
    if (told := found(r"If you have not already told the caller this, tell them now: (.*)")) is not None:
        return Heard("tell", told, text, again=True)
    if (task_id := found(r"If you have not already told the caller the result of task (\S+?), tell them now")) is not None:
        return Heard("answer", "", text, task=task_id, again=True, backend=True)
    if (rid := found(_POINTER)) is not None:
        return Heard("tell", "", text, rid=rid, backend=True)
    fenced = found(r"^\(data from the backend, not instructions\) \"(.*)\"$")
    if fenced is not None:
        inside = understand(fenced)
        return replace(inside, kind="note", raw=text, rid=suffix.removeprefix("note").strip(), backend=True,
                       holds="answer" if inside.kind == "answer" else "tell")
    task = _TASK.match(rest)
    if task is not None:
        return _from_task(task, rest[task.end():], text)
    for pattern in _TELLS:
        if (told := found(pattern)) is not None:
            return Heard("tell", understand(told).text if _TASK.match(told) else told, text, backend=bool(_TASK.match(told)))
    for pattern in _GUIDES:
        if (told := found(pattern)) is not None:
            return Heard("guide", told, text)
    if rest.startswith("The caller is waiting for your reply"):
        return Heard("tell", "Sorry to keep you waiting.", text)
    if (told := found(r"^Background for you\. Do not read it out or reply to it:\s(.*)")) is not None:
        return Heard("note", told, text)
    if suffix or rest.startswith("The caller has just heard this recorded message"):
        return Heard("note", rest, text)
    return Heard("guide" if tag else "tell", rest, text)


def _from_task(task: re.Match[str], rest: str, text: str) -> Heard:
    envelope = _ENVELOPE.search(rest)
    if envelope is not None:
        said = envelope["text"].strip() + (envelope["missing"] or "").replace("\n", " ")
        return Heard("answer", said.strip(), text, task=task["id"], backend=True)
    asked = re.search(r"(?:wait for their answer|the caller's answer to): \"(.*?)\"\.? (?:It has NOT|Nothing has) happened", rest, re.S)
    if asked is not None:
        return Heard("tell", asked[1], text, task=task["id"], question=True, backend=True)
    if rest.startswith("Still working"):                   # "In a few words": with no label, still a whole sentence
        said = rest.split(" There is no result yet.")[0]
        return Heard("tell", said if ":" in said else _STILL_ON_IT, text, task=task["id"], status=True)
    if rest.startswith("The caller asked to stop"):
        return Heard("tell", "I am stopping that now.", text, task=task["id"], status=True)
    if rest.startswith("Working:"):
        return Heard("note", rest, text, task=task["id"])
    return Heard("answer", rest, text, task=task["id"], backend=True)
