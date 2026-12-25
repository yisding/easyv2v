"""Evidence windows over speech the caller heard."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from easyv2v import text as _text
from easyv2v.steering.directives import (
    AnswerLine,
    Correct,
    Expect,
    GreetingLine,
    IdleLine,
    Kind,
    QuestionLine,
    ReofferLine,
    Say,
    StageNote,
    StatusLine,
    Tell,
    Window,
    any_speech,
    carries,
    conveys,
    kind_of,
    words_of,
)
from easyv2v.steering.receipts import Evidence, EvidenceKind, Receipt, Route
from easyv2v.types import Confidence

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.playback.ledger import Heard
    from easyv2v.steering.directives import Directive

_UNACKED_S = 3.0                                    # an unacked channel: "handed over" this long after the write (5.5)
_INTERJECTION_MS = 700                              # shorter speech that was heard whole does not use up a window
_BEFORE_S = 10.0                                    # how far back "it had been said already" looks
_NEAR = 0.5                                         # share of wrong words up to which a miss is "said wrongly"
_NO_WORDS = "zq zq zq zq zq"                        # a check that this passes takes any speech at all
_RANK = (Confidence.LOW, Confidence.MEDIUM, Confidence.HIGH)


@dataclass(frozen=True, slots=True)
class Verdict:
    receipt_id: str
    evidence: Evidence
    opportunity_at: float | None = None
    effect_at: float | None = None
    confidence: Confidence = Confidence.HIGH


@dataclass(slots=True)
class _Piece:
    text: str
    start_ms: int
    arrived_at: float
    played_at: float | None


@dataclass(slots=True)
class _Speech:
    """One assistant utterance, as far as it is known."""
    started_at: float
    heard: str = ""
    unheard: str = ""
    ms: int = 0
    confidence: Confidence = Confidence.HIGH
    ended: bool = False
    at: float = 0.0                                 # the last news about it
    before_link: bool = False                       # it began on an earlier connection
    pieces: list[_Piece] = field(default_factory=list)


@dataclass(slots=True)
class _Watch:
    receipt: Receipt
    expect: Expect | None
    waits: bool                                     # its acknowledgement is still out: nothing said by now answers it
    vague: bool                                     # any speech would do: a match proves little
    placed_at: float
    placed_ms: int | None
    quiet_line: bool
    closes_at: float
    already_true: bool = False
    opportunity: float | None = None
    used: dict[int, float] = field(default_factory=dict)     # utterance -> when it ended
    unheard: str = ""                               # matching words the caller did not hear
    gap: str = ""
    known: dict[int, int] = field(default_factory=dict)      # utterance under way at the placement -> its text by then
    said: dict[int, str] = field(default_factory=dict)       # utterance -> the words heard of it that did not match
    broke: bool = False                             # its check raised, and that was reported


class Verifier:
    """Evidence windows. Fed by the Core; returns verdicts; never writes receipt state itself.

    `allows` may be set to StageMachine.allows: which tools the voice may call now (None = allowed). It is what makes a
    tool call evidence for a stage check."""
    def __init__(self, row: ModelRow, language: str) -> None:
        self.allows: Callable[[str], str | None] | None = None
        self._language = language
        self._nouns_look_like_names = language.lower()[:2] in ("de", "lb")
        self._reads_numbers = _text.has_table(language)    # "tres" is 3 only where the number words are known
        self._times = row.capabilities.transcript_times
        self._tail_s: float = row.behaviour.transcript_tail_s.value
        self._spoken_s: float = row.behaviour.spoken_window_s.value
        self._spoke_s: float = row.behaviour.note_spoke_window_s.value
        self._acks = {Route.FACT: row.capabilities.append_fact.acked, Route.RULE: row.capabilities.append_rule.acked,
                      Route.SPEECH: row.capabilities.request_speech.acked,
                      Route.FACT_THEN_RULE: row.capabilities.append_rule.acked,
                      Route.WORK_ANSWER: row.capabilities.request_speech.acked and row.capabilities.work == "delegation"}
        self._stuck_s: float | None = row.behaviour.stuck_ack_s.value
        self._watches: dict[str, _Watch] = {}
        self._quiet: dict[str, float] = {}                 # handed over on a quiet line, and when: was it read out?
        self._speech: dict[int, _Speech] = {}

    # ---- what the Core reports ----
    def watch(self, receipt: Receipt, *, placed_at: float, placed_ms: int | None, quiet_line: bool) -> None:
        # placed_ms: the ack's end_ms on the provider timeline, where the row has transcript times
        """Open the window of a receipt. Calling it again moves the placement: first at the write, then at the last ack."""
        if receipt.settled:
            return
        directive = receipt.directive
        expect = directive.expect or default_check(directive, self._language)
        waits_for_ack = self._acks.get(receipt.plan.route, False) and not any(
            item.kind is EvidenceKind.ACKED for item in receipt.evidence)
        spoken = kind_of(directive) not in (Kind.NOTE, Kind.GUIDE, Kind.STAGE)
        gap = ""
        if waits_for_ack and self._stuck_s is not None:
            wait_s, gap = self._stuck_s, f"no acknowledgement in {self._stuck_s:g} s"
        elif expect is None:
            wait_s = 0.0 if self._acks.get(receipt.plan.route, False) else _UNACKED_S
            if isinstance(directive, StageNote) and receipt.plan.route is Route.REPLACE:
                wait_s = Window().seconds                  # the next reply or tool call decides (6.10)
        else:
            wait_s = min(expect.window.seconds, self._spoken_s) if spoken and expect.window == Window() else (
                expect.window.seconds)
        watch = _Watch(receipt, expect, waits_for_ack, _takes_anything(expect) and not isinstance(directive, GreetingLine),
                       placed_at, placed_ms, quiet_line, placed_at + wait_s, gap=gap)
        if expect is not None and not waits_for_ack:
            watch.already_true = any(self._match(watch, said) for number, speech in self._speech.items()
                                     if (said := self._before(watch, speech, placed_at)))
            if placed_ms is None and expect.polarity == "must" and not _takes_anything(expect):
                watch.known = {number: len(speech.heard + speech.unheard) for number, speech in self._speech.items()
                               if not speech.ended and not speech.before_link}
        self._watches[receipt.id] = watch
        self._quiet.pop(receipt.id, None)                  # the open window looks for that itself

    def utterance(self, segment: int, heard: Heard, started_at: float, ended: bool, now: float) -> tuple[Verdict, ...]:
        speech = self._speech.setdefault(segment, _Speech(started_at))
        speech.started_at, speech.heard, speech.unheard = started_at, heard.text, heard.unheard
        speech.ms, speech.confidence, speech.ended, speech.at = heard.ms, heard.confidence, ended, now
        said = _text.normalise(heard.text)                 # played text confirms the pieces it consists of
        so_far = ""
        for piece in speech.pieces:
            so_far += piece.text
            if piece.played_at is None and _text.normalise(so_far) and said.startswith(_text.normalise(so_far)):
                piece.played_at = now
        return self._look(now, segment)

    def piece(self, segment: int, text: str, start_ms: int, played_at: float | None, now: float) -> tuple[Verdict, ...]:
        """One transcript piece. `played_at`: when its audio reaches the caller, None while that is not known."""
        speech = self._speech.setdefault(segment, _Speech(now))
        speech.pieces.append(_Piece(text, start_ms, now, played_at))
        speech.at = now
        return self._look(now, segment)

    def tool_call(self, name: str, now: float) -> tuple[Verdict, ...]:
        # a voice-side call: evidence for a stage check (6.10)
        found: list[Verdict] = []
        for watch in list(self._watches.values()):
            if not isinstance(watch.receipt.directive, StageNote) or watch.receipt.plan.route is not Route.REPLACE:
                continue
            refused = self.allows(name) if self.allows is not None else None
            if refused is not None:
                found.append(self._end(watch, Evidence(EvidenceKind.VIOLATION, now, f"called {name}: {refused}")))
            elif watch.expect is None:                     # the reply was a tool call that fits the stage
                found += self._close(watch, now)
        return tuple(found)

    def gap(self, reason: str, now: float) -> None:
        # audio without transcript, missing frames, reconnect
        for watch in self._watches.values():
            if watch.expect is not None:
                watch.gap = watch.gap or reason
        if reason == "reconnect":                          # the next connection counts from 0: all of this was said before
            for speech in self._speech.values():
                speech.before_link = True
                for piece in speech.pieces:
                    piece.start_ms = -1

    def tick(self, now: float) -> tuple[Verdict, ...]:
        # windows that closed by time
        found = list(self._look(now, None))
        for watch in list(self._watches.values()):
            used = sorted(watch.used.values())
            if watch.expect is None:
                done = now >= watch.closes_at or (isinstance(watch.receipt.directive, StageNote) and bool(used))
            else:
                enough = len(used) >= watch.expect.window.utterances
                done = enough and now >= used[watch.expect.window.utterances - 1] + self._tail_s
                done |= now >= watch.closes_at and not self._still_speaking(watch, now)
            if done:
                found += self._close(watch, now)
        for receipt_id in [one for one, placed_at in self._quiet.items() if now - placed_at > self._spoke_s + self._tail_s]:
            del self._quiet[receipt_id]
        for number in [number for number, speech in self._speech.items() if speech.ended and now - speech.at > _BEFORE_S
                       and not any(number in watch.used for watch in self._watches.values())]:
            del self._speech[number]
        return tuple(found)

    def cancel(self, receipt_id: str) -> None:
        """Close the window of a receipt. Whether a note on a quiet line was read out is still looked for: that changes
        no state, and the receipt has usually ended by its acknowledgement before the model could speak."""
        self._watches.pop(receipt_id, None)

    # ---- looking ----
    def _by_piece(self, watch: _Watch) -> bool:
        return self._times and watch.placed_ms is not None

    def _look(self, now: float, segment: int | None) -> tuple[Verdict, ...]:
        """Compare the open windows with what is known about one utterance, or about all of them."""
        found: list[Verdict] = []
        for number, speech in list(self._speech.items()):
            if segment is not None and number != segment:
                continue
            for watch in list(self._watches.values()):
                found += self._compare(watch, number, speech, now)
            found += self._read_out(speech, now)
        return tuple(found)

    def _read_out(self, speech: _Speech, now: float) -> list[Verdict]:
        """Speech that began soon after a note was handed over on a quiet line, once its window had closed."""
        if not (speech.heard or speech.ms):
            return []
        found: list[Verdict] = []
        for receipt_id, placed_at in list(self._quiet.items()):
            if 0.0 <= speech.started_at - placed_at <= self._spoke_s:
                del self._quiet[receipt_id]
                evidence = Evidence(EvidenceKind.SPOKE, now, speech.heard, confidence=Confidence.LOW)
                found.append(Verdict(receipt_id, evidence, speech.started_at, None, Confidence.LOW))
        return found

    def _compare(self, watch: _Watch, number: int, speech: _Speech, now: float) -> list[Verdict]:
        if watch.waits and watch.expect is not None:
            return []                                      # the model has not been given it yet (5.5: the ack places it)
        after = [piece for piece in speech.pieces if watch.placed_ms is not None and piece.start_ms >= watch.placed_ms]
        by_piece = self._by_piece(watch)
        joined = not by_piece and speech.started_at < watch.placed_at
        if by_piece and not after or joined and number not in watch.known:
            return []                                      # nothing of it came after the placement
        found: list[Verdict] = []
        if by_piece:
            heard_at = [piece.played_at for piece in after if piece.played_at is not None and piece.played_at <= now]
            heard = "".join(piece.text for piece in after if piece.played_at is not None and piece.played_at <= now)
            everything = "".join(piece.text for piece in after)
            began = heard_at[0] if heard_at else None
        else:
            skip = watch.known[number] if joined else 0    # of an utterance under way only what came after counts
            heard_at, heard = [], speech.heard[skip:]
            everything = (speech.heard + speech.unheard)[skip:] if joined else f"{speech.heard} {speech.unheard}"
            began = speech.started_at if (speech.heard or speech.ms) and not joined else None
        if began is not None and watch.opportunity is None:
            watch.opportunity = began
            watch.receipt._observe(opportunity=began)
            if watch.expect is None and watch.quiet_line and began - watch.placed_at <= self._spoke_s:
                watch.quiet_line = False
                found.append(self._verdict(watch, Evidence(EvidenceKind.SPOKE, now, heard, confidence=Confidence.LOW)))
        expect = watch.expect
        if expect is not None and heard and self._match(watch, heard):
            kind = EvidenceKind.MATCH_HEARD if expect.polarity == "must" else EvidenceKind.VIOLATION
            effect = self._effect(watch, after, now) if by_piece else now
            sure = Confidence.LOW if watch.vague or joined else Confidence.HIGH if by_piece else Confidence.MEDIUM
            evidence = Evidence(kind, effect, heard.strip(), confidence=min(sure, speech.confidence, key=_RANK.index),
                                already_true=watch.already_true)
            if not by_piece:
                watch.receipt._observe(confidence=Confidence.LOW)        # when the words were heard is interpolated
            found.append(self._end(watch, evidence, effect))
            return found
        watch.said[number] = heard.strip()
        lost = everything.strip() != heard.strip()
        if lost and self._match(watch, everything):
            watch.unheard = everything.strip()
        if speech.ended and not joined and number not in watch.used and (speech.ms >= _INTERJECTION_MS or lost):
            watch.used[number] = speech.at
        return found

    def _match(self, watch: _Watch, said: str) -> bool:
        """The check may be the app's own code. One that raises proves nothing, and it must not stop the other watches."""
        if watch.expect is None:
            return False
        try:
            return bool(watch.expect.match(said))
        except Exception as failure:
            if not watch.broke:
                watch.broke = True
                why = f"the check {watch.expect.label!r} raised {type(failure).__name__}: {failure}"
                watch.gap = watch.gap or why
                if watch.receipt._book is not None:
                    watch.receipt._book._problem(watch.receipt, "check_failed", why)
            return False

    def _effect(self, watch: _Watch, after: list[_Piece], now: float) -> float:
        """When the piece that completed the match was played."""
        said = ""
        for piece in after:
            if piece.played_at is None or piece.played_at > now:
                continue
            said += piece.text
            if self._match(watch, said):
                return piece.played_at
        return now

    def _before(self, watch: _Watch, speech: _Speech, now: float) -> str:
        """What the caller had heard of this utterance shortly before the placement."""
        if now - max(speech.at, speech.started_at) > _BEFORE_S:
            return ""
        if self._by_piece(watch) and speech.pieces:
            return "".join(piece.text for piece in speech.pieces
                           if watch.placed_ms is not None and piece.start_ms < watch.placed_ms)
        return speech.heard if speech.started_at < watch.placed_at else ""

    def _still_speaking(self, watch: _Watch, now: float) -> bool:
        """An utterance of the window is under way, or its words are still to come: wait, up to the window's hard limit."""
        if watch.expect is None or watch.waits or now >= watch.placed_at + watch.expect.window.seconds:
            return False
        if any(now < speech.at + self._tail_s for speech in self._wordless(watch)):
            return True
        if watch.used:
            return True                                    # its transcript tail is still open
        return any(not speech.ended for number, speech in self._speech.items() if speech.started_at >= watch.placed_at
                   or (self._by_piece(watch) and any(piece.start_ms >= (watch.placed_ms or 0) for piece in speech.pieces))
                   or len(speech.heard + speech.unheard) > watch.known.get(number, sys.maxsize))

    def _wordless(self, watch: _Watch) -> list[_Speech]:
        """The utterances that ended after the placement without a transcript, too long to be an interjection."""
        return [speech for speech in self._speech.values() if speech.ended and speech.ms >= _INTERJECTION_MS
                and speech.at > watch.placed_at and not (speech.heard or speech.unheard or speech.pieces)]

    # ---- ending ----
    def _verdict(self, watch: _Watch, evidence: Evidence, effect: float | None = None) -> Verdict:
        return Verdict(watch.receipt.id, evidence, watch.opportunity, effect, evidence.confidence)

    def _end(self, watch: _Watch, evidence: Evidence, effect: float | None = None) -> Verdict:
        self._watches.pop(watch.receipt.id, None)
        return self._verdict(watch, evidence, effect)

    def _close(self, watch: _Watch, now: float) -> list[Verdict]:
        if watch.expect is None and watch.quiet_line and watch.opportunity is None:
            self._quiet[watch.receipt.id] = watch.placed_at
        found = []
        if gap := watch.gap or self._blind(watch):
            found.append(self._verdict(watch, Evidence(EvidenceKind.CHANNEL_GAP, now, gap)))
        elif watch.unheard:
            found.append(self._verdict(watch, Evidence(EvidenceKind.MATCH_UNHEARD, now, watch.unheard)))
        return [*found, self._end(watch, Evidence(EvidenceKind.WINDOW_CLOSED, now, _nearly(watch)))]

    def _blind(self, watch: _Watch) -> str:
        """Why a miss would say nothing about the voice; "" if it does."""
        if watch.expect is None:
            return ""
        if self._wordless(watch):
            return "speech without a transcript"
        if (not self._reads_numbers and watch.expect.polarity == "must" and any(watch.said.values())
                and any(map(str.isdigit, watch.expect.label))):
            return f"a number may have been said in words, which are not known for language {self._language!r}"
        if (self._nouns_look_like_names and watch.expect.label.startswith("conveys ")
                and any(_reworded(_own_words(watch.receipt.directive), said, self._language) for said in watch.said.values())):
            return f"another noun may have been used, and language {self._language!r} writes nouns as names"
        return ""


def _takes_anything(expect: Expect | None) -> bool:
    """Does any speech at all pass this check?"""
    try:
        return expect is not None and expect.polarity == "must" and bool(expect.match(_NO_WORDS))
    except Exception:                                      # the app's own code; _match() reports it
        return False


def _reworded(line: str, said: str, language: str) -> bool:
    """Were all numbers of the line heard, and at least half of its capitalised words?"""
    values = _text.key_values(line, language)
    heard = [value for value in values if carries([value], language=language).match(said)]
    return set(values) - set(heard) <= {value for value in values if not value[0].isdigit()} and 0 < len(values) <= 2 * len(heard)


def _nearly(watch: _Watch) -> str:
    """What was said in the place of the line, if it was close to it."""
    asked = _own_words(watch.receipt.directive)
    if watch.expect is None or watch.expect.polarity == "must_not" or not asked:
        return ""
    off, said = min(((_text.wer(asked, said), said) for said in watch.said.values()), default=(1.0, ""))
    return said if off <= _NEAR else ""


_FRAME = ("[task ", "This is the whole result")


def _own_words(directive: Directive) -> str:
    """The words to say, without the envelope around an answer or a question."""
    if isinstance(directive, Say):
        return directive.line if isinstance(directive.line, str) else directive.line.text
    text = directive.text if isinstance(directive, Tell | Correct) else ""
    if isinstance(directive, AnswerLine | QuestionLine):
        return "\n".join(line for line in text.split("\n") if not line.startswith(_FRAME))
    return text


def default_check(directive: Directive, language: str) -> Expect | None:
    """How a directive that asks to be spoken is checked when it brings no `expect`. Notes and guides are not."""
    if isinstance(directive, StatusLine | IdleLine | ReofferLine | GreetingLine):
        return any_speech()
    if isinstance(directive, Tell):
        return conveys(_own_words(directive), language=language)
    if isinstance(directive, Say) and directive.exact == "checked":
        return words_of(directive.line)
    if isinstance(directive, Correct) and directive.clip is None:
        return conveys(directive.text, language=language)
    return None
