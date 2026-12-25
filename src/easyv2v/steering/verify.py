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


class Verifier:
    """Evidence windows. Fed by the Core; returns verdicts; never writes receipt state itself.

    `allows` may be set to StageMachine.allows: which tools the voice may call now (None = allowed). It is what makes a
    tool call evidence for a stage check."""
    def __init__(self, row: ModelRow, language: str) -> None:
        self.allows: Callable[[str], str | None] | None = None
        self._language = language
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
        """Open the window of a receipt. Calling it again moves the placement: first at the write, then at the last ack.
        Receipts that left in the same operations are watched with it."""
        for one in (receipt, *getattr(receipt, "_batch", ())):
            if not one.settled:
                self._open(one, placed_at, placed_ms, quiet_line)

    def _open(self, receipt: Receipt, placed_at: float, placed_ms: int | None, quiet_line: bool) -> None:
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
        watch = _Watch(receipt, expect, _is_vague(directive, expect, self._language), placed_at, placed_ms, quiet_line,
                       placed_at + wait_s, gap=gap)
        if expect is not None:
            watch.already_true = any(expect.match(said) for number, speech in self._speech.items()
                                     if (said := self._before(watch, speech, placed_at)))
            if not self._times and expect.polarity == "must" and not expect.match(_NO_WORDS):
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
        if expect is not None and heard and expect.match(heard):
            kind = EvidenceKind.MATCH_HEARD if expect.polarity == "must" else EvidenceKind.VIOLATION
            effect = self._effect(expect, after, now) if by_piece else now
            sure = Confidence.LOW if watch.vague or joined else Confidence.HIGH if by_piece else Confidence.MEDIUM
            evidence = Evidence(kind, effect, heard.strip(), confidence=min(sure, speech.confidence, key=_RANK.index),
                                already_true=watch.already_true)
            if not by_piece:
                watch.receipt._observe(confidence=Confidence.LOW)        # when the words were heard is interpolated
            found.append(self._end(watch, evidence, effect))
            return found
        lost = everything.strip() != heard.strip()
        if expect is not None and lost and expect.match(everything):
            watch.unheard = everything.strip()
        if speech.ended and not joined and number not in watch.used and (speech.ms >= _INTERJECTION_MS or lost):
            watch.used[number] = speech.at
        return found

    @staticmethod
    def _effect(expect: Expect, after: list[_Piece], now: float) -> float:
        """When the piece that completed the match was played."""
        said = ""
        for piece in after:
            if piece.played_at is None or piece.played_at > now:
                continue
            said += piece.text
            if expect.match(said):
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
        """An utterance of the window is under way: wait for its end, up to the hard limit of the window."""
        if watch.expect is None or now >= watch.placed_at + watch.expect.window.seconds:
            return False
        if watch.used:
            return True                                    # its transcript tail is still open
        return any(not speech.ended for number, speech in self._speech.items() if speech.started_at >= watch.placed_at
                   or (self._by_piece(watch) and any(piece.start_ms >= (watch.placed_ms or 0) for piece in speech.pieces))
                   or len(speech.heard + speech.unheard) > watch.known.get(number, sys.maxsize))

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
        if watch.gap:
            found.append(self._verdict(watch, Evidence(EvidenceKind.CHANNEL_GAP, now, watch.gap)))
        elif watch.unheard:
            found.append(self._verdict(watch, Evidence(EvidenceKind.MATCH_UNHEARD, now, watch.unheard)))
        return [*found, self._end(watch, Evidence(EvidenceKind.WINDOW_CLOSED, now))]


_FRAME = ("[task ", "This is the whole result")


def default_check(directive: Directive, language: str) -> Expect | None:
    """How a directive that asks to be spoken is checked when it brings no `expect`. Notes and guides are not."""
    if isinstance(directive, StatusLine | IdleLine | ReofferLine | GreetingLine):
        return any_speech()
    if isinstance(directive, AnswerLine | QuestionLine):   # the envelope around the answer is not something to say
        lines = [line for line in directive.text.split("\n") if not line.startswith(_FRAME)]
        return conveys("\n".join(lines), language=language)
    if isinstance(directive, Tell):
        return conveys(directive.text, language=language)
    if isinstance(directive, Say) and directive.exact == "checked":
        return words_of(directive.line)
    if isinstance(directive, Correct) and directive.clip is None:
        return conveys(directive.text, language=language)
    return None


def _is_vague(directive: Directive, expect: Expect | None, language: str) -> bool:
    if expect is None or directive.expect is not None:
        return False
    if isinstance(directive, StatusLine | IdleLine | ReofferLine):
        return True
    return isinstance(directive, Tell | Correct) and not isinstance(directive, GreetingLine) and (
        not _text.key_words(directive.text, language))
