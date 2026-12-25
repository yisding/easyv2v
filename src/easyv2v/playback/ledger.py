"""What the caller has heard, counted in samples."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from easyv2v.models.capabilities import OutputTiming
from easyv2v.types import Confidence, Turn

if TYPE_CHECKING:
    from easyv2v.models.capabilities import Behaviour, Capabilities
    from easyv2v.models.protocol import Transcript
    from easyv2v.transports.protocol import Playhead

_GAP_MS = 200                                              # an anchor that moves further than this: frames are missing
_TAIL_MS = 120                                             # the sound of a word may outlast its transcript time this long
_TAIL_QUIET_MS = 60                                        # ... when this much silence follows
_STEADY_S = 0.01                                           # two reports this close to real-time playback are one stretch
# Speech rates (ms of voice) bound where a word without times can be: hardly any speech is faster or slower than these.
_FAST_CHAR_MS, _FAST_WORD_MS = 50, 250
_SLOW_CHAR_MS, _SLOW_WORD_MS = 100, 400


class Fate(StrEnum):
    PLAYED = "played"; DUCKED = "ducked"; FENCED = "fenced"; FLUSHED = "flushed"; TRIMMED = "trimmed"


@dataclass(frozen=True, slots=True)
class Heard:
    text: str                                       # rounded DOWN to whole transcript pieces
    unheard: str                                    # generated after that, then fenced, flushed or still queued
    ms: int                                         # played duration of the segment
    confidence: Confidence


@dataclass(slots=True)
class _Part:
    """A run of a segment's samples with one fate. A written run also knows where it sits in its playback epoch."""
    fate: Fate
    samples: int
    epoch: int = -1
    start: int = 0                                         # cursor of its first sample


@dataclass(slots=True)
class _Piece:
    text: str
    end_ms: int | None
    interim: bool
    chars: int                                             # of the segment's text up to and with this piece
    words: int
    received: int                                          # samples of the segment that had arrived with it


@dataclass(slots=True)
class _Segment:
    seen_at: float
    received: int = 0
    parts: list[_Part] = field(default_factory=list)       # in the order received; every sample is in at most one
    voiced: list[tuple[int, int]] = field(default_factory=list)            # [from, to) in received samples
    pieces: list[_Piece] = field(default_factory=list)
    base_ms: int | None = None                             # provider time of the first sample
    gap: bool = False                                      # its transcript may belong elsewhere: the anchor jumped
    caller_spoke: bool = False
    ended: bool = False
    broken: bool = False                                   # its connection was lost in mid-sentence
    turn: Turn | None = None                               # kept once nothing about it can change
    ends: list[int] | None = None                          # what _ends() found, until a piece, a sound or its end comes

    @property
    def extent(self) -> int:
        """Where the last voiced sample ends."""
        return self.voiced[-1][1] if self.voiced else 0

    @property
    def text(self) -> str:
        return "".join(piece.text for piece in self.pieces)


@dataclass(slots=True)
class _Epoch:
    written: int = 0
    played: int = 0
    confirmed: int = 0                                     # the highest confirmed report
    steady: list[tuple[int, float, int, float]] = field(default_factory=list)      # (from cursor, at, to cursor, at)
    cut: int | None = None                                 # the segment frozen when the epoch ended


@dataclass(slots=True)
class _Clip:
    epoch: int
    start: int
    total: int
    written: int = 0
    text: str = ""
    seen_at: float = 0.0


class PlaybackLedger:
    """Counts samples, not time. Every model sample gets exactly one Fate. Pure: no clock, no I/O."""
    # A position is a count of samples received since the segment's first one. The samples of a segment meet their fates
    # in the order they were received.
    def received(self, segment: int, samples: int, voiced: bool) -> None:
        seg = self._segment(segment)
        start, seg.received = seg.received, seg.received + samples
        seg.turn = None
        if voiced and samples:
            if seg.voiced and seg.voiced[-1][1] == start:
                start = seg.voiced.pop()[0]
            seg.voiced.append((start, seg.received))
            seg.ends = None

    def written(self, segment: int, samples: int, cursor: int, fate: Fate) -> None:
        # PLAYED or DUCKED
        seg, epoch = self._segment(segment), self._epochs[self._epoch]
        start, epoch.written = epoch.written, max(epoch.written, cursor)
        start = max(start, cursor - samples)
        seg.caller_spoke |= fate is Fate.DUCKED            # we duck because the caller made a sound
        last = seg.parts[-1] if seg.parts else None
        if last and (last.fate, last.epoch, last.start + last.samples) == (fate, self._epoch, start):
            last.samples += samples
        else:
            seg.parts.append(_Part(fate, samples, self._epoch, start))

    def dropped(self, segment: int, samples: int, fate: Fate) -> None:
        # FENCED, FLUSHED, TRIMMED
        seg = self._segment(segment)
        if seg.parts and seg.parts[-1].fate is fate:
            seg.parts[-1].samples += samples
        elif samples:
            seg.parts.append(_Part(fate, samples))

    def __init__(self, caps: Capabilities, behaviour: Behaviour) -> None:
        self._rate = caps.output_formats[0].rate           # until the player names the transport's: see _count_at()
        self._burst = caps.output_timing is OutputTiming.BURST
        self._timed = caps.transcript_times
        self._tail_s = behaviour.transcript_tail_s.value
        self._segments: dict[int, _Segment] = {}
        self._clips: list[tuple[str, _Clip]] = []
        self._epoch = 0
        self._epochs: dict[int, _Epoch] = {0: _Epoch()}
        self._offset: int | None = None                    # provider time minus received time, at the last anchor
        self._last_end_ms = 0
        self._now = 0.0                                    # time of the last report
        self._clock_only = False
        self._amended = 0                                  # the segment the last amend() answered about

    def clip_written(self, clip_id: str, samples: int, cursor: int, total: int) -> None:
        epoch = self._epochs[self._epoch]
        clip = self._clip(clip_id)
        if clip is None or clip.epoch != self._epoch:
            clip = _Clip(self._epoch, cursor - samples, total, seen_at=self._now)
            self._clips.append((clip_id, clip))
        clip.written += samples
        clip.total = total                                 # an upper bound until the last part of the clip was converted
        epoch.written = max(epoch.written, cursor)

    def transcript(self, segment: int, piece: Transcript, rx_ms: int) -> None:
        """`rx_ms`: all model audio received before the segment's onset, silence included. A caller's piece marks that
        the caller spoke during `segment`."""
        seg = self._segment(segment)
        seg.turn = seg.ends = None
        if piece.who == "caller":
            seg.caller_spoke = True
            return
        if seg.pieces and seg.pieces[-1].interim:          # interim text stands until the next piece
            seg.pieces.pop()
        if not piece.text:
            return
        if self._timed and piece.start_ms is not None and seg.base_ms is None:
            seg.base_ms, offset = piece.start_ms, piece.start_ms - rx_ms
            # Missing frames only ever move the anchor forward. A step back is a new provider session.
            restarted = piece.start_ms < self._last_end_ms - _GAP_MS
            seg.gap = self._offset is not None and not restarted and abs(offset - self._offset) > _GAP_MS
            self._offset = offset
        if piece.end_ms is not None:
            self._last_end_ms = piece.end_ms
        before = seg.pieces[-1] if seg.pieces else None
        words = len(piece.text.split())
        if before:
            joined = bool(words) and not before.text[-1:].isspace() and not piece.text[:1].isspace()
            words += before.words - joined
        seg.pieces.append(_Piece(piece.text, piece.end_ms if self._timed else None, piece.replace_tail,
                                 len(piece.text) + (before.chars if before else 0), words, seg.received))

    # ---- the playhead ----
    def advance(self, head: Playhead) -> None:
        # current epoch: monotone, clamped to what was written. Older epoch: ignored
        self._note(head)
        if head.epoch == self._epoch:
            epoch = self._epochs[self._epoch]
            self._move(epoch, max(epoch.played, min(head.cursor, epoch.written)), head.at)
            if head.confirmed:
                epoch.confirmed = max(epoch.confirmed, min(head.cursor, epoch.written))

    def cut(self, head: Playhead) -> Heard:
        # freeze the newest segment at the final head of the epoch that just ended
        """The final head of a clear() is an estimate, so it confirms nothing."""
        self._note(head)
        epoch = self._epochs[self._epoch]
        self._move(epoch, self._clamped(epoch, head), head.at)
        epoch.cut = max(self._segments, default=0)
        self._epoch = max(self._epoch, head.epoch) + 1
        self._epochs[self._epoch] = _Epoch()
        return self.heard(epoch.cut)

    def amend(self, head: Playhead) -> Heard | None:
        # a late report for an ENDED epoch: re-freeze that cut; None if unchanged
        """When the report moved only an older segment of that epoch, the answer is about that one: see `_amended`."""
        epoch = self._epochs.get(head.epoch)
        if epoch is None or epoch.cut is None:
            return None
        inside = sorted({number for number, seg in self._segments.items()
                         if number == epoch.cut or any(part.epoch == head.epoch for part in seg.parts)}, reverse=True)
        before = {number: self.heard(number) for number in inside}
        self._move(epoch, self._clamped(epoch, head), head.at)
        if head.confirmed:
            epoch.confirmed = max(epoch.confirmed, min(head.cursor, epoch.written))
        for number in inside:
            self._segments[number].turn = None
            if (now := self.heard(number)) != before[number]:
                self._amended = number
                return now
        return None

    def clip_confirmed(self, clip_id: str) -> bool:
        # a confirmed report at or past the clip's last sample
        clip = self._clip(clip_id)
        return (clip is not None and clip.written >= clip.total > 0
                and self._epochs[clip.epoch].confirmed >= clip.start + clip.total)

    # ---- what was heard ----
    def heard(self, segment: int | None = None) -> Heard:
        number = max(self._segments, default=0) if segment is None else segment
        seg = self._segments.get(number)
        if seg is None:
            return Heard("", "", 0, Confidence.HIGH)
        reached, played = self._reached(seg)
        count = self._pieces_heard(seg, reached) if played else 0
        return Heard("".join(piece.text for piece in seg.pieces[:count]),
                     "".join(piece.text for piece in seg.pieces[count:]), self._ms(played), self._confidence(seg))

    def clip_heard(self, clip_id: str) -> float:
        # 0.0-1.0 of an app-supplied clip
        """Of its latest playing."""
        clip = self._clip(clip_id)
        return self._clip_played(clip) / clip.total if clip and clip.total else 0.0

    def played_at(self, segment: int, piece_index: int) -> float | None:
        # loop time a transcript piece was played
        """The moment its last sample was played; None while the caller has not heard it."""
        seg = self._segments.get(segment)
        if seg is None or not 0 <= piece_index < len(seg.pieces):
            return None
        reached, played = self._reached(seg)
        if not played or piece_index >= self._pieces_heard(seg, reached):
            return None
        return self._time_of(seg, min(self._ends(seg)[piece_index], reached))

    def untranscribed_ms(self, segment: int, *, played_only: bool = False) -> int:
        # voiced audio with no transcript covering it. REALTIME and AHEAD rows: of what was received.
        # BURST rows (audio arrives far ahead of its transcript): of what has been PLAYED, or of the whole once it ended
        seg = self._segments.get(segment)
        if seg is None:
            return 0
        until = self._reached(seg)[0] if played_only or (self._burst and not seg.ended) else seg.received
        covered = self._covered(seg)
        return self._ms(sum(max(0, min(end, until) - max(start, covered)) for start, end in seg.voiced))

    def turns(self) -> tuple[Turn, ...]:
        """What the voice said and the clips we played, by start time. Caller turns are the session's."""
        found = [self._turn(number, seg) for number, seg in self._segments.items()
                 if seg.pieces or self._reached(seg)[1]]
        for clip_id, clip in self._clips:
            if played := self._clip_played(clip):
                epoch, heard = self._epochs[clip.epoch], self._heard_clip(clip_id, clip)
                over = played == clip.total or epoch.cut is not None
                found.append(Turn("app", heard.text, self._began(epoch, clip.start, clip.seen_at),
                                  self._played_time(epoch, clip.start + played, self._now) if over else None,
                                  heard.unheard, played < clip.total and over, True, heard.confidence))
        return tuple(sorted(found, key=lambda turn: turn.started_at))

    def fates(self, segment: int | None = None) -> dict[Fate, int]:
        """Samples by fate, of one segment or of all model audio. What was written and then cleared is FLUSHED; what is
        written and not yet played counts under the fate it was written with. Queued samples have none yet."""
        counts = dict.fromkeys(Fate, 0)
        for number, seg in self._segments.items():
            for part in seg.parts if segment in (None, number) else ():
                lost = part.samples - self._part_played(part) if self._ended_epoch(part) else 0
                counts[part.fate] += part.samples - lost
                counts[Fate.FLUSHED] += lost
        return counts

    # ---- for the player ----
    def _count_at(self, rate: int) -> None:
        """Samples per second of the transport's output format, which is what every count here is in."""
        self._rate = rate

    def _end(self, segment: int) -> None:
        """No more speech will come in this segment."""
        if segment in self._segments:
            self._segments[segment].ended, self._segments[segment].ends = True, None

    def _break(self, segment: int) -> None:
        """The rest of this sentence was never sent."""
        if segment in self._segments:
            self._segments[segment].broken, self._segments[segment].turn = True, None

    def _begin_clip(self, clip_id: str, text: str, total: int) -> None:
        """From now on `clip_id` means this playing of it: an earlier one proves nothing about it."""
        self._clips.append((clip_id, _Clip(self._epoch, self._written, total, text=text, seen_at=self._now)))

    @property
    def _written(self) -> int:
        """Samples written in the current epoch."""
        return self._epochs[self._epoch].written

    @property
    def _played(self) -> int:
        return self._epochs[self._epoch].played

    def _backlog(self) -> int:
        return self._written - self._played

    def _passed(self, segment: int, position: int, chars: int) -> bool:
        """Is the sample at `position` covered by the first `chars` characters of the transcript? In doubt, no."""
        seg = self._segments[segment]
        count = sum(piece.chars <= chars for piece in seg.pieces)
        if not count:
            return False
        last = seg.pieces[count - 1]
        everything = count == len(seg.pieces)
        if seg.base_ms is None or last.end_ms is None:
            if everything and seg.ended and self._covered(seg) >= seg.extent:
                return True
            return position < self._voiced_position(seg, self._least(last.chars, last.words))
        passed = self._samples(last.end_ms - seg.base_ms)
        if position < passed:
            return True
        tail, quiet = self._samples(_TAIL_MS), self._samples(_TAIL_QUIET_MS)
        return (everything and max(position, seg.extent) <= passed + tail
                and (seg.ended or seg.received - seg.extent >= quiet))

    def _doubt(self, segment: int) -> None:
        """Its text may not be its own: confidence is low from here on."""
        self._segment(segment).gap = True

    def _shortest_s(self, text: str) -> float:
        """Seconds that this text takes to say at the very least."""
        return self._least(len(text), len(text.split())) / self._rate

    def _too_soon(self, segment: int, text: str) -> bool:
        """Is this, as the segment's first text, more than its audio can hold so far?"""
        seg = self._segment(segment)
        voice = sum(end - start for start, end in seg.voiced)
        return not seg.pieces and self._least(len(text), len(text.split())) > voice

    def _overfull(self, segment: int, text: str) -> bool:
        """Would the segment, with this text added, hold more words than its audio can say?"""
        seg = self._segment(segment)
        kept = seg.pieces[:-1] if seg.pieces and seg.pieces[-1].interim else seg.pieces
        chars, words = (kept[-1].chars, kept[-1].words) if kept else (0, 0)
        voice = sum(end - start for start, end in seg.voiced)
        return self._least(chars + len(text), words + len(text.split())) > voice

    def _heard_clip(self, clip_id: str, clip: _Clip | None = None) -> Heard:
        clip = clip or self._clip(clip_id)
        if clip is None:
            return Heard("", "", 0, Confidence.HIGH)
        played, words = self._clip_played(clip), clip.text.split(" ")
        count = len(words)
        if played < clip.total:                            # rounded down, by words and by characters
            share, upto = played / max(1, clip.total), 0
            for count, word in enumerate(words):
                upto += len(word) + 1
                if count + 1 > share * len(words) or upto > share * (len(clip.text) + 1):
                    break
        return Heard(" ".join(words[:count]), " ".join(words[count:]), self._ms(played),
                     Confidence.LOW if self._clock_only else Confidence.MEDIUM if played < clip.total else Confidence.HIGH)

    # ---- positions ----
    def _segment(self, number: int) -> _Segment:
        if number not in self._segments:
            self._segments[number] = _Segment(self._now)
        return self._segments[number]

    def _clip(self, clip_id: str) -> _Clip | None:
        return next((clip for name, clip in reversed(self._clips) if name == clip_id), None)

    def _ms(self, samples: int) -> int:
        return samples * 1000 // self._rate

    def _samples(self, ms: int) -> int:
        return ms * self._rate // 1000

    def _least(self, chars: int, words: int) -> int:
        """Voiced samples that this much text takes at the very least."""
        return self._samples(min(_FAST_CHAR_MS * chars, _FAST_WORD_MS * words))

    def _ended_epoch(self, part: _Part) -> bool:
        return part.epoch >= 0 and part.epoch != self._epoch

    def _part_played(self, part: _Part) -> int:
        return max(0, min(part.samples, self._epochs[part.epoch].played - part.start)) if part.epoch >= 0 else 0

    def _clip_played(self, clip: _Clip) -> int:
        return max(0, min(clip.written, self._epochs[clip.epoch].played - clip.start))

    def _reached(self, seg: _Segment) -> tuple[int, int]:
        """(the position up to which everything was played or trimmed, samples played)."""
        reached = played = 0
        for part in seg.parts:
            done = part.samples if part.fate is Fate.TRIMMED else self._part_played(part)
            reached += done
            played += 0 if part.fate is Fate.TRIMMED else done
            if done < part.samples:
                break
        return reached, played

    def _ends(self, seg: _Segment) -> list[int]:
        """The position at which each piece has been said. In doubt, the later one: heard text is rounded down."""
        if seg.ends is None:
            seg.ends = self._find_ends(seg)
        return seg.ends

    def _find_ends(self, seg: _Segment) -> list[int]:
        last = seg.pieces[-1]
        if seg.base_ms is not None and all(piece.end_ms is not None for piece in seg.pieces):
            return [self._samples((piece.end_ms or 0) - seg.base_ms) for piece in seg.pieces]
        voice = sum(end - start for start, end in seg.voiced)
        ends = []
        for piece in seg.pieces:                           # in proportion, by words or by characters
            share = max(piece.chars / max(1, last.chars), piece.words / max(1, last.words))
            said = math.ceil(voice * share)
            if not seg.ended:                              # the text may be ahead of the audio
                said = max(said, self._least(piece.chars, piece.words))
            ends.append(said)
        run, before = 0, 0                                 # each piece ends after the one before it: one walk over the voice
        for index, said in enumerate(ends):
            while run < len(seg.voiced) and said - before > seg.voiced[run][1] - seg.voiced[run][0]:
                before += seg.voiced[run][1] - seg.voiced[run][0]
                run += 1
            ends[index] = (seg.voiced[run][0] if run < len(seg.voiced) else seg.extent) + said - before
        return ends

    def _pieces_heard(self, seg: _Segment, reached: int) -> int:
        if not seg.pieces:
            return 0
        if seg.ended and not seg.broken and reached >= seg.extent:         # heard to its end: allow for inexact times
            if seg.base_ms is None and not seg.gap:
                return len(seg.pieces)
            if seg.base_ms is None:                        # some of the text may be another's: no more than its voice holds
                voice = sum(end - start for start, end in seg.voiced)
                return sum(self._least(piece.chars, piece.words) <= voice for piece in seg.pieces)
            reached = max(reached, seg.extent + self._samples(_GAP_MS))
        ends = self._ends(seg)
        return next((index for index, end in enumerate(ends) if end > reached), len(ends))

    @staticmethod
    def _voiced_position(seg: _Segment, samples: int) -> int:
        """Where the segment has had this many voiced samples; beyond its extent when it has fewer."""
        for start, end in seg.voiced:
            if samples <= end - start:
                return start + samples
            samples -= end - start
        return seg.extent + samples

    def _covered(self, seg: _Segment) -> int:
        """The position up to which there is a transcript."""
        if not seg.pieces:
            return 0
        last = seg.pieces[-1]
        if seg.base_ms is not None and last.end_ms is not None:
            return self._samples(last.end_ms - seg.base_ms)
        if not self._burst and last.received:
            return last.received
        slow = max(_SLOW_CHAR_MS * last.chars, _SLOW_WORD_MS * last.words)
        return self._voiced_position(seg, self._samples(slow))

    def _confidence(self, seg: _Segment) -> Confidence:
        late = seg.ended and seg.base_ms is not None and self._covered(seg) > seg.extent + self._samples(_GAP_MS)
        if self._clock_only or seg.gap or late or (seg.voiced and not seg.pieces):
            return Confidence.LOW
        anchored = seg.base_ms is not None or not seg.voiced
        return Confidence.HIGH if anchored and not seg.caller_spoke else Confidence.MEDIUM

    # ---- times ----
    def _note(self, head: Playhead) -> None:
        self._now = max(self._now, head.at)
        self._clock_only = head.precision == "clock"

    @staticmethod
    def _clamped(epoch: _Epoch, head: Playhead) -> int:
        return max(epoch.confirmed, min(head.cursor, epoch.written))

    def _move(self, epoch: _Epoch, cursor: int, at: float) -> None:
        if cursor > epoch.played:
            start, began, end, ended = epoch.steady[-1] if epoch.steady else (epoch.played, at, epoch.played, at)
            if epoch.steady and abs(began + (cursor - start) / self._rate - at) <= _STEADY_S:
                epoch.steady[-1] = (start, began, cursor, at)
            else:                                          # it played up to `at` without a break
                began = max(ended if epoch.steady else 0.0, at - (cursor - end) / self._rate)
                epoch.steady.append((end, began, cursor, at))
        epoch.played = cursor

    def _began(self, epoch: _Epoch, cursor: int, default: float) -> float:
        """When the sample at `cursor` started to play."""
        index = bisect.bisect_right(epoch.steady, cursor, key=lambda stretch: stretch[2])
        if index == len(epoch.steady):
            return default
        start, began, _, _ = epoch.steady[index]
        return began + max(0, cursor - start) / self._rate

    def _played_time(self, epoch: _Epoch, cursor: int, default: float) -> float:
        """When the sample before `cursor` had been played."""
        index = bisect.bisect_left(epoch.steady, cursor, key=lambda stretch: stretch[2])
        if index < len(epoch.steady) and epoch.steady[index][0] <= cursor:
            _, began, end, ended = epoch.steady[index]
            return max(began, ended - (end - cursor) / self._rate)
        return epoch.steady[-1][3] if epoch.steady else default

    def _time_of(self, seg: _Segment, position: int) -> float:
        """When the segment had been played up to `position`."""
        at, passed = seg.seen_at, 0
        for part in seg.parts:
            if part.epoch >= 0:
                upto = part.start + min(part.samples, max(0, position - passed))
                at = self._played_time(self._epochs[part.epoch], upto, at)
            passed += part.samples
            if passed >= position:
                break
        return at

    def _turn(self, number: int, seg: _Segment) -> Turn:
        if seg.turn is not None:
            return seg.turn
        reached, played = self._reached(seg)
        heard = self.heard(number)
        cut = any(part.fate in (Fate.FENCED, Fate.FLUSHED) or self._ended_epoch(part) for part in seg.parts)
        over = (seg.ended or cut) and (cut or reached >= seg.extent)
        first = next((part for part in seg.parts if part.epoch >= 0), None)
        started_at = self._began(self._epochs[first.epoch], first.start, seg.seen_at) if first else seg.seen_at
        ended_at = self._time_of(seg, min(reached, seg.extent)) if over else None
        settled = ended_at is not None and self._now >= ended_at + self._tail_s
        turn = Turn("assistant", heard.text, started_at, ended_at, heard.unheard,
                    seg.broken or cut and reached < seg.extent, settled, heard.confidence)
        if settled and seg.ended:
            seg.turn = turn
        return turn
