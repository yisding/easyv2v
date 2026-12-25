"""Everything between model audio and the transport."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

from easyv2v.audio.pcm import apply_gain, rms
from easyv2v.audio.resample import Resampler
from easyv2v.errors import error
from easyv2v.models.capabilities import OutputTiming
from easyv2v.playback.gate import ClaimKind, Gate
from easyv2v.playback.ledger import Fate, PlaybackLedger

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat, Clip
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import AudioOut, GenerationEnded, Transcript
    from easyv2v.playback.gate import Claim
    from easyv2v.playback.ledger import Heard
    from easyv2v.transports.protocol import Playhead, Transport

FRAME_MS = 20
PRODUCING_TAIL_S = 0.25                                    # the model still "produces" this long after its last sound
CLIP_GRACE_S = 5.0                                         # a clip's claim outlives its length by this
HOLD_TIMEOUT_CLAIM_S = 3.0
CLEAN_S = 60.0                                             # this long without an underrun takes back one reserve step
LATE_MS = 40                                               # AHEAD output this late is caught up in the next pause
_EPS = 1e-6                                                # seconds; times are sums of floats


class Edge(StrEnum):
    ONSET = "onset"; OFFSET = "offset"


@dataclass(frozen=True, slots=True)
class Cut:
    at: float; segment: int; heard: Heard; discarded_ms: int; head: Playhead


@dataclass(frozen=True, slots=True)
class PumpReport:
    wrote_ms: int
    underrun: bool
    added_hold_ms: int                              # delay this tick added by an armed hold (not the reserve)
    released_unchecked_ms: int = 0                  # held audio released without a check (hold_timeout="play")
    dropped_unchecked_ms: int = 0                   # held audio dropped without a check (hold_timeout="drop")
    clip_done: str | None = None                    # clip id whose last sample a CONFIRMED report has passed
    clip_stalled: str | None = None                 # clip id whose exclusive claim reached its deadline unconfirmed
    played_onset: int | None = None                 # segment whose first voiced frame was played this tick


@dataclass(slots=True)
class _Speech:
    """What the player remembers about one segment."""
    number: int
    rx_ms: float                                           # model audio received before it, silence included
    onset_at: float
    resumed: bool = False                                  # opened by the resume rule, in mid-sentence
    voiced: bool = False                                   # its first voiced frame has arrived
    ended: bool = False
    written: bool = False                                  # some of it
    sounded: bool = False                                  # its first voiced frame
    held: bool = False                                     # the hold was armed at its onset
    samples: int = 0                                       # received, in the transport's rate
    start_at: float = 0.0                                  # not written before this (the reserve)
    heard_from: float | None = None                        # when its first sample was due: the hold counts from here
    passed: int = 0                                        # characters a hold-mode monitor has passed
    checked: int = 0                                       # as many of them as were really checked


@dataclass(slots=True)
class _Chunk:
    """At most 20 ms of queued model audio, in the transport's format."""
    speech: _Speech
    pcm: bytes
    voiced: bool
    at: float                                              # arrival
    position: int                                          # samples into the segment
    stream_ms: float                                       # place on the model's own output timeline


@dataclass(slots=True)
class _Playing:
    """The clip that is being played. It is converted as it plays: a long one would stop the audio of every call."""
    clip: Clip
    owner: str
    claim: Claim
    mark: str
    converter: Resampler
    total: int                                             # samples in the transport's rate; exact once all is converted
    taken: int = 0                                         # bytes of the clip that were converted
    ready: bytes = b""                                     # converted, not yet written
    written: int = 0                                       # samples

    @property
    def converted(self) -> bool:
        return self.taken >= len(self.clip.pcm)


class Player:
    """Everything between model audio and the transport. Synchronous. Owns the Gate, the ledger and the queue."""
    gate: Gate
    ledger: PlaybackLedger
    def __init__(self, transport: Transport, row: ModelRow, *, model_format: AudioFormat, transport_format: AudioFormat,
                 hold_ms: int, hold_timeout: Literal["play", "drop"] = "play") -> None:
        self.gate = Gate()
        self.ledger = PlaybackLedger(row.capabilities, row.behaviour)
        self.ledger._count_at(transport_format.rate)
        self._transport, self._caps = transport, row.capabilities
        self._timing = row.capabilities.output_timing
        self._in, self._out = model_format, transport_format
        self._resampler = Resampler(model_format, transport_format)
        self._lead_ms = transport.info.lead_ms
        self._hold_ms, self._hold_timeout = hold_ms, hold_timeout
        rules = row.behaviour
        self._gap_ms, self._dip_ms = rules.segment_gap_ms.value, rules.resume_dip_ms.value
        self._reserve, self._step = rules.reserve_ms.value, rules.reserve_step_ms.value
        self._most = max(rules.reserve_max_ms.value, self._reserve)
        self._pre_roll, self._clean_since = self._reserve, 0.0             # ms; grows with underruns
        self._now = 0.0
        # segmentation
        self._speeches: dict[int, _Speech] = {}
        self._segment = 0                                  # newest
        self._current = 0                                  # the one the last audio belonged to
        self._generations: dict[str, int] = {}
        self._open: str | None = None                      # the generation being received
        self._rx_ms = 0.0                                  # all model audio received
        self._quiet_ms = 0.0                               # ... since the last voiced frame
        self._voiced_at: float | None = None
        self._was_producing = False                        # what the last Edge said
        self._resume = False
        self._piece: tuple[int, int, int] | None = None    # (segment, start_ms, end_ms) of the last timed piece
        self._offset: float | None = None                  # provider time minus received time
        self._text_lag: float | None = None                # s: how far a segment's first text came behind its sound
        # playout
        self._queue: deque[_Chunk] = deque()
        self._anchor: float | None = None                  # AHEAD: when stream position 0 is due
        self._skipped = False                              # audio was discarded since: the timeline has a hole
        self._gain = 0.0                                   # of the last sample written
        self._last: _Speech | None = None                  # the segment written last
        self._dry = False                                  # it ran out of audio before it ended
        self._voiced_until = 0                             # cursor after the last voiced sample written
        self._onsets: list[tuple[int, int]] = []           # (segment, cursor) of first voiced frames not yet played
        self._played_onsets: deque[int] = deque()
        self._clip: _Playing | None = None
        self._marks = 0
        self._cuts: dict[int, Cut] = {}                    # by the epoch they ended
        # the hold
        self._holds: set[str] = set()
        self._waiting_since: float | None = None           # the caller hears nothing because of the hold
        self._timed_out: tuple[Claim, int] | None = None   # hold_timeout="drop": the claim, and the segment it dropped
        self._added = self._unchecked = self._dropped = 0.0                # ms, reported by the next tick

    # ---- inputs ----
    def on_audio(self, ev: AudioOut, now: float) -> Edge | None:
        # segments the audio; ONSET/OFFSET of *producing*
        """ONSET at the first voiced frame of every segment, and when speech returns in the same segment after OFFSET."""
        self._now = max(self._now, now)
        step, onset = self._in.bytes_for(FRAME_MS), False
        generation = ev.generation if self._caps.provider_segments else None
        frames = [ev.pcm[at:at + step] for at in range(0, len(ev.pcm), step)]
        loud = [ev.rms > self._caps.silence_floor] * len(frames)
        if len(frames) > 2 and loud[0]:                    # one level for a long chunk hides the pauses in it
            finer = [rms(frame, self._in) > self._caps.silence_floor for frame in frames]
            loud = finer if any(finer) else loud
        for frame, voiced in zip(frames, loud, strict=True):
            onset |= self._receive(frame, voiced, generation)
        if any(loud):
            self._voiced_at = self._now
        producing, before = self.producing, self._was_producing
        self._was_producing = producing
        if onset or (producing and not before and any(loud)):
            return Edge.ONSET
        return Edge.OFFSET if before and not producing else None

    def on_generation_ended(self, ev: GenerationEnded, now: float) -> Edge | None:
        """An interrupted generation is fenced, and nothing newer: a late report cannot take the new answer with it."""
        self._now = max(self._now, now)
        number = self._generations.get(ev.generation)
        if number is None:
            return None
        if ev.reason == "interrupted":
            self.gate.fence(number)
        if self._open == ev.generation:
            if tail := self._resampler._drain():
                self._admit(self._speeches[number], tail, False, self._rx_ms)
            self._open = self._voiced_at = None
        self._end(number)
        if self._was_producing and not self.producing:
            self._was_producing = False
            return Edge.OFFSET
        return None

    def on_transcript(self, ev: Transcript, now: float) -> int:
        # the segment the piece was put in
        """A caller's transcript is taken too: it lowers the confidence in what was heard meanwhile."""
        self._now = max(self._now, now)
        if ev.who == "caller":
            if not self.audible:
                return self._segment
            number = self._last.number if self._last else self._segment
            self.ledger.transcript(number, ev, 0)
            return number
        speech = self._speech_of(ev)
        if speech.voiced and ev.text.strip() and not self.ledger._segment(speech.number).pieces:
            self._text_lag = self._now - speech.onset_at - self.ledger._shortest_s(ev.text)
        rx_ms = speech.rx_ms
        if self._caps.transcript_times and ev.start_ms is not None:
            fresh = self._piece is None or self._offset is None or self._piece[0] != speech.number
            if not speech.voiced and self._offset is not None:
                rx_ms = ev.start_ms - self._offset         # its audio has not arrived: nothing to compare with yet
            elif fresh:
                self._offset = ev.start_ms - rx_ms
            self._piece = (speech.number, ev.start_ms, ev.start_ms if ev.end_ms is None else ev.end_ms)
        # Without times or ids, late text of a fenced sentence may land in the one after it.
        unsure = ev.start_ms is None and ev.generation is None and 1 < speech.number <= self.gate.stale_through + 1 \
            and (speech.resumed or self.ledger._too_soon(speech.number, ev.text))
        self.ledger.transcript(speech.number, ev, round(rx_ms))
        if unsure:
            self.ledger._doubt(speech.number)
        return speech.number

    def on_played(self, head: Playhead) -> Cut | None:
        # an amended Cut when a late report moved an ended epoch's cut
        self._now = max(self._now, head.at)
        cut = self._cuts.get(head.epoch)
        if cut is None:
            self.ledger.advance(head)
            return None
        heard = self.ledger.amend(head)
        if heard is None:
            return None
        less = self._out_ms(cut.head.cursor - head.cursor)
        return Cut(head.at, self.ledger._amended, heard, max(0, round(cut.discarded_ms + less)), head)

    def tick(self, now: float) -> PumpReport:
        # every 20 ms: write while written - played < lead (this epoch)
        self._now = now = max(self._now, now)
        self._follow(self._transport.playhead())
        done = stalled = None
        if self._clip and self.ledger.clip_confirmed(self._clip.clip.id):
            done, self._clip = self._clip.clip.id, None    # its claim stays until it is released or expires
        expired = self.gate.expire(now)
        if self._clip and self._clip.claim in expired:
            stalled = self._clip.clip.id
            self._halt(now)
        if self._pre_roll > self._reserve and now - self._clean_since >= CLEAN_S - _EPS:
            self._pre_roll, self._clean_since = max(self._reserve, self._pre_roll - self._step), now
        wrote, underrun = self._pump(now)
        report = PumpReport(round(self._out_ms(wrote)), underrun, round(self._added), round(self._unchecked),
                            round(self._dropped), done, stalled,
                            self._played_onsets.popleft() if self._played_onsets else None)
        self._added = self._unchecked = self._dropped = 0.0
        return report

    # ---- control: all synchronous, all safe to call in any order ----
    def duck(self, owner: str, now: float, *, db: float = -15.0, ttl_s: float = 2.0) -> Claim:
        return self.gate.claim(ClaimKind.DUCK, owner, now=now, ttl_s=ttl_s, gain_db=db)

    def cut(self, owner: str, now: float) -> Cut:
        # fence newest, purge queue, transport.clear, ledger.cut
        """A clip that is playing ends too, and its claim with it."""
        self.gate.fence(self._segment)
        return self._halt(now)

    def close(self, owner: str, now: float, *, ttl_s: float) -> tuple[Claim, Cut]:
        # cut + CLOSED claim
        claim = self.gate.claim(ClaimKind.CLOSED, owner, now=now, ttl_s=ttl_s)
        return claim, self.cut(owner, now)

    def release(self, claim: Claim) -> None:
        self.gate.release(claim)
        if self._clip and self._clip.claim.id == claim.id:                 # no clip plays without its claim
            self._halt(self._now)

    def play_clip(self, clip: Clip, owner: str, now: float) -> Claim:
        # EXCLUSIVE claim; model audio is fenced meanwhile;
        # the clip's last frame is written with a mark
        converter = Resampler(clip.format, self._out)      # E103 before anything is stopped
        if not clip.pcm:
            raise error("E404", message=f"the clip {clip.id!r} has no audio", clip=clip.id)
        self.cut(owner, now)
        total = len(clip.pcm) // clip.format.sample_width
        if clip.format.rate != self._out.rate:             # at most: the filter ends a little after the last sample
            total = total * self._out.rate // clip.format.rate + self._out.rate * FRAME_MS // 1000
        claim = self.gate.claim(ClaimKind.EXCLUSIVE, owner, now=now, ttl_s=total / self._out.rate + CLIP_GRACE_S)
        self._marks += 1
        self._clip = _Playing(clip, owner, claim, f"clip{self._marks}", converter, total)
        self.ledger._begin_clip(clip.id, clip.text, total)
        return claim

    def stop_clip(self, owner: str, now: float) -> Cut:
        """`heard` is about the clip's own words. With no clip of this owner playing, nothing changes."""
        if self._clip and self._clip.owner == owner:
            clip_id = self._clip.clip.id
            return replace(self._halt(now), heard=self.ledger._heard_clip(clip_id))
        return Cut(now, self._segment, self.heard(), 0, self._transport.playhead())

    def arm_hold(self, owner: str) -> None:
        # engages at the next onset; no deadline
        """An onset reported in this same step still counts, if nothing of it has been written."""
        self._holds.add(owner)
        speech = self._speeches.get(self._current)
        if speech and speech.voiced and speech.onset_at == self._now and not speech.written:
            speech.held = self._hold_ms > 0

    def disarm_hold(self, owner: str) -> None:
        # the last owner out removes the delay in the next silence
        self._holds.discard(owner)

    def pass_text(self, segment: int, chars: int, *, checked: int | None = None) -> None:
        # a hold-mode monitor has passed this much transcript
        """`chars`: counted from the start of the segment's transcript. `checked`: how many of them a check has really seen;
        the rest was let through because its check failed or came too late, and counts as released unchecked."""
        if speech := self._speeches.get(segment):
            speech.passed = max(speech.passed, chars)
            speech.checked = max(speech.checked, chars if checked is None else checked)

    def resume_at_next_dip(self) -> None:
        # the resume rule (6.5): a dip >= resume_dip_ms starts a new segment
        """Rows with provider segments have no dip rule: there the next generation plays."""
        self._resume = not self._generations and 0 < self._current <= self.gate.stale_through

    def fence_before(self, segment: int) -> bool:
        # fence every segment older than this one (6.5, flush_on_server)
        moved = self.gate.fence(segment - 1)
        while self._queue and self._queue[0].speech.number < segment:
            self._drop(self._queue.popleft(), Fate.FLUSHED)
        if self._clip is None and self._last and self._last.number < segment and self.ledger._backlog():
            self._clear(self._now, self._last.number, 0.0)
        return moved

    # ---- read ----
    @property
    def segment(self) -> int:
        # newest segment received
        return self._segment

    @property
    def producing(self) -> bool:
        # model output above the floor within 250 ms, or a generation is open (fenced or not)
        recent = self._voiced_at is not None and self._now - self._voiced_at < PRODUCING_TAIL_S - _EPS
        return self._open is not None or recent

    @property
    def speaking(self) -> bool:
        # producing an UNFENCED segment: the model is saying something the caller may hear
        return self.producing and self._current > self.gate.stale_through

    @property
    def audible(self) -> bool:
        # speaking, or voiced audio is queued or unplayed, or a clip is playing
        stale, played = self.gate.stale_through, self.ledger._played
        return (self.speaking or self._clip is not None or self._voiced_until > played
                or any(chunk.voiced and chunk.speech.number > stale for chunk in self._queue))

    @property
    def hold_armed(self) -> bool:
        return bool(self._holds)

    def heard(self, segment: int | None = None) -> Heard:
        return self.ledger.heard(self._segment if segment is None else segment)

    def untranscribed_ms(self) -> int:
        """Of the segment being received or the one being played, whichever has more."""
        numbers = {self._current, self._last.number if self._last else 0}
        return max(self.ledger.untranscribed_ms(number) for number in numbers)

    # ---- segmentation ----
    def _receive(self, frame: bytes, voiced: bool, generation: str | None) -> bool:
        """One frame of model audio. True when it is the first voiced frame of a segment."""
        pause = self._quiet_ms
        if generation is not None:
            if generation not in self._generations:
                self._start_segment(generation)
            speech = self._speeches[self._generations[generation]]
            if speech.number == self._segment and not speech.ended:
                self._open = generation
        else:
            speech = self._speeches.get(self._segment) or _Speech(0, 0.0, self._now)
            enough = pause >= (self._dip_ms if self._resume else self._gap_ms)
            if voiced and (speech.number == 0 or (speech.voiced and enough)):
                speech = self._start_segment()
        self._current = speech.number
        ms = len(frame) // self._in.sample_width * 1000 / self._in.rate
        stream_ms, self._rx_ms = self._rx_ms, self._rx_ms + ms
        self._quiet_ms = 0.0 if voiced else pause + ms
        onset = voiced and not speech.voiced
        if onset:
            self._on_onset(speech, stream_ms)
        between = generation is None and not voiced and (pause >= self._gap_ms or not speech.voiced)
        self._admit(speech, self._resampler.feed(frame), voiced, stream_ms, between=between)
        if generation is None and speech.voiced and self._quiet_ms >= self._gap_ms:
            self._end(speech.number)                       # one that a transcript opened has not begun yet
        return onset

    def _end(self, number: int) -> None:
        self.ledger._end(number)
        if speech := self._speeches.get(number):
            speech.ended = True

    def _break_off(self) -> None:
        """The connection was lost in the middle of a sentence. What comes next is another one."""
        self.ledger._break(self._current)
        self._quiet_ms = max(self._quiet_ms, self._gap_ms)

    def _start_segment(self, generation: str | None = None) -> _Speech:
        self._end(self._segment)
        self._segment += 1
        speech = self._speeches[self._segment] = _Speech(self._segment, self._rx_ms, self._now, resumed=self._resume)
        self._resume = False
        speech.start_at = self._now + self._pre_roll / 1000
        if generation is not None:
            self._generations[generation] = self._segment
        return speech

    def _on_onset(self, speech: _Speech, stream_ms: float) -> None:
        speech.voiced, speech.onset_at, speech.rx_ms = True, self._now, stream_ms
        speech.held = bool(self._holds) and self._hold_ms > 0
        if not speech.written:
            speech.start_at = self._now + self._pre_roll / 1000
        if self._timed_out:                                # it closed the gate only until the next onset
            self.gate.release(self._timed_out[0])
            self._timed_out = None
        if self._timing is OutputTiming.AHEAD:
            due = None if self._anchor is None else self._anchor + stream_ms / 1000
            if due is None or (due < self._now and not self._queue):
                self._anchor = speech.start_at - stream_ms / 1000

    def _admit(self, speech: _Speech, pcm: bytes, voiced: bool, stream_ms: float, *, between: bool = False) -> None:
        """Queue one frame, or give it its fate at once."""
        number, samples = speech.number, len(pcm) // self._out.sample_width
        if between:                                        # silence between segments is not queued, and is in none
            self.ledger.received(0, samples, False)
            self.ledger.dropped(0, samples, Fate.TRIMMED)
            return
        if self.gate.effective() is not None and speech.voiced:
            self.gate.fence(number)                        # so a released gate reopens at an onset, never mid-sentence
        self.ledger.received(number, samples, voiced)
        chunk = _Chunk(speech, pcm, voiced, self._now, speech.samples, stream_ms)
        speech.samples += samples
        if number <= self.gate.stale_through:
            self.ledger.dropped(number, samples, Fate.FENCED)
            if voiced and self._timed_out and self._timed_out[1] == number:
                self._dropped += self._out_ms(samples)
        elif samples:
            self._queue.append(chunk)

    def _speech_of(self, ev: Transcript) -> _Speech:
        """The segment a piece of the voice's transcript belongs to."""
        if self._caps.provider_segments and ev.generation is not None:
            if ev.generation not in self._generations:
                self._start_segment(ev.generation)
            return self._speeches[self._generations[ev.generation]]
        if not self._segment:
            return self._start_segment()
        newest = self._speeches[self._segment]
        if not self._caps.transcript_times or ev.start_ms is None:
            early = newest.resumed and self.ledger._too_soon(newest.number, ev.text)
            if self._text_lag is not None and newest.voiced and 1 < newest.number <= self.gate.stale_through + 1:
                early |= self._now < newest.onset_at + self._text_lag - _EPS       # sooner than its text can be here
            if early and not self.ledger._overfull(newest.number - 1, ev.text):
                return self._speeches[newest.number - 1]   # a late piece of the sentence that was fenced
            if newest.ended and newest.voiced and ev.text.strip() and self.ledger._overfull(newest.number, ev.text):
                return self._start_segment()               # the next sentence, ahead of its audio
            return newest
        if self._piece is None:
            voiced = [speech for speech in self._speeches.values() if speech.voiced]
            return self._latest(voiced, ev.start_ms) or (voiced[0] if voiced else newest)
        last, start_ms, end_ms = self._piece
        if ev.start_ms < start_ms - self._gap_ms:          # the provider's timeline began again: a new connection
            self._offset = None
            return newest
        later = [speech for speech in self._speeches.values() if speech.number > last and speech.voiced]
        if ev.start_ms - end_ms >= self._gap_ms:           # a pause in the transcript ends a segment, as one in the audio
            if last != self._segment:
                return self._latest(later, ev.start_ms) or (later[0] if later else newest)
            return self._start_segment()
        return self._latest(later, ev.start_ms) or self._speeches[last]

    def _latest(self, speeches: list[_Speech], start_ms: int) -> _Speech | None:
        """The last of these that had begun at this provider time."""
        slack = start_ms + self._gap_ms / 2 - (self._offset or 0.0)
        return next((speech for speech in reversed(speeches) if speech.rx_ms <= slack), None)

    # ---- playout ----
    def _pump(self, now: float) -> tuple[int, bool]:
        """Write until the lead is used or nothing is ready. (samples written, was there a hole in the speech)."""
        wrote, underrun, frame = 0, False, self._out.bytes_for(FRAME_MS)
        while self._out_ms(self.ledger._backlog()) < self._lead_ms:
            if self._clip:
                samples = self._write_clip(self._clip, frame)
            else:
                parts, hole = self._take(now, frame)
                underrun |= hole
                samples = self._write(parts)
            if not samples:
                break
            wrote += samples
        if wrote:
            self._dry = False
        if self._last and not (self._last.ended or self._queue or self.ledger._backlog()):
            self._dry = True
        return wrote, underrun

    def _write_clip(self, playing: _Playing, frame: int) -> int:
        if not self.gate.admits(0, playing.owner):
            return 0
        self._convert(playing, frame)
        pcm, playing.ready = playing.ready[:frame], playing.ready[frame:]
        if not pcm:
            return 0
        ends = playing.converted and not playing.ready
        cursor = self._transport.write(self._ramped(pcm)[0], mark=playing.mark if ends else None)
        samples = len(pcm) // self._out.sample_width
        playing.written += samples
        self.ledger.clip_written(playing.clip.id, samples, cursor, playing.total)
        return samples

    def _convert(self, playing: _Playing, frame: int) -> None:
        """Have more than one frame ready, or everything: the last frame carries the mark, so it must be known as such."""
        source, step = playing.clip.pcm, playing.clip.format.bytes_for(FRAME_MS)
        while len(playing.ready) <= frame and not playing.converted:
            playing.ready += playing.converter.feed(source[playing.taken:playing.taken + step])
            playing.taken += step
            if playing.converted:
                playing.ready += playing.converter._drain()
                playing.total = playing.written + len(playing.ready) // self._out.sample_width

    def _write(self, parts: list[_Chunk]) -> int:
        if not parts:
            return 0
        pcm, fate = self._ramped(b"".join(part.pcm for part in parts))
        cursor = self._transport.write(pcm)
        width = self._out.sample_width
        total = at = len(pcm) // width
        for part in parts:
            samples = len(part.pcm) // width
            begins, at = cursor - at, at - samples
            self.ledger.written(part.speech.number, samples, cursor - at, fate)
            if part.voiced:
                self._voiced_until = cursor - at
                if not part.speech.sounded:
                    part.speech.sounded = True
                    self._onsets.append((part.speech.number, begins))
            part.speech.written, self._last = True, part.speech
        return total

    def _take(self, now: float, frame: int) -> tuple[list[_Chunk], bool]:
        """The next frame of model audio that may be written now, as the parts it is made of."""
        parts: list[_Chunk] = []
        hole = False
        while frame > 0 and self._queue:
            chunk = self._queue[0]
            if not self.gate.admits(chunk.speech.number):
                if chunk.speech.voiced:                    # silence before an onset decides nothing about the segment
                    self.gate.fence(chunk.speech.number)
                self._drop(self._queue.popleft(), Fate.FLUSHED)
                continue
            if self._dry and chunk.voiced and chunk.speech is self._last:
                hole, self._dry, self._clean_since = True, False, now
                self._pre_roll = min(self._most, self._pre_roll + self._step)
                chunk.speech.start_at = now + self._step / 1000            # a little more pre-roll than before
            backlog = self._out_ms(self.ledger._backlog() + sum(map(self._size, parts)))
            if not self._due(chunk, now + backlog / 1000):
                break
            if self._late(chunk, now + backlog / 1000):
                self._drop(self._queue.popleft(), Fate.TRIMMED)
                continue
            if not self._checked(chunk, now, idle=backlog <= 0):
                if chunk.speech.number <= self.gate.stale_through:
                    continue                               # the hold timed out and dropped it
                break
            self._queue.popleft()
            if len(chunk.pcm) > frame:
                rest = replace(chunk, pcm=chunk.pcm[frame:], position=chunk.position + frame // self._out.sample_width)
                self._queue.appendleft(rest)
                chunk.pcm = chunk.pcm[:frame]
            frame -= len(chunk.pcm)
            parts.append(chunk)
        return parts, hole

    def _due(self, chunk: _Chunk, plays_at: float) -> bool:
        if self._timing is OutputTiming.AHEAD and self._anchor is not None:
            if self._skipped:                              # nobody waits out the length of what was cut away
                soonest = max(plays_at, chunk.speech.start_at) - chunk.stream_ms / 1000
                self._anchor, self._skipped = min(self._anchor, soonest), False
            return self._anchor + chunk.stream_ms / 1000 <= plays_at + _EPS
        return chunk.speech.start_at <= self._now + _EPS

    def _late(self, chunk: _Chunk, plays_at: float) -> bool:
        """AHEAD output that is behind its own timeline catches up in the pauses."""
        if self._timing is not OutputTiming.AHEAD or self._anchor is None or chunk.voiced or chunk.speech.held:
            return False
        return plays_at - (self._anchor + chunk.stream_ms / 1000) >= LATE_MS / 1000 - _EPS

    def _checked(self, chunk: _Chunk, now: float, *, idle: bool) -> bool:
        """The hold's delay line: may this frame go, because it was checked or because its time is up?"""
        speech = chunk.speech
        if speech.heard_from is None:
            begins = {OutputTiming.REALTIME: speech.onset_at, OutputTiming.BURST: now}
            speech.heard_from = begins.get(self._timing, now)
        if speech.held and self._holds and chunk.voiced:
            passed = self.ledger._passed(speech.number, chunk.position, speech.passed)
            arrival = max(chunk.at, speech.heard_from + self._out_ms(chunk.position) / 1000)
            waits = now < arrival + self._hold_ms / 1000 - _EPS
            # BURST, AHEAD: the text comes at the pace of speech, so later frames would wait again. The full delay, once.
            if waits and (not passed or self._timing is not OutputTiming.REALTIME):
                if idle and self._waiting_since is None:
                    self._waiting_since = now
                return False
            if not passed and self._hold_timeout == "drop":
                self._time_out(speech, now)
                return False
            if not passed or not self.ledger._passed(speech.number, chunk.position, speech.checked):
                self._unchecked += self._out_ms(self._size(chunk))
        if self._waiting_since is not None:
            self._added += (now - self._waiting_since) * 1000
            self._waiting_since = None
        return True

    def _time_out(self, speech: _Speech, now: float) -> None:
        self.gate.fence(speech.number)
        self._waiting_since = None
        while self._queue and self._queue[0].speech is speech:
            chunk = self._queue.popleft()
            self._dropped += self._out_ms(self._size(chunk)) if chunk.voiced else 0.0
            self._drop(chunk, Fate.FLUSHED)
        if speech.number == self._segment:                 # else the next onset has already come
            claim = self.gate.claim(ClaimKind.CLOSED, "hold:timeout", now=now, ttl_s=HOLD_TIMEOUT_CLAIM_S)
            self._timed_out = claim, speech.number

    def _ramped(self, pcm: bytes) -> tuple[bytes, Fate]:
        before, self._gain = self._gain, self.gate.gain_db()
        fate = Fate.DUCKED if before or self._gain else Fate.PLAYED
        return apply_gain(pcm, self._out, before, self._gain), fate

    # ---- stopping ----
    def _halt(self, now: float) -> Cut:
        """Nothing written or queued so far plays any more."""
        self._now = max(self._now, now)
        flushed = 0
        while self._queue:
            chunk = self._queue.popleft()
            flushed += self._size(chunk)
            self._drop(chunk, Fate.FLUSHED)
        playing, self._clip = self._clip, None
        if playing:
            self.gate.release(playing.claim)
            flushed += playing.total - playing.written
        return self._clear(now, self._segment, self._out_ms(flushed))

    def _clear(self, now: float, segment: int, flushed_ms: float) -> Cut:
        self._follow(self._transport.playhead())
        written = self.ledger._written
        head = self._transport.clear()
        self.ledger.cut(head)
        self._played_onsets.extend(number for number, cursor in self._onsets if cursor < head.cursor)
        self._onsets.clear()
        self._skipped = True
        self._voiced_until, self._dry, self._last, self._waiting_since = 0, False, None, None
        unplayed = self._out_ms(max(0, written - head.cursor))
        self._cuts[head.epoch] = Cut(now, segment, self.heard(segment), round(flushed_ms + unplayed), head)
        return self._cuts[head.epoch]

    def _follow(self, head: Playhead) -> None:
        """Where the transport thinks it is. Only a Played report can confirm anything."""
        if head.epoch > self.ledger._epoch:                # somebody else cleared the transport: count from there
            self.ledger.cut(replace(head, cursor=self.ledger._played, epoch=head.epoch - 1, confirmed=False))
            self._onsets.clear()
            self._voiced_until, self._dry, self._last, self._waiting_since = 0, False, None, None
        self.ledger.advance(replace(head, confirmed=False))
        played = self.ledger._played
        while self._onsets and self._onsets[0][1] < played:
            self._played_onsets.append(self._onsets.pop(0)[0])

    def _drop(self, chunk: _Chunk, fate: Fate) -> None:
        self.ledger.dropped(chunk.speech.number, self._size(chunk), fate)
        self._skipped |= fate is Fate.FLUSHED

    # ---- units ----
    def _size(self, chunk: _Chunk) -> int:
        return len(chunk.pcm) // self._out.sample_width

    def _out_ms(self, samples: int) -> float:
        return samples * 1000 / self._out.rate
