"""Speech sequences: barge-in, silence, correction, clips and untranscribed speech (6.5).

Everything that touches audio happens in the step that decides it."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from easyv2v.audio.formats import Clip
from easyv2v.errors import EasyV2VError
from easyv2v.events import (
    BargeIn,
    ClipPlayed,
    ModelStuck,
    OutputClosed,
    OutputReopened,
    Problem,
    SpeechResumed,
    SpeechUntranscribed,
)
from easyv2v.models.capabilities import OutputTiming
from easyv2v.models.protocol import CancelGeneration, TruncateHistory
from easyv2v.playback.gate import ClaimKind
from easyv2v.prompts import text as wrap
from easyv2v.steering.directives import Correct, Directive, HeardNote, Say, Silence, StopOrder
from easyv2v.steering.planner import APPEND_TOKENS
from easyv2v.steering.receipts import Evidence, EvidenceKind, ReceiptState
from easyv2v.text import estimate_tokens
from easyv2v.types import Confidence, Strength

if TYPE_CHECKING:
    from easyv2v.models.protocol import AudioOut, GenerationEnded
    from easyv2v.playback.gate import Claim
    from easyv2v.playback.ledger import Heard
    from easyv2v.playback.player import Cut
    from easyv2v.session.core import Core
    from easyv2v.steering.receipts import Receipt

DUCK_S = 2.0                                       # the longest duck; also how long we wait for a server's verdict
SILENCE_S, CORRECT_S, RESUME_S = 3.0, 10.0, 30.0   # deadlines of a CLOSED claim (6.5)
_BACKCHANNEL_S = 0.7                               # sustained caller audio after nothing but "mm-hm"
_LOST_WORDS = 3                                    # fewer lost words are not worth a note
_MODEL_QUIET_S = 0.05                              # an ack alone is not a resume signal: the model must also be silent
_TELL_ACK_S = 1.0                                  # a clip's gate waits this long for the ack of "the caller has heard this"
_GUARDED_UTTERANCES = 2                            # after an interrupted verbatim reading
_GUARD_STEP_S, _GUARD_MAX_S = 2.0, 15.0
_VOICED_S = 0.06                                   # the caller still speaks: the last frame with speech is at most this old
_EPS = 1e-9


@dataclass(slots=True)
class _Barge:
    """The caller talks over us and the voice is ducked. Reversible; nobody has been told."""
    began: float
    claim: Claim
    only_backchannel: bool = False


@dataclass(slots=True)
class _Fenced:
    """A barge-in was committed: the model goes on with a sentence that nobody hears."""
    segment: int
    had_text: bool                                 # did the caller say words, or was it only energy?
    resuming: bool = False


@dataclass(slots=True)
class _Closed:
    """The output is closed: a silence, a monitor's block or a correction."""
    owner: str
    claim: Claim
    opened_at: float
    until_resume: bool
    waits_for_ack: bool                            # reopen at an onset after the stop order's ack, else after caller speech
    receipt: Receipt | None = None
    stop: Receipt | None = None
    armed: bool = False                            # the next onset reopens it
    heard: str = ""


@dataclass(slots=True)
class _Correction:
    receipt: Receipt
    phase: Literal["stopping", "rebasing", "fixing", "voicing"] = "stopping"      # voicing: speaker= makes its audio
    stopped: bool = False                          # the stop order is acknowledged, or nobody can be told


@dataclass(slots=True)
class _ClipRun:
    receipt: Receipt
    clip: Clip
    owner: str
    claim: Claim
    interruptible: bool
    playing: bool = True
    spoke: bool = False                            # the caller spoke during a clip that ignores them
    told: Receipt | None = None


class SpeechControl:
    def __init__(self, core: Core) -> None:
        self._core = core
        self._barge: _Barge | None = None
        self._fenced: _Fenced | None = None
        self._closed: _Closed | None = None
        self._correction: _Correction | None = None
        self._clip: _ClipRun | None = None
        self._made: dict[str, Clip | Exception] = {}                 # what speaker= returned for a receipt
        self.clips: dict[str, Clip] = {}                             # every clip this session has played, by id
        # the model's own output, as received
        self._quiet_ms = math.inf
        self._generation: str | None = None
        self._voiced_at = -math.inf
        self._noted = 0                                              # the segment whose lost words the model was told about
        self._onset = 0                                              # the newest unfenced segment
        # the caller
        self._caller_on = False
        self._audible_from: float | None = None                      # since when our output has been audible without a break
        self._spoke_since_generation = False
        # untranscribed speech
        self._alarmed = 0                                            # the segment that raised the last alarm
        self._text_at = 0.0
        self._ended_generation = 0
        self._guarded_through = 0
        self._mute: tuple[Claim, float] | None = None                # the untranscribed guard's claim, and since when

    # ---- what the Core asks ----
    @property
    def playing_clip(self) -> bool:
        return self._clip is not None and self._clip.playing

    @property
    def clip_shields(self) -> bool:
        """A non-interruptible clip plays: the model is fed silence instead of the caller."""
        return self._clip is not None and self._clip.playing and not self._clip.interruptible

    @property
    def _mode(self) -> str:
        return str(self._core.parts.row.behaviour.barge_in.value)

    # ---- the model's output ----
    def before_audio(self, ev: AudioOut, now: float) -> None:
        """Before the player takes the audio: a claim that ends with the next onset must be gone when that onset arrives."""
        core = self._core
        caps, rate = core.parts.row.capabilities, core.model_rate
        if ev.rms <= caps.silence_floor:
            self._quiet_ms += ev.samples * 1000 / rate
            return
        if caps.provider_segments and ev.generation is not None:
            onset = ev.generation != self._generation
            self._generation = ev.generation
        else:
            onset = self._quiet_ms >= core.parts.row.behaviour.segment_gap_ms.value
        self._quiet_ms, self._voiced_at = 0.0, now
        closed = self._closed
        if onset and closed is not None and closed.armed and not closed.until_resume and self._clip is None and (
                self._correction is None or self._correction.phase != "voicing"):
            self._reopen(now)

    def on_onset(self, segment: int, now: float) -> None:
        """An unfenced segment begins."""
        core, player = self._core, self._core.parts.player
        fenced, self._fenced = self._fenced, None
        self._stop_waiting()
        if fenced is not None:
            if fenced.resuming:
                core.emit(SpeechResumed(lost_text=player.heard(fenced.segment).unheard))
            else:
                self._not_heard(fenced.segment, player.heard(fenced.segment))
        if segment <= self._onset:
            return
        self._onset = segment
        if self._mode == "flush_on_server" and self._spoke_since_generation:
            barge, before = self._barge, player.heard(segment - 1)
            if player.fence_before(segment) and (before.unheard.strip() or barge is not None):
                core.interrupted(segment - 1, now)
                core.emit(BargeIn(phase="committed", heard=before.text))
                self._not_heard(segment - 1, before)
            self._end_duck()
        self._spoke_since_generation = False

    def on_assistant_text(self, now: float) -> None:
        self._text_at = now
        if self._mute is not None:
            self._unmute()
            self._core.parts.player.resume_at_next_dip()

    def on_generation_ended(self, ev: GenerationEnded, now: float) -> None:
        core, player = self._core, self._core.parts.player
        ended = next((item.segment for item in reversed(core.utterances.values()) if item.generation == ev.generation), 0)
        if ev.reason != "interrupted":
            self._ended_generation = max(self._ended_generation, ended)
            return
        if ended and ended != player.segment:                        # late: a newer answer is on its way, and stays
            player.fence_before(ended + 1)
            return
        if player.audible or self._barge is not None:
            cut = player.cut("barge_in", now)
            self._end_duck()
            core.on_cut(cut, now)
            core.emit(BargeIn(phase="committed", heard=cut.heard.text))
            self._not_heard(cut.segment, cut.heard)

    # ---- barge-in ----
    def on_caller_voice(self, speaking: bool, now: float) -> None:
        core, behaviour = self._core, self._core.parts.row.behaviour
        self._caller_on = speaking
        if not speaking:
            if self._barge is not None and (self.playing_clip or self._mode != "flush_on_server"):
                self._dismiss()
            if self._fenced is not None:
                core.arm("speech:yield", behaviour.yield_cap_s.value)
                if not self._fenced.had_text:
                    core.arm("speech:noise", behaviour.barge_dismiss_ms.value / 1000)
            return
        self._stop_waiting()
        self._caller_spoke()
        if self._clip is not None and self._clip.playing and not self._clip.interruptible:
            self._clip.spoke = True
        elif core.shell.info.echo != "open" and self._barge is None and core.parts.player.audible:
            self._begin_barge(now)

    def _begin_barge(self, now: float) -> None:
        self._barge = _Barge(now, self._core.parts.player.duck("barge_in", now, ttl_s=DUCK_S))
        self._core.emit(BargeIn(phase="ducked", heard=""))
        self._core.arm("speech:barge", self._patience())

    def _talked_over(self, now: float) -> bool:
        """Did the voice begin while the caller was talking, and do they go on? Then no onset of theirs will tell. Only words
        count: steady noise keeps the voice detector on as well, and must not cut every reply. Words that come soon after
        the voice began may be older than it."""
        core = self._core
        if not self._caller_on or core.shell.info.echo == "open" or not core.parts.player.audible or self.clip_shields:
            return False
        return self._audible_from is not None and (
            now - self._audible_from >= core.parts.row.behaviour.transcript_tail_s.value)

    def on_caller_text(self, small: bool, now: float) -> None:
        if small:
            if self._barge is not None and not self._barge.only_backchannel and (
                    self.playing_clip or self._mode != "flush_on_server"):
                self._barge.only_backchannel = True
                wait = max(self._patience(), _BACKCHANNEL_S)
                self._core.arm("speech:barge", self._barge.began + wait - now)
            return
        self._caller_spoke()
        if self._fenced is not None:
            self._fenced.had_text = True
            self._core.disarm("speech:noise")
        if self._barge is None and self._talked_over(now):
            self._begin_barge(now)
        if self._barge is not None and (self.playing_clip or self._mode in ("duck_then_flush", "cut_and_truncate")):
            self._commit(now, had_text=True)

    def _caller_spoke(self) -> None:
        self._spoke_since_generation = True
        if self._closed is not None and not self._closed.waits_for_ack:
            self._closed.armed = True

    def _patience(self) -> float:
        """How long a duck lasts before it is decided."""
        if self._mode == "flush_on_server" and not self.playing_clip:
            return DUCK_S
        return float(self._core.parts.row.behaviour.barge_confirm_ms.value) / 1000

    def _commit(self, now: float, *, had_text: bool = False) -> None:
        """The caller means it: stop what they hear. The model yields by itself, and no task is touched."""
        core, player = self._core, self._core.parts.player
        if not player.audible:                                       # the voice had finished by itself
            self._dismiss()
            return
        if self.playing_clip:
            heard = self._interrupt_clip(now)
            self._end_duck()
            core.emit(BargeIn(phase="committed", heard=heard))
            return
        cut = player.cut("barge_in", now)
        self._end_duck()
        self._cancel_generation(cut)
        core.on_cut(cut, now)
        core.emit(BargeIn(phase="committed", heard=cut.heard.text))
        self._reading_interrupted(cut)
        if core.parts.row.capabilities.cancel_generation.strength is not Strength.UNSUPPORTED:
            return                                                   # it has stopped: there is nothing to wait for
        self._fenced = _Fenced(cut.segment, had_text)
        if not self._caller_on:
            core.arm("speech:yield", core.parts.row.behaviour.yield_cap_s.value)

    def _dismiss(self) -> None:
        self._end_duck()
        self._core.emit(BargeIn(phase="dismissed", heard=""))

    def _end_duck(self) -> None:
        if self._barge is not None:
            self._core.parts.player.release(self._barge.claim)
            self._barge = None
            self._core.disarm("speech:barge")

    def _stop_waiting(self) -> None:
        self._core.disarm("speech:yield")
        self._core.disarm("speech:noise")

    def _resume_speech(self, *, noise: bool) -> None:
        """The model did not yield: it is saying something it believes is heard. Let it through at its next breath."""
        core, player = self._core, self._core.parts.player
        if self._fenced is None or not player.producing or core.parts.row.capabilities.provider_segments:
            return                                                   # it yielded, or its next generation plays anyway
        if player.untranscribed_ms() > core.parts.row.behaviour.untranscribed_alarm_s.value * 1000:
            core.arm("speech:yield", 0.5)
            return
        if not self._fenced.resuming:
            self._fenced.resuming = True
            player.resume_at_next_dip()
            if noise:
                core.emit(BargeIn(phase="dismissed", heard=""))

    def _cancel_generation(self, cut: Cut) -> None:
        core = self._core
        if core.parts.row.capabilities.cancel_generation.strength is Strength.UNSUPPORTED:
            return
        utterance = core.utterances.get(cut.segment)
        core.submit(CancelGeneration(core.new_id("op_")))
        if utterance is not None and utterance.generation is not None:
            core.submit(TruncateHistory(core.new_id("op_"), utterance.generation, cut.heard.ms))

    def _not_heard(self, segment: int, heard: Heard, *, always: bool = False) -> None:
        """Tell the model, once, where the caller stopped hearing it. A truncating model knows already."""
        caps = self._core.parts.row.capabilities
        if segment <= self._noted or not heard.text.strip() or caps.append_fact.strength is Strength.UNSUPPORTED or caps.cancel_generation.strength is not Strength.UNSUPPORTED:
            return
        lost = heard.unheard.split()
        if (always and lost) or (len(lost) >= _LOST_WORDS and heard.confidence is not Confidence.LOW):
            self._noted = segment
            self._issue_not_heard(heard.text)

    def _issue_not_heard(self, heard: str) -> None:
        quoted = self._fitting(heard, lambda text: wrap.not_heard(self._core.tag, text), head=False)
        self._core.issue(HeardNote(quoted, key="not_heard", lifetime="once", source="runtime"))

    def _fitting(self, text: str, wrapped: Callable[[str], str], *, head: bool) -> str:
        """The wrapper around a quotation. Where the row limits an append (E406) a long one is shortened: it keeps its last
        words, and with `head` as many of its first ones."""
        caps, words = self._core.parts.row.capabilities, text.split()
        limited = caps.append_limit_tokens or caps.append_rule.max_tokens or caps.append_fact.max_tokens
        whole = wrapped(text.strip())
        if not limited or estimate_tokens(whole) <= APPEND_TOKENS:
            return whole

        def quote(kept: int) -> str:
            first = kept // 2 if head else 0
            return wrapped(" ".join([*words[:first], "...", *words[len(words) - (kept - first):]]))
        low, high = 0, len(words) - 1
        while low < high:                                            # the most words that fit
            middle = (low + high + 1) // 2
            low, high = (middle, high) if estimate_tokens(quote(middle)) <= APPEND_TOKENS else (low, middle - 1)
        return quote(low)

    def _reading_interrupted(self, cut: Cut) -> None:
        """An interrupted verbatim reading is the one known trigger of speech without a transcript."""
        reading = any(isinstance(receipt.directive, Say) and receipt.directive.exact == "checked"
                      and receipt.state in (ReceiptState.SENT, ReceiptState.ACKED)
                      for receipt in self._core.parts.receipts.open_receipts())
        if reading:
            self._guarded_through = cut.segment + _GUARDED_UTTERANCES

    # ---- silence ----
    def silence(self, owner: str, now: float, *, receipt: Receipt | None = None, ttl_s: float = SILENCE_S) -> Cut | None:
        """Steps 1-5: close, record, and tell the model where it can be told."""
        core, player, old = self._core, self._core.parts.player, self._closed
        directive = receipt.directive if receipt is not None else None
        until_resume = isinstance(directive, Silence) and directive.until == "resume"
        if old is not None and old.until_resume:                     # what the app closed stays closed until it says so
            owner, until_resume = old.owner, True
        self._interrupt_clip(now, why="the output was silenced")
        speaking = player.producing or player.audible
        claim, cut = player.close(owner, now, ttl_s=RESUME_S if until_resume else ttl_s)
        if old is not None:
            player.release(old.claim)
        self._end_duck()
        self._stop_waiting()
        self._fenced = None
        if self._correction is not None and self._correction.receipt is not receipt:
            ended, self._correction = self._correction, None
            core.parts.receipts.close(ended.receipt.id, ReceiptState.CANCELLED, "the output was silenced again", now)
        core.on_cut(cut, now)
        self._reading_interrupted(cut)
        caps = core.parts.row.capabilities
        rules = caps.append_rule.strength is not Strength.UNSUPPORTED
        cancels = caps.cancel_generation.strength is not Strength.UNSUPPORTED
        if isinstance(directive, Silence) and receipt is not None:
            core.parts.receipts.record(receipt.id, Evidence(
                EvidenceKind.SILENCED, now, "" if rules or cancels else "this model cannot be told to stop",
                core.shell.info.precision))
        self._closed = _Closed(owner, claim, now, until_resume, waits_for_ack=rules, receipt=receipt, armed=cancels,
                               heard=cut.heard.text)
        core.emit(OutputClosed(owner=owner, heard=cut.heard.text))
        if speaking:
            self._cancel_generation(cut)
        if rules and not core.closing:
            self._closed.stop = core.issue(StopOrder(wrap.stop_order(core.tag), when="now", source="runtime"))
            self._stop_moved(self._closed.stop)
        if rules or not isinstance(directive, Correct):              # else the fix itself says what was heard
            self._not_heard(cut.segment, cut.heard, always=True)
        return cut

    def resume(self, now: float) -> None:
        """steer.resume(). Speech that began while the output was closed stays fenced."""
        if self._closed is not None:
            self._reopen(now)

    def _reopen(self, now: float) -> None:
        closed, self._closed = self._closed, None
        if closed is None:
            return
        core = self._core
        core.parts.player.release(closed.claim)
        if isinstance(closed.receipt and closed.receipt.directive, Silence) and closed.receipt is not None and (
                not closed.waits_for_ack and core.parts.row.capabilities.cancel_generation.strength is Strength.UNSUPPORTED):
            core.parts.receipts.record(closed.receipt.id, Evidence(
                EvidenceKind.SILENCED, now,
                f"silenced {(now - closed.opened_at) * 1000:.0f} ms; this model cannot be told to stop",
                core.shell.info.precision))
        core.emit(OutputReopened(owner=closed.owner))
        if self._correction is not None and self._correction.phase == "fixing":
            self._correction = None
            core.disarm("speech:runaway")

    def _stop_moved(self, stop: Receipt) -> None:
        """The stop order was acknowledged, or will never be."""
        closed = self._closed
        if closed is None or closed.stop is not stop:
            return
        if stop.state is ReceiptState.ACKED or stop.unknown:
            if self._correction is None:
                closed.armed = True
            else:
                self._correction.stopped = True
        elif stop.settled:                                           # refused or lost: wait for the caller instead
            closed.waits_for_ack = False
            if self._correction is not None:
                self._correction.stopped = True

    # ---- correct ----
    def correct(self, receipt: Receipt, now: float) -> None:
        core, closed = self._core, self._closed
        behaviour = core.parts.row.behaviour
        if self._correction is not None:
            old, self._correction = self._correction, None
            core.parts.receipts.close(old.receipt.id, ReceiptState.CANCELLED, f"replaced by the correction {receipt.id}", now)
        if closed is not None and closed.opened_at == now and closed.owner.startswith("monitor:"):
            closed.receipt, closed.armed = receipt, False            # the block has just done steps 1-5 for us
            self._correction = _Correction(receipt)
            if closed.stop is not None:
                self._stop_moved(closed.stop)
        else:
            self._correction = _Correction(receipt)
            self.silence(f"correct:{receipt.id}", now, receipt=receipt, ttl_s=CORRECT_S)
        closed, correction = self._closed, self._correction
        assert closed is not None and correction is not None
        directive = receipt.directive
        if isinstance(directive, Correct) and directive.clip is not None:        # exact: our own audio, and at once
            if not directive.clip.pcm:                               # the output stays closed until the audio is made
                correction.phase = "voicing"
                self.say(receipt, now)
                return
            self._correction = None
            self._start_clip(receipt, directive.clip, True, now)
        elif closed.stop is None or closed.stop.settled and not closed.stop.unknown:
            self._fix(now)                                           # nothing to wait for: the fix itself interrupts
        else:
            core.arm("speech:runaway", behaviour.runaway_after_s.value)
            if behaviour.stuck_ack_s.value is not None and not correction.stopped:
                core.arm("speech:stuck", behaviour.stuck_ack_s.value)

    def _fix(self, now: float) -> None:
        """Step 5: the correction itself, on the channel that `correction_via` names."""
        core, correction, closed = self._core, self._correction, self._closed
        if correction is None:
            return
        correction.phase = "fixing"
        core.disarm("speech:stuck")
        directive: Directive = correction.receipt.directive
        rules = core.parts.row.capabilities.append_rule.strength is not Strength.UNSUPPORTED
        if closed is not None and closed.heard.strip() and not rules and isinstance(directive, Correct):
            directive = replace(directive, text=wrap.correction(core.tag, closed.heard.strip(), directive.text))
        core.offer(correction.receipt, now, directive)

    def _watch_correction(self, now: float) -> None:
        correction = self._correction
        if correction is not None and correction.phase == "stopping" and correction.stopped and (
                now - self._voiced_at >= _MODEL_QUIET_S - _EPS):
            self._fix(now)

    def _runaway(self, now: float) -> None:
        """Still talking long after the stop order (6.5 step 8)."""
        core, correction = self._core, self._correction
        if correction is None or not core.parts.player.producing:
            return
        if core.parts.profile.on_runaway == "rebase":
            correction.phase = "rebasing"                            # the fix is the first thing the new session is told
            core.link.begin_rebase("runaway", at_once=True)
            return
        core.emit(Problem(code="runaway", message="the voice went on talking after it was told to stop", fatal=False,
                          cause=correction.receipt.id))
        if correction.phase == "stopping":
            self._fix(now)
        if self._closed is not None and self._closed.until_resume:
            self._correction = None                                  # the app closed it, and has not opened it again
        else:
            self._reopen(now)

    # ---- clips ----
    def say(self, receipt: Receipt, now: float) -> None:
        """A line that our own player will say. Words without audio go through speaker= first."""
        core, line = self._core, self._line(receipt.directive)
        if isinstance(line, Clip) and line.pcm:
            self._made[receipt.id] = line
            core.offer(receipt, now)
            return

        async def make() -> None:
            try:
                trusted = receipt.directive.trusted
                if isinstance(line, Clip):                           # it keeps its name: "was this heard?"
                    self._made[receipt.id] = replace(await core.speak(line.text), id=line.id, trusted=line.trusted and trusted)
                else:
                    self._made[receipt.id] = replace(await core.speak(line), trusted=trusted)
            except Exception as failure:
                self._made[receipt.id] = failure
            core.arm(f"speech:made:{receipt.id}", 0.0)
        core.spawn(f"speech:make:{receipt.id}", make())

    @staticmethod
    def _line(directive: Directive) -> Clip | str:
        if isinstance(directive, Correct) and directive.clip is not None:
            return directive.clip
        return directive.line if isinstance(directive, Say) else str(getattr(directive, "text", ""))

    def _synthesised(self, receipt_id: str, now: float) -> None:
        made, receipt = self._made.get(receipt_id), self._core.parts.receipts.get(receipt_id)
        voicing = self._correction is not None and self._correction.receipt is receipt
        if voicing:
            self._correction = None
        if isinstance(made, Exception):
            del self._made[receipt_id]
            self._core.parts.receipts.close(receipt_id, ReceiptState.REFUSED, f"speaker= could not make the audio: {made}", now)
        elif not receipt.settled:
            if voicing and made is not None and not self._core.closing:
                self._start_clip(receipt, made, True, now)
            else:
                self._core.offer(receipt, now)
        if voicing and receipt.settled and self._closed is not None:             # nothing will replace what was silenced
            self._closed.armed = True

    def play(self, receipt: Receipt, now: float, *, forced: bool) -> None:
        """Its moment has come. At its cap, or for "now", it takes the floor."""
        clip = self._made.get(receipt.id)
        if clip is None or isinstance(clip, Exception):
            return
        player = self._core.parts.player
        if (forced or receipt.directive.when == "now") and (player.audible or player.producing):
            self.silence(f"say:{receipt.id}", now)
        directive = receipt.directive
        self._start_clip(receipt, clip, directive.interruptible if isinstance(directive, Say) else True, now)

    def _start_clip(self, receipt: Receipt, clip: Clip, interruptible: bool, now: float) -> None:
        core, owner = self._core, f"say:{receipt.id}"
        self._made.pop(receipt.id, None)
        self._interrupt_clip(now, why="another recording took its place")
        try:
            claim = core.parts.player.play_clip(clip, owner, now)
        except EasyV2VError as failure:
            core.parts.receipts.close(receipt.id, ReceiptState.REFUSED, str(failure.message), now)
            return
        self._end_duck()
        self._fenced = None
        self.clips[clip.id] = clip
        self._clip = _ClipRun(receipt, clip, owner, claim, interruptible)
        core.parts.receipts.record(receipt.id, Evidence(EvidenceKind.WRITTEN, now))

    def _interrupt_clip(self, now: float, *, why: str = "the caller interrupted the recording") -> str:
        """Stop the clip that plays. Returns the words of it that were heard."""
        core, run = self._core, self._clip
        if run is None:
            return ""
        if not run.playing:                                          # it was heard; only its gate is still shut
            self._release_clip(now, reopen=False)
            return ""
        cut = core.parts.player.stop_clip(run.owner, now)
        self._clip = None
        core.disarm("speech:clip")
        core.emit(ClipPlayed(clip_id=run.clip.id, fraction=min(1.0, core.parts.player.ledger.clip_heard(run.clip.id)),
                             confirmed=False, cause=run.receipt.id))
        core.parts.receipts.close(run.receipt.id, ReceiptState.CANCELLED, why, now)
        if cut.heard.text and core.parts.row.capabilities.append_fact.strength is not Strength.UNSUPPORTED:
            self._issue_not_heard(cut.heard.text)
        return cut.heard.text

    def on_clip_done(self, clip_id: str, now: float) -> None:
        """A confirmed report has passed the clip's last sample."""
        core, run = self._core, self._clip
        if run is None or run.clip.id != clip_id or not run.playing:
            return
        run.playing = False
        core.clips_heard.add(clip_id)
        core.parts.receipts.record(run.receipt.id, Evidence(EvidenceKind.PLAYED, now, run.clip.text, core.shell.info.precision))
        core.emit(ClipPlayed(clip_id=clip_id, fraction=1.0, confirmed=True, cause=run.receipt.id))
        core.recheck_guards()
        self._end_duck()
        caps = core.parts.row.capabilities
        text = self._fitting(run.clip.text, lambda quoted: wrap.clip_heard(core.tag, quoted, run.spoke), head=True)
        if run.clip.trusted and caps.append_rule.strength is not Strength.UNSUPPORTED:
            run.told = core.issue(StopOrder(text, when="now", source="runtime"))
        elif caps.append_fact.strength is not Strength.UNSUPPORTED:
            run.told = core.issue(HeardNote(text, when="now", lifetime="once", trusted=run.clip.trusted, source="runtime"))
        if run.told is None or run.told.settled:
            self._release_clip(now)
        else:
            core.arm("speech:clip", _TELL_ACK_S)

    def on_clip_stalled(self, clip_id: str, now: float) -> None:
        core, run = self._core, self._clip
        if run is None or run.clip.id != clip_id:
            return
        core.emit(ClipPlayed(clip_id=clip_id, fraction=min(1.0, core.parts.player.ledger.clip_heard(clip_id)), confirmed=False,
                             cause=run.receipt.id))
        core.parts.receipts.record(run.receipt.id, Evidence(
            EvidenceKind.CHANNEL_GAP, now, "nothing confirmed that the recording was played to its end"))
        self._release_clip(now)

    def _release_clip(self, now: float, *, reopen: bool = True) -> None:
        run, self._clip = self._clip, None
        if run is not None:
            self._core.disarm("speech:clip")
            self._core.parts.player.release(run.claim)
            if reopen and self._closed is not None and not self._closed.until_resume:
                self._reopen(now)

    # ---- untranscribed speech ----
    def _watch_transcript(self, now: float) -> None:
        core, player = self._core, self._core.parts.player
        segment, row = player.segment, core.parts.row
        if self._mute is not None:
            self._keep_muted(now)
            return
        if segment == self._alarmed or segment not in core.utterances:
            return
        alarm_s: float = row.behaviour.untranscribed_alarm_s.value
        ms = player.untranscribed_ms()
        if row.capabilities.output_timing is OutputTiming.BURST:     # its audio runs far ahead of its transcript
            utterance = core.utterances[segment]
            still = now - max(self._text_at, utterance.played_at or now) >= alarm_s
            silent = not utterance.pieces and self._text_at < utterance.began      # else it waits behind older speech
            ended = self._ended_generation >= segment and ms > alarm_s * 1000 and (still or silent)
            if not ended and not (still and ms > 0 and player.audible):
                return
        elif ms <= alarm_s * 1000:
            return
        self._alarmed = segment
        policy, action = core.parts.profile.on_untranscribed, row.behaviour.on_untranscribed.value
        guarded = action == "close_gate" and segment <= self._guarded_through
        if policy == "report" or (policy == "armed" and not guarded):
            action = "report"
        core.emit(SpeechUntranscribed(ms=float(ms), action=action))
        core.parts.verifier.gap("untranscribed", now)
        if action == "close_gate" and not self.playing_clip:
            claim, cut = player.close("untranscribed", now, ttl_s=_GUARD_STEP_S)
            self._mute = claim, now
            core.on_cut(cut, now)
            core.emit(OutputClosed(owner="untranscribed", heard=cut.heard.text))
        elif action == "rebase":
            core.link.begin_rebase("untranscribed", at_once=True)

    def _keep_muted(self, now: float) -> None:
        assert self._mute is not None
        claim, since = self._mute
        if now - since >= _GUARD_MAX_S - _EPS:
            self._unmute()
        elif claim.deadline - now <= 0.1:
            left = min(_GUARD_STEP_S, since + _GUARD_MAX_S - now)
            newer = self._core.parts.player.gate.claim(ClaimKind.CLOSED, claim.owner, now=now, ttl_s=left)
            self._core.parts.player.release(claim)
            self._mute = newer, since

    def _unmute(self) -> None:
        if self._mute is not None:
            self._core.parts.player.release(self._mute[0])
            self._mute = None
            self._core.emit(OutputReopened(owner="untranscribed"))

    # ---- time, receipts and the link ----
    def on_tick(self, now: float) -> None:
        closed, player = self._closed, self._core.parts.player
        if not player.audible:
            self._audible_from = None
        elif self._audible_from is None:
            self._audible_from = now
        if closed is not None and closed.until_resume and closed.claim.deadline - now <= 1.0:
            newer = player.gate.claim(ClaimKind.CLOSED, closed.owner, now=now, ttl_s=RESUME_S)
            player.release(closed.claim)
            closed.claim = newer
        elif closed is not None and self._clip is None and now >= closed.claim.deadline:
            self._reopen(now)
        self._watch_correction(now)
        self._watch_transcript(now)

    def on_timer(self, name: str, now: float) -> None:
        kind, _, receipt_id = name.removeprefix("speech:").partition(":")
        if kind == "made":
            self._synthesised(receipt_id, now)
        elif kind == "barge" and self._barge is not None:
            waits_for_server = self._mode == "flush_on_server" and not self.playing_clip
            voiced = self._core.last_voiced()
            if self._caller_on and not waits_for_server and voiced is not None and now - voiced > _VOICED_S:
                self._core.arm("speech:barge", _VOICED_S)            # quiet again: the detector takes longer to say so
                return
            self._dismiss() if waits_for_server or not self._caller_on else self._commit(now)
        elif kind in ("yield", "noise"):
            self._resume_speech(noise=kind == "noise")
        elif kind == "stuck" and self._correction is not None and not self._correction.stopped:
            self._core.emit(ModelStuck(reason="the stop order was not acknowledged", cause=self._correction.receipt.id))
            self._fix(now)
        elif kind == "runaway":
            self._runaway(now)
        elif kind == "clip" and self._clip is not None and not self._clip.playing:
            self._release_clip(now)

    def on_receipt(self, receipt: Receipt, now: float) -> None:
        closed, correction, run = self._closed, self._correction, self._clip
        if closed is not None and receipt is closed.stop:
            self._stop_moved(receipt)
            self._watch_correction(now)
        if run is not None and receipt is run.told and (receipt.settled or receipt.state is ReceiptState.ACKED):
            self._release_clip(now)
        if receipt.settled:
            self._made.pop(receipt.id, None)
        if correction is None or receipt is not correction.receipt or correction.phase != "fixing":
            return
        placed = receipt.state is ReceiptState.ACKED or (
            receipt.state is ReceiptState.SENT and not self._core.parts.row.capabilities.request_speech.acked)
        if closed is not None and (placed or receipt.settled):       # the next onset is the fix, or whatever comes instead
            closed.armed = True

    def on_link(self, up: bool, now: float) -> None:
        self._quiet_ms, self._generation = math.inf, None
        if not up:
            return
        correction, closed = self._correction, self._closed          # the new session knows nothing of the old sentence
        if correction is not None and correction.phase in ("stopping", "rebasing"):
            self._fix(now)
        elif closed is not None and correction is None:
            closed.armed = True
