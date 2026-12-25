"""Random calls on every row, with a scripted playhead: what the ledger claims, against what was really played."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import pytest

from easyv2v.audio.formats import AudioFormat
from easyv2v.models.protocol import Transcript
from easyv2v.playback.gate import Claim
from easyv2v.playback.ledger import Fate
from easyv2v.testing import vox
from easyv2v.types import Confidence
from tests.playback.rig import LOUD, Rig, cut_up
from tests.support import make_clip
from tests.support.build import BIDI, DUPLEX, LIVE, TURN_BASED

PCM8 = AudioFormat("pcm16", 8_000)                         # the lowest rate vox can carry: 500 calls stay quick
WORDS = ("a", "to", "we", "open", "nine", "table", "tomorrow", "certainly", "reservation", "unfortunately")
SEEDS = 500


@dataclass
class Call:
    """A model that says random sentences: audio, late transcripts and pauses in the manner of its row."""
    rig: Rig
    rng: random.Random
    lossy: bool = False                                    # some frames are never delivered
    audio: list[tuple[int, bytes, float, str | None]] = field(default_factory=list)            # (step, pcm, rms, id)
    texts: dict[int, list[Transcript]] = field(default_factory=dict)
    ends: dict[int, str] = field(default_factory=dict)
    said: list[str] = field(default_factory=list)

    def script(self, *, burst: bool, times: bool) -> int:
        step, stream_ms, size = 5, 0, PCM8.bytes_for(20)
        for number in range(self.rng.randrange(1, 4)):
            words = [f"{self.rng.choice(WORDS)}{len(self.said) + n}" for n in range(self.rng.randrange(1, 6))]
            self.said += words
            generation = f"g{number}" if burst else None
            for index, word in enumerate(words):
                if index and self.rng.random() < 0.3:      # a pause inside the sentence
                    pause = self.rng.randrange(1, 15)
                    self.audio += [(step + (0 if burst else n), bytes(size), 0.0, generation) for n in range(pause)]
                    step, stream_ms = step + (1 if burst else pause), stream_ms + pause * 20
                lost = self.rng.randrange(1, 12) if self.lossy and self.rng.random() < 0.2 else 0
                for n, frame in enumerate(cut_up(vox.encode(word, PCM8), size)):
                    if n >= lost:
                        self.audio.append((step + (n // 5 if burst else n), frame, LOUD, generation))
                lag = self.rng.randrange(0, 30)
                piece = Transcript("assistant", f"{word} ", stream_ms if times else None,
                                   stream_ms + 300 if times else None, generation=generation)
                self.texts.setdefault(step + 15 + lag if index else step + 15, []).append(piece)
                step, stream_ms = step + (3 if burst else 15), stream_ms + 300
            if burst:
                self.ends[step + 45] = f"g{number}"
                step += 46
            pause = self.rng.randrange(21, 60)
            self.audio += [] if burst else [(step + n, bytes(size), 0.0, None) for n in range(pause)]
            step, stream_ms = step + pause, stream_ms + pause * 20
        self.audio.sort(key=lambda item: item[0])
        return step

    def feed(self, step: int) -> None:
        while self.audio and self.audio[0][0] <= step:
            _, pcm, rms, generation = self.audio.pop(0)
            self.rig.hear_model(pcm, rms, generation)
        for piece in sorted(self.texts.pop(step, []), key=lambda piece: piece.start_ms or 0):
            self.rig.player.on_transcript(piece, self.rig.now)
        if step in self.ends:
            self.rig.end(self.ends[step])


def ordered_texts(call: Call) -> None:
    """Transcripts are late, but never overtake each other."""
    queue = [piece for step in sorted(call.texts) for piece in call.texts[step]]
    queue.sort(key=lambda piece: call.said.index(piece.text.strip()))
    steps = sorted(step for step, pieces in call.texts.items() for _ in pieces)
    call.texts = {}
    for step, piece in zip(steps, queue, strict=True):
        call.texts.setdefault(step, []).append(piece)


def run(seed: int, *, lossy: bool = False) -> Call:
    rng = random.Random(seed)
    row = (LIVE, BIDI, DUPLEX, TURN_BASED)[seed % 4]
    rig = Rig(row, fmt=PCM8, lead_ms=rng.choice([20, 60, 120, 160]), hold_ms=rng.choice([0, 300, 1_100]),
              hold_timeout=rng.choice(["play", "drop"]))
    call = Call(rig, rng, lossy)
    steps = call.script(burst=row in (BIDI, TURN_BASED), times=row == LIVE) + 120
    ordered_texts(call)
    claims: list[Claim] = []
    pending: list[tuple[int, int, int]] = []               # (step, cursor, epoch) of late reports
    player, transport = rig.player, rig.transport
    for step in range(steps):
        dice = rng.random()
        before, stale = player.ledger._played, player.gate.stale_through
        epochs = len(transport.epochs)
        if dice < 0.006:
            player.cut("barge_in", rig.now)
        elif dice < 0.009:
            claims.append(player.close("silence", rig.now, ttl_s=rng.uniform(0.1, 1.0))[0])
        elif dice < 0.012:
            claims.append(player.duck("barge_in", rig.now, ttl_s=rng.uniform(0.1, 1.0)))
        elif dice < 0.015:
            claims.append(player.play_clip(make_clip("recorded", fmt=PCM8), "say", rig.now))
        elif dice < 0.02 and claims:
            player.release(claims.pop(rng.randrange(len(claims))))
        elif dice < 0.023:
            player.arm_hold("m")
        elif dice < 0.026:
            player.disarm_hold("m")
        elif dice < 0.029:
            player.resume_at_next_dip()
        elif dice < 0.032:
            player.fence_before(player.segment)
        elif dice < 0.036:
            rig.stalled = not rig.stalled
        if len(transport.epochs) > epochs:                 # the estimate of clear() was a little off
            old = transport.epochs[epochs - 1]
            exact = min(old.played + 160 * rng.randrange(0, 3), transport._samples(old))       # whole frames, for vox
            pending.append((step + rng.randrange(1, 10), exact, epochs - 1))
            old.played = exact
        for item in [item for item in pending if item[0] == step]:
            pending.remove(item)
            live = player.ledger._played
            player.on_played(transport.report_late(item[1], epoch=item[2]))
            assert player.ledger._played == live           # I21
        call.feed(step)
        rig.step()
        assert player.gate.stale_through >= stale          # I1
        assert player.ledger._played <= player.ledger._written == transport.written            # I3
        assert len(transport.epochs) > epochs or player.ledger._played >= before
        for claim in claims:                               # I5
            assert claim.deadline > rig.now or claim not in player.gate._live.values()
    for _, cursor, epoch in pending:
        player.on_played(transport.report_late(cursor, epoch=epoch))
    return call


@pytest.mark.parametrize("block", range(10))
def test_heard_text_never_exceeds_ground_truth(block: int) -> None:
    """T53 with a generator of its own: 500 seeds. Text with low confidence (transcripts without times that may belong
    to the sentence before) is only held to the count of words, not to which ones."""
    for seed in range(block * SEEDS // 10, (block + 1) * SEEDS // 10):
        call = run(seed)
        played = [word for word in call.rig.truth.split() if word != "recorded"]
        texts = [call.rig.player.heard(number) for number in range(1, call.rig.player.segment + 1)]
        heard = [word for one in texts for word in one.text.split()]
        assert len(heard) == len(set(heard)) and len(heard) <= len(played), (seed, heard, played)
        sure = {word for one in texts if one.confidence is not Confidence.LOW for word in one.text.split()}
        assert sure <= set(played), (seed, sure, played)


def test_heard_text_is_no_longer_than_ground_truth_when_frames_are_lost() -> None:
    """Which words were lost cannot be known; how many were heard is still never overstated."""
    for seed in range(200):
        call = run(seed, lossy=True)
        played = [word for word in call.rig.truth.split() if word != "recorded"]
        heard = [word for turn in call.rig.player.ledger.turns() if turn.who == "assistant" for word in turn.text.split()]
        assert len(heard) <= len(played), (seed, heard, played)


def test_every_sample_has_exactly_one_fate() -> None:
    """I2: what was received is what the fates add up to, and what was played is what the transport played."""
    for seed in range(120):
        rig = run(seed).rig
        ledger = rig.player.ledger
        rig.player.cut("end", rig.now)                     # nothing stays queued
        for number, segment in ledger._segments.items():
            assert sum(ledger.fates(number).values()) == segment.received, (seed, number)
        fates = ledger.fates()
        clips = sum(ledger._clip_played(clip) for _, clip in ledger._clips)
        played = sum(epoch.played for epoch in rig.transport.epochs)
        assert fates[Fate.PLAYED] + fates[Fate.DUCKED] + clips == played, seed


def test_heard_text_is_a_prefix_of_what_was_generated() -> None:
    for seed in range(120):
        call = run(seed)
        player = call.rig.player
        whole = "".join(player.heard(n).text + player.heard(n).unheard for n in range(1, player.segment + 1))
        assert whole.split() == call.said, seed


@pytest.mark.parametrize(("seed", "lossy"), [(6894, False), (18534, False), (18634, False), (19298, False), (790, True),
                                             (2446, True)])
def test_doubtful_text_is_held_to_what_its_voice_can_say(seed: int, lossy: bool) -> None:
    """Calls on the row without times or ids in which a late word of a fenced sentence was once counted as heard."""
    call = run(seed, lossy=lossy)
    player = call.rig.player
    played = [word for word in call.rig.truth.split() if word != "recorded"]
    heard = [word for number in range(1, player.segment + 1) for word in player.heard(number).text.split()]
    assert len(heard) <= len(played), (heard, played)
