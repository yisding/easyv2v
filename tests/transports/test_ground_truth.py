"""What the ledger claims was heard, against what the memory transport really played."""

from __future__ import annotations

import asyncio
import random
from dataclasses import replace

import pytest

from easyv2v._clock import now as loop_now
from easyv2v.models.protocol import AudioOut, Transcript
from easyv2v.playback.player import Player
from easyv2v.testing import vox
from easyv2v.testing.caller import Caller
from easyv2v.transports.memory import PCM24, MemoryTransport
from easyv2v.transports.protocol import Played
from easyv2v.types import Confidence
from tests.support import make_row
from tests.support.build import LIVE

SEEDS, BLOCKS = 500, 10
FRAME = PCM24.bytes_for(20)


async def call(seed: int) -> tuple[list[str], set[str], list[str]]:
    """A voice that says numbered words, in real time or faster, cut at random moments. (heard, surely heard, played)."""
    rng = random.Random(seed)
    faults = rng.sample(["late_cleared", "old_epoch_report", "marks_burst"], rng.randrange(0, 4))
    transport = MemoryTransport(precision=rng.choice(["device", "client", "mark"]), decoder=vox.decode, faults=faults,
                                network_ms=rng.choice([0, 0, 80]))
    transport._info = replace(transport.info, lead_ms=rng.choice([20, 160, 400]))       # a long lead makes a cut matter
    await transport.open(PCM24, PCM24)
    player = Player(transport, make_row(LIVE), model_format=PCM24, transport_format=PCM24, hold_ms=300)

    async def read() -> None:
        async for event in transport.events():
            if isinstance(event, Played):
                player.on_played(event.head)

    speed = rng.choice([1, 6])                             # faster than real time: a queue to cut into
    frames: list[bytes] = []
    arrivals: list[int] = []                               # the step at which each frame arrives
    texts: dict[int, list[Transcript]] = {}
    for sentence in range(rng.randrange(1, 4)):
        lag, begin = rng.randrange(1, 25), len(frames)
        for word in range(rng.randrange(1, 15)):
            text, start = f"w{sentence}x{word}", len(frames) * 20
            speech = vox.encode(text, PCM24, ms_per_word=100)
            frames += [speech[at:at + FRAME] for at in range(0, len(speech), FRAME)]
            texts.setdefault(len(frames) + lag, []).append(Transcript("assistant", f"{text} ", start, start + 100))
        arrivals += [begin + n // speed for n in range(len(frames) - begin)]
        frames += [bytes(FRAME)] * rng.randrange(22, 60)
        arrivals += range(len(arrivals), len(frames))
    reader, due = asyncio.create_task(read()), loop_now()
    for step in range(len(frames) + 40):
        while arrivals and arrivals[0] <= step:
            arrivals.pop(0)
            pcm = frames[len(frames) - len(arrivals) - 1]
            player.on_audio(AudioOut(pcm, FRAME // 2, 0.25 if any(pcm) else 0.0), loop_now())
        for piece in texts.pop(step, []):
            player.on_transcript(piece, loop_now())
        if rng.random() < 0.03:
            player.cut("barge_in", loop_now())
        player.tick(loop_now())
        due += 0.02
        await asyncio.sleep(due - loop_now() + rng.choice([0.0, 0.0, 0.004]))
    await transport.close()
    await reader
    claims = [player.heard(number) for number in range(1, player.segment + 1)]
    sure = {word for claim in claims if claim.confidence is not Confidence.LOW for word in claim.text.split()}
    return [word for claim in claims for word in claim.text.split()], sure, (transport.ground_truth() or "").split()


@pytest.mark.virtual_time
@pytest.mark.parametrize("block", range(BLOCKS))
async def test_heard_text_never_exceeds_ground_truth(block: int) -> None:
    """T53: 500 seeds."""
    claimed = 0
    for seed in range(block * SEEDS // BLOCKS, (block + 1) * SEEDS // BLOCKS):
        heard, sure, played = await call(seed)
        assert len(heard) == len(set(heard)) and len(heard) <= len(played), (seed, heard, played)
        assert sure <= set(played), (seed, heard, played)
        claimed += len(sure)
    assert claimed > SEEDS // BLOCKS                       # the claims are not simply empty


@pytest.mark.virtual_time
async def test_memory_transport_ground_truth() -> None:
    """The words of what was played: not of what was written, across clears, pauses and repeated words."""
    transport = MemoryTransport(decoder=vox.decode)
    await transport.open(PCM24, PCM24)
    assert transport.ground_truth() == ""
    transport.write(vox.encode("very very good", PCM24))
    await asyncio.sleep(0.65)
    assert transport.ground_truth() == "very very good"    # a word cut short counts
    transport.clear()
    transport.write(vox.encode("very well then", PCM24))
    await asyncio.sleep(0.55)
    assert transport.ground_truth() == "very very good very well"
    transport.clear()
    await asyncio.sleep(1.0)
    transport.write(vox.encode("bye", PCM24))
    await asyncio.sleep(1.0)
    transport.write(vox.encode("bye", PCM24))
    await asyncio.sleep(0.004)
    await transport.close()
    await asyncio.sleep(1.0)
    assert transport.ground_truth() == "very very good very well bye"      # 4 ms are too little to be a word
    assert MemoryTransport().ground_truth() is None


@pytest.mark.virtual_time
async def test_the_truth_is_complete_when_frames_arrive_one_by_one() -> None:
    """Small gaps between frames do not split a word in two."""
    caller = Caller()
    await caller.transport.open(PCM24, PCM24)
    speech = vox.encode("one two two three", PCM24)
    for at in range(0, len(speech), FRAME):
        caller.transport.write(speech[at:at + FRAME])
        await asyncio.sleep(0.027)
    assert caller.heard_text == "one two two three"
    assert await caller.hears("two three") == pytest.approx(0.027 * 45)
