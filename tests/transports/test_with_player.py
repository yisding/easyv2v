"""The real Player over the transports that convert: a 24 kHz model and a 24 kHz clip on a mu-law phone line."""

from __future__ import annotations

import asyncio

import pytest

from easyv2v._clock import now as loop_now
from easyv2v.audio.pcm import rms
from easyv2v.models.protocol import AudioOut
from easyv2v.playback.player import Player, PumpReport
from easyv2v.testing import vox
from easyv2v.transports.memory import PCM24
from easyv2v.transports.protocol import Played
from easyv2v.transports.twilio import MULAW8
from tests.support import make_clip, make_row
from tests.support.build import DUPLEX
from tests.transports.rig import FakePhone, open_phone

FRAME_S = 0.02


@pytest.mark.virtual_time
async def test_a_clip_and_a_model_at_24_khz_on_a_phone_line() -> None:
    phone = FakePhone()
    speaker = asyncio.create_task(phone.speaker.run())
    transport = await open_phone(phone)
    player = Player(transport, make_row(DUPLEX), model_format=PCM24, transport_format=MULAW8, hold_ms=300)
    reports: list[PumpReport] = []

    async def read() -> None:
        async for event in transport.events():
            if isinstance(event, Played):
                player.on_played(event.head)

    async def run(seconds: float) -> None:
        for _ in range(round(seconds / FRAME_S)):
            reports.append(player.tick(loop_now()))
            await asyncio.sleep(FRAME_S)

    reader = asyncio.create_task(read())
    clip = make_clip("this call is recorded", fmt=PCM24, id="notice")
    claim = player.play_clip(clip, "say:r1", loop_now())
    await run(clip.seconds + 0.5)
    assert [report.clip_done for report in reports if report.clip_done] == ["notice"]
    assert player.ledger.clip_heard("notice") == 1.0
    heard = bytes(phone.speaker.heard)
    assert abs(len(heard) - MULAW8.rate * clip.seconds) <= 16 and rms(heard, MULAW8) > 0.05
    marks = [message for message in phone.json_sent() if message["event"] == "mark"]
    assert len(marks) >= round(clip.seconds * 10)          # one every 100 ms, and the clip's own

    player.release(claim)
    speech, size = vox.encode("one two three", PCM24), PCM24.bytes_for(20)
    for at in range(0, len(speech), size):
        frame = speech[at:at + size]
        player.on_audio(AudioOut(frame, len(frame) // 2, 0.25), loop_now())
        reports.append(player.tick(loop_now()))
        await asyncio.sleep(FRAME_S)
    await run(1.0)
    assert len(phone.speaker.heard) - len(heard) >= MULAW8.rate * 0.9
    assert 900 <= player.heard(1).ms <= 920 and not player.audible
    lead = MULAW8.rate * (transport.info.lead_ms + 20) // 1_000
    assert player.ledger._written - player.ledger._played <= lead

    cut = player.cut("barge_in", loop_now())               # nothing is in flight: nothing more is heard
    before = len(phone.speaker.heard)
    await run(0.3)
    assert cut.head.epoch == 1 and len(phone.speaker.heard) == before
    speaker.cancel()
    await transport.close()
    await reader
