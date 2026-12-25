"""The caller's audio on its way to the model: clock, backlog, silence, resampling, voice edges."""

from __future__ import annotations

import asyncio
import contextlib
import struct
from collections.abc import Callable
from typing import Any

import pytest

from easyv2v._clock import now as loop_now
from easyv2v.audio.formats import AudioFormat
from easyv2v.audio.pcm import silence
from easyv2v.session.ports import CallerVoice, Input
from easyv2v.session.uplink import Uplink
from tests.support.build import MULAW8, PCM16, PCM24

pytestmark = pytest.mark.usefixtures("simple_audio")


def tone(ms: int, fmt: AudioFormat = PCM16, level: int = 8000) -> bytes:
    count = fmt.bytes_for(ms) // 2
    return struct.pack(f"<{count}h", *(level if index % 2 else -level for index in range(count)))


class Rig:
    def __init__(self, *, source: AudioFormat = PCM16, target: AudioFormat = PCM16, echo: Any = "headset",
                 deaf: Callable[[], bool] | None = None) -> None:
        self.sent: list[bytes] = []
        self.posted: list[Input] = []
        self.quiet = self.voice = False
        self.now = 0.0
        self.uplink = Uplink(source=source, target=target, echo=echo, push=self.sent.append, post=self.posted.append,
                             feed_silence=lambda: self.quiet, deaf=deaf, voice_audible=lambda: self.voice)

    def tick(self, frames: int = 1, audio: bytes = b"") -> None:
        """Each tick: 20 ms of `audio` arrives (if any), then one frame leaves."""
        for _ in range(frames):
            if audio:
                self.uplink.on_audio(audio, self.now)
            self.uplink.step(self.now)
            self.now += 0.02

    def edges(self) -> list[bool]:
        return [item.speaking for item in self.posted if isinstance(item, CallerVoice)]


@pytest.mark.virtual_time
async def test_uplink_paces_silence_and_caps_backlog() -> None:
    rig = Rig()
    times: list[float] = []

    def push(frame: bytes) -> None:
        times.append(loop_now())
        rig.sent.append(frame)
    rig.uplink._push = push
    running = asyncio.create_task(rig.uplink.run())
    await asyncio.sleep(1.0 - 0.001)
    # nothing arrived: exactly one frame of silence every 20 ms
    assert len(rig.sent) == 50 and set(rig.sent) == {silence(PCM16, 20)}
    assert [round(at, 3) for at in times] == [round(index * 0.02, 3) for index in range(50)]
    # a burst of one second of speech: at most 200 ms of it may wait, and the newest part is what stays
    parts = [tone(20, level=1000 + 100 * index) for index in range(50)]
    rig.uplink.on_audio(b"".join(parts), loop_now())
    assert rig.uplink.backlog_ms == 200
    rig.sent.clear()
    await asyncio.sleep(0.4)
    assert len(rig.sent) == 20
    assert rig.sent[:10] == parts[-10:] and set(rig.sent[10:]) == {silence(PCM16, 20)}
    running.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await running
    assert rig.uplink.dropped_ms == 800


@pytest.mark.virtual_time
async def test_uplink_clock_skips_ahead_after_a_stall_and_does_not_burst() -> None:
    rig = Rig()
    running = asyncio.create_task(rig.uplink.run())
    await asyncio.sleep(0.1)
    before = len(rig.sent)
    loop: Any = asyncio.get_running_loop()
    loop.advance(3.0)                                      # something blocked the loop
    await asyncio.sleep(0.1)
    assert len(rig.sent) - before <= 16                    # not the 150 frames of the stall
    running.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await running


def test_uplink_repays_inserted_silence() -> None:
    rig = Rig()
    quiet, voice = silence(PCM16, 20), tone(20)
    rig.tick(5, quiet)
    rig.tick(6)                                            # jitter: 120 ms late, so six frames of silence went out instead
    assert rig.uplink.inserted_ms == 120
    for _ in range(6):                                     # the late frames arrive together: this is lasting delay
        rig.uplink.on_audio(quiet, rig.now)
    rig.tick(1, quiet)
    assert rig.uplink.backlog_ms <= 40                     # worked off at once from frames without speech
    # speech is never dropped to repay
    rig = Rig()
    rig.tick(5, voice)
    rig.tick(6)
    late = [tone(20, level=9000 + index) for index in range(6)]
    for frame in late:
        rig.uplink.on_audio(frame, rig.now)
    rig.sent.clear()
    rig.tick(6)
    assert rig.sent == late
    assert rig.uplink.dropped_ms == 0


def test_audio_from_before_the_start_is_sent_unless_it_is_old() -> None:
    rig = Rig()
    old, new = tone(500, level=3000), tone(600, level=6000)
    rig.uplink.on_audio(old, 0.0)
    rig.uplink.on_audio(new, 2.0)
    rig.now = 2.5
    rig.tick(30)
    assert b"".join(rig.sent) == new                       # half a second waited for the connection and is not lost


def test_mute_and_half_duplex_substitute_silence() -> None:
    quiet, voice = silence(PCM16, 20), tone(20)
    # muted: neither the model nor the local detector hears the caller
    muted = False
    rig = Rig(deaf=lambda: muted)
    rig.quiet = muted = True
    rig.tick(20, voice)
    assert set(rig.sent) == {quiet} and rig.edges() == []
    rig.quiet = muted = False
    rig.tick(5, voice)
    assert rig.sent[-1] == voice and rig.edges() == [True]
    # half duplex on an open speaker: the same while the voice is audible, without being told apart from a mute
    rig = Rig(echo="open")
    rig.quiet = rig.voice = True
    rig.tick(20, voice)
    assert set(rig.sent) == {quiet} and rig.edges() == []
    rig.quiet = rig.voice = False
    rig.tick(5, voice)
    assert rig.sent[-1] == voice and rig.edges() == [True]
    # a clip that may not be interrupted: the model hears silence, but the caller's speech is still noticed
    rig = Rig()
    rig.quiet = True
    rig.tick(5, voice)
    assert set(rig.sent) == {quiet} and rig.edges() == [True]


def test_uplink_resamples_to_model_format() -> None:
    for source, target in ((MULAW8, PCM16), (PCM24, PCM16), (PCM16, PCM16)):
        rig = Rig(source=source, target=target)
        rig.tick(25, silence(source, 20))
        rig.tick(25)                                       # inserted silence has the model's format too
        assert len(rig.sent) == 50
        total = len(b"".join(rig.sent))
        assert abs(total - target.bytes_for(1000)) <= target.bytes_for(20)
        assert all(len(frame) % target.sample_width == 0 for frame in rig.sent)


def test_voice_edges_carry_the_arrival_of_the_last_voiced_frame() -> None:
    rig = Rig()
    rig.tick(10, tone(20))                                 # 0.00 to 0.18
    rig.tick(20, silence(PCM16, 20))
    start, stop = [item for item in rig.posted if isinstance(item, CallerVoice)]
    assert start.speaking and not stop.speaking
    assert stop.last_voiced_at == pytest.approx(0.18)
    assert stop.at > 0.18


def test_last_voiced_at_is_known_before_the_end_of_speech_is() -> None:
    rig = Rig(echo="aec")
    assert rig.uplink.last_voiced_at is None
    rig.tick(10, tone(20, level=600))                      # 0.00 to 0.18
    rig.tick(5, silence(PCM16, 20))
    assert rig.edges() == [True], "the detector still waits"
    assert rig.uplink.last_voiced_at == pytest.approx(0.18)
    rig.voice = True                                       # what is left of our own voice is no speech
    assert rig.uplink.last_voiced_at is None
    rig.tick(2, tone(20, level=9000))
    assert rig.uplink.last_voiced_at == pytest.approx(0.32)


def test_a_transport_that_sends_nothing_when_quiet_still_ends_the_utterance() -> None:
    rig = Rig()
    rig.tick(10, tone(20))
    rig.tick(20)
    assert rig.edges() == [True, False]


def test_echo_left_by_the_canceller_is_not_the_caller() -> None:
    echo, caller = tone(20, level=600), tone(20, level=9000)
    rig = Rig(echo="aec")
    rig.voice = True
    rig.tick(20, echo)
    assert rig.edges() == []
    rig.tick(5, caller)
    assert rig.edges() == [True]


def test_chunks_of_any_size_are_cut_into_frames() -> None:
    rig = Rig()
    audio = tone(100)
    for start in range(0, len(audio), 333):
        rig.uplink.on_audio(audio[start:start + 333], 0.0)
    rig.tick(5)
    assert b"".join(rig.sent) == audio
