"""Where a remote player is: the estimate between reports, and what a report may change."""

from __future__ import annotations

import asyncio
import random

import pytest

from easyv2v._clock import now as loop_now
from easyv2v.playback.player import Player
from easyv2v.transports.browser import RemotePlayout
from tests.support import make_clip, make_row
from tests.transports.rig import FakePage, FakePhone, open_page, open_phone

RATE = 1_000                                               # one sample is one millisecond


def playout(written: int = 0) -> RemotePlayout:
    line = RemotePlayout(RATE, "client")
    if written:
        line.write(written, 0.0)
    return line


def test_estimate_before_any_report() -> None:
    line = playout(200)
    assert [line.head(at).cursor for at in (0.0, 0.03, 0.1, 0.2, 0.24, 9.0)] == [0, 0, 60, 160, 200, 200]
    assert not line.head(9.0).confirmed


def test_a_report_teaches_the_round_trip() -> None:
    line = playout(1_000)
    head = line.report(100, 0, 0.18)                       # 80 ms there and back
    assert head is not None and (head.cursor, head.confirmed, head.epoch) == (100, True, 0)
    assert line.head(0.18).cursor == 140                   # what is heard now, half a round trip later
    assert line.head(0.28).cursor == 240


def test_a_stall_is_noticed_and_never_moves_the_head_back() -> None:
    line = playout(1_000)
    line.report(100, 0, 0.18)
    assert line.head(0.28).cursor == 240
    line.report(120, 0, 0.30)                              # 80 ms late: the player ran dry for a while
    assert line.head(0.30).cursor == 240
    assert line.head(0.40).cursor == 260                   # 120 + 100 + half a round trip


def test_without_reports_the_estimate_stops() -> None:
    line = playout(5_000)
    line.report(100, 0, 0.18)
    assert line.head(3.0).cursor == line.head(60.0).cursor == 740
    line.report(3_000, 0, 60.0)
    assert line.head(60.1).cursor == 3_140


def test_clock_drift_is_not_a_shorter_round_trip() -> None:
    line, played = playout(200_000), 0.0
    for tick in range(1, 1_000):
        played = tick * 100 * 1.0002                       # the player's clock is 200 ppm fast
        line.report(int(played), 0, tick * 0.1 + 0.08)
    assert abs(line.head(99.98).cursor - (played + 40)) <= 3


def test_positions_are_clamped() -> None:
    line = playout(300)
    assert line.report(-5, 0, 0.1) is None
    wild = line.report(10**12, 0, 0.1)
    assert wild is not None and wild.cursor == 300 == line.head(0.1).cursor
    assert line.report(200, 0, 0.2) is None and line.head(0.2).cursor == 300
    assert line.report(10, 3, 0.2) is None and line.report(10, -1, 0.2) is None


def test_reports_about_an_ended_epoch() -> None:
    line = playout(1_000)
    line.report(100, 0, 0.18)
    assert line.clear(0.28).cursor == 240
    line.write(500, 0.28)
    assert line.report(200, 0, 0.29) is None               # still under way when we cleared: nothing new
    late = line.report(290, 0, 0.30, final=True)
    assert late is not None and (late.cursor, late.epoch, late.confirmed) == (290, 0, True)
    early = playout(1_000)
    early.report(100, 0, 0.18)
    early.clear(0.28)
    exact = early.report(180, 0, 0.30, final=True)
    assert exact is not None and exact.cursor == 180       # and an estimate that was too high comes down
    past = early.report(50, 0, 0.31, final=True)
    assert past is not None and past.cursor == 180         # never below what has been reported
    assert (line.head(0.28).epoch, line.head(0.28).cursor, line.written) == (1, 0, 500)


def test_a_new_run_starts_at_the_next_write() -> None:
    line = playout(100)
    line.report(100, 0, 0.18)
    line.write(100, 5.0)
    assert line.head(5.0).cursor == 100
    assert line.head(5.1).cursor == 160
    assert line.head(6.0).cursor == 200


@pytest.mark.virtual_time
@pytest.mark.parametrize("trip_s", [0.0, 0.02, 0.05, 0.1, 0.25])
@pytest.mark.parametrize("kind", ["page", "phone"])
async def test_no_gap_at_any_distance(kind: str, trip_s: float) -> None:
    """The remote buffer neither runs dry nor grows, however far away the player is."""
    far = FakePage(trip_s) if kind == "page" else FakePhone(trip_s)
    transport = await (open_page(far) if isinstance(far, FakePage) else open_phone(far))
    fmt = transport.info.output_formats[0]
    player = Player(transport, make_row(), model_format=fmt, transport_format=fmt, hold_ms=300)
    clip = make_clip("one two three four five six seven eight nine ten", fmt=fmt)
    player.play_clip(clip, "say", loop_now())
    speaker, rng, most, due = asyncio.create_task(far.speaker.run()), random.Random(3), 0, loop_now()
    while len(far.speaker.heard) < len(clip.pcm):
        player.tick(loop_now())
        due += 0.02
        await asyncio.sleep(due + rng.uniform(0, 0.005) - loop_now())
        most = max(most, len(far.speaker.buffer))
        assert loop_now() < 5
    assert loop_now() <= clip.seconds + trip_s + 0.05
    assert most <= fmt.bytes_for(transport.info.lead_ms + 80)
    speaker.cancel()
    await transport.close()

