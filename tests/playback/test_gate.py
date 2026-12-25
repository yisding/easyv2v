from __future__ import annotations

import math
import random

import pytest

from easyv2v.playback.gate import Claim, ClaimKind, Gate

DUCK, CLOSED, EXCLUSIVE = ClaimKind.DUCK, ClaimKind.CLOSED, ClaimKind.EXCLUSIVE


def test_claims_overlap_and_expire() -> None:
    """T34: releasing one claim never opens another's gate; every claim ends by its deadline."""
    gate = Gate()
    monitor = gate.claim(CLOSED, "monitor:refund", now=0.0, ttl_s=3.0)
    silence = gate.claim(CLOSED, "silence:r9", now=1.0, ttl_s=5.0)
    clip = gate.claim(EXCLUSIVE, "say:r7", now=1.0, ttl_s=2.5)
    assert gate.state() == "exclusive" and gate.effective() == clip
    assert gate.admits(1, "say:r7") and not gate.admits(1) and not gate.admits(1, "silence:r9")
    gate.release(clip)
    assert gate.state() == "closed" and not gate.admits(1) and not gate.admits(1, "say:r7")
    gate.release(monitor)
    gate.release(monitor)                                  # idempotent
    assert gate.state() == "closed" and gate.effective() == silence
    assert gate.expire(5.9) == () and gate.expire(6.0) == (silence,)
    assert gate.state() == "open" and gate.admits(1)
    for forever in (math.inf, math.nan):
        with pytest.raises(ValueError, match="deadline"):
            gate.claim(CLOSED, "forever", now=0.0, ttl_s=forever)
    spent = gate.claim(CLOSED, "late", now=7.0, ttl_s=-0.5)                # no time left: gone at the next expire()
    assert spent.deadline == 7.0 and gate.expire(7.0) == (spent,) and gate.state() == "open"


def test_claims_overlap_and_expire_in_any_order() -> None:
    for seed in range(200):
        rng, gate, now = random.Random(seed), Gate(), 0.0
        live: dict[int, Claim] = {}
        for _ in range(60):
            now += rng.random()
            move = rng.randrange(4)
            if move == 0:
                claim = gate.claim(rng.choice([DUCK, CLOSED, EXCLUSIVE]), f"o{rng.randrange(3)}", now=now,
                                   ttl_s=rng.uniform(0.1, 5.0), gain_db=-rng.randrange(1, 30))
                live[claim.id] = claim
            elif move == 1 and live:
                claim = rng.choice(list(live.values()))
                gate.release(claim)
                del live[claim.id]
            elif move == 2:
                before = gate.stale_through
                assert gate.fence(target := rng.randrange(10)) == (target > before)
                assert gate.stale_through == max(before, target)
            gone = {claim.id for claim in gate.expire(now)}
            assert gone == {claim.id for claim in live.values() if claim.deadline <= now}
            live = {claim.id: claim for claim in live.values() if claim.deadline > now}
            shut = [claim for claim in live.values() if claim.kind is not DUCK]
            assert (gate.effective() is None) == (not shut)
            assert gate.gain_db() == min((c.gain_db for c in live.values() if c.kind is DUCK), default=0.0)
            if not shut:                                   # I5
                assert gate.state() == "open" and gate.admits(gate.stale_through + 1)
                assert not gate.admits(gate.stale_through)
            elif any(claim.kind is EXCLUSIVE for claim in shut):
                assert [gate.admits(99, f"o{n}") for n in range(3)].count(True) == 1           # I4
            else:
                assert not any(gate.admits(99, f"o{n}") for n in range(3))


def test_ducking_is_independent_of_admission() -> None:
    gate = Gate()
    soft = gate.claim(DUCK, "barge_in", now=0.0, ttl_s=2.0, gain_db=-15.0)
    gate.claim(DUCK, "other", now=0.0, ttl_s=1.0, gain_db=-6.0)
    assert gate.state() == "open" and gate.admits(1) and gate.gain_db() == -15.0
    gate.claim(CLOSED, "silence", now=0.0, ttl_s=1.0)
    assert gate.gain_db() == -15.0
    gate.release(soft)
    assert gate.gain_db() == -6.0
    gate.expire(1.0)
    assert gate.gain_db() == 0.0
