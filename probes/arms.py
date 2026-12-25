"""The sessions of a probe: how many each arm gets, in which order they run, and what ends the run."""

from __future__ import annotations

import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, TypeVar

from easyv2v.errors import EasyV2VError

if TYPE_CHECKING:
    from probes.api import ProbeContext

T = TypeVar("T")
ENOUGH = 10                                                # sessions per arm, or samples, below which nothing is concluded
FATAL = ("EASYV2V_E201", "EASYV2V_E302")                   # the key, the account or the model: no other session would do better
SPENT = "EASYV2V_E501"                                     # --sessions is used up


def shares(counts: Sequence[int], limit: int | None) -> list[int]:
    """The sessions of each arm when at most `limit` may be opened: equal shares, so that no arm is left behind."""
    given, left = [0] * len(counts), sum(counts) if limit is None else min(limit, sum(counts))
    while left:
        for arm, count in enumerate(counts):
            if left and given[arm] < count:
                given[arm] += 1
                left -= 1
    return given


def least(counts: Sequence[int]) -> int:
    """The fewest sessions that, in equal shares, can give a verdict on every arm."""
    return sum(min(ENOUGH, count) for count in counts)


async def run_arms(ctx: ProbeContext, seed: int | str, arms: Mapping[str, tuple[int, Callable[[], Awaitable[T]]]]
                   ) -> tuple[dict[str, list[T]], int, list[str]]:
    """Every arm its sessions, one after the other, in a random order that is the same every time; one each in a dry run.
    Returns what was measured by arm, how many sessions were tried, and a line for each that failed."""
    counts = shares([1 if ctx.dry_run else count for count, _ in arms.values()], ctx.limit)
    order = [name for name, count in zip(arms, counts, strict=True) for _ in range(count)]
    random.Random(seed).shuffle(order)
    found: dict[str, list[T]] = {name: [] for name in arms}
    failed: list[str] = []
    for number, name in enumerate(order, 1):
        try:
            measured = await arms[name][1]()
        except EasyV2VError as failure:
            if failure.code in FATAL:
                raise
            if failure.code == SPENT:                      # an arm opened more than one session: what was measured counts
                ctx.log(f"{number}/{len(order)} {failure.message}")
                return found, number - 1, failed
            failed.append(f"{name}: a session failed with {failure.code} and is not counted")
            ctx.log(f"{number}/{len(order)} {failed[-1]}: {failure.message}")
            continue
        found[name].append(measured)
        ctx.log(f"{number}/{len(order)} {name}: {measured}")
    return found, len(order), failed
