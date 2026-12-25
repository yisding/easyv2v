"""The only module that may read a clock, and the source of deterministic ids."""

from __future__ import annotations

import asyncio
import threading
import time


def now() -> float:
    """Running loop time; the only duration clock."""
    return asyncio.get_running_loop().time()


def wall() -> float:
    """Epoch seconds; for display and for provider expiry times only."""
    return time.time()


def perf() -> float:
    """Monotonic seconds of real time; only for timing our own synchronous code (the 5 ms inline rule)."""
    return time.perf_counter()


class IdSource:
    """Deterministic counters per prefix: "r7", "t3", "op_31". Safe to call from any thread."""
    def __init__(self, session_id: str = "") -> None:
        self.session_id = session_id
        self._lock = threading.Lock()
        self._last: dict[str, int] = {}

    def next(self, prefix: str) -> str:
        with self._lock:
            n = self._last.get(prefix, 0) + 1
            self._last[prefix] = n
        return f"{prefix}{n}"
