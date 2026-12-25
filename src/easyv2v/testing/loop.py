"""An event loop on a virtual clock, and the pytest marker that selects it."""

from __future__ import annotations

import asyncio
import selectors
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    import pytest

_T = TypeVar("_T")
_FOREIGN_WAKEUP_S = 5.0                                    # real seconds to wait for another thread before giving up


class _JumpingSelector(selectors.BaseSelector):
    """Polls the real selector and, when it would have to wait for a timer, moves the loop's clock instead."""
    def __init__(self, loop: VirtualTimeLoop) -> None:
        self._loop = loop
        self._real = selectors.DefaultSelector()

    def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
        if self._loop.real_time or timeout == 0:
            return self._real.select(timeout)
        ready = self._real.select(0)
        if ready:
            return ready
        if timeout is not None:
            self._loop.advance(timeout)
            return ready
        ready = self._real.select(_FOREIGN_WAKEUP_S)           # no timer at all: only another thread can wake us
        if not ready:
            raise RuntimeError("virtual clock: nothing is runnable and no timer is set, so every task waits forever")
        return ready

    def register(self, fileobj: Any, events: int, data: Any = None) -> selectors.SelectorKey:
        return self._real.register(fileobj, events, data)

    def unregister(self, fileobj: Any) -> selectors.SelectorKey:
        return self._real.unregister(fileobj)

    def modify(self, fileobj: Any, events: int, data: Any = None) -> selectors.SelectorKey:
        return self._real.modify(fileobj, events, data)

    def close(self) -> None:
        self._real.close()

    def get_map(self) -> Mapping[Any, selectors.SelectorKey]:
        return self._real.get_map()


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    """An event loop whose clock starts at 0 and jumps to the next timer when nothing is runnable.
    Executors run inline, so worker threads cannot race the clock."""
    def __init__(self) -> None:
        self._virtual_now = 0.0
        self._real_since: float | None = None              # the real clock when real time resumed
        super().__init__(_JumpingSelector(self))

    @property
    def real_time(self) -> bool:
        return self._real_since is not None

    def use_real_time(self) -> None:
        """From here on waits are real. `rehearse()` calls this before it shuts the loop down."""
        if self._real_since is None:
            self._real_since = super().time()

    def time(self) -> float:
        if self._real_since is None:
            return self._virtual_now
        return self._virtual_now + super().time() - self._real_since

    def advance(self, seconds: float) -> None:
        """Move the clock forward. Timers that become due run in the loop's next pass."""
        self._virtual_now += max(0.0, seconds)

    def run_in_executor(self, executor: Any, func: Callable[..., _T], *args: Any) -> asyncio.Future[_T]:  # type: ignore[override]
        future: asyncio.Future[_T] = self.create_future()
        try:
            future.set_result(func(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future


def pytest_configure(config: pytest.Config) -> None:
    """Register the `virtual_time` marker, and the loop factory hook where pytest-asyncio is installed."""
    import pytest
    config.addinivalue_line("markers", "virtual_time: run this async test on a loop whose clock jumps to the next timer")

    class LoopFactories:
        @pytest.hookimpl(optionalhook=True, trylast=True)
        def pytest_asyncio_loop_factories(self, item: pytest.Item) -> dict[str, Callable[[], asyncio.AbstractEventLoop]]:
            if item.get_closest_marker("virtual_time") is not None:
                return {"virtual": VirtualTimeLoop}
            return {"asyncio": asyncio.new_event_loop}
    config.pluginmanager.register(LoopFactories(), "easyv2v-virtual-time")
