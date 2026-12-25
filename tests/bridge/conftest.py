"""Every bridge test runs with the stand-ins for what other packages have not written yet."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from tests.bridge.rig import Rig


@pytest.fixture(autouse=True)
def _stand_ins(stand_ins: None) -> None:
    pass


@pytest.fixture(autouse=True)
async def _end_what_still_runs() -> AsyncIterator[None]:
    Rig.made.clear()
    yield
    for rig in Rig.made:
        rig.bridge._closing = True                         # nothing new starts when the runs end
        for name in list(rig.runtime.tasks):
            rig.runtime.cancel(name)
        await rig.runtime.settle()
    Rig.made.clear()
