"""The transport suite, for each transport."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Callable, Sequence

import pytest
import pytest_asyncio

from easyv2v.testing import vox
from easyv2v.transports.local import LocalTransport
from easyv2v.transports.memory import PCM24, MemoryTransport
from easyv2v.transports.protocol import Played, Playhead, Transport
from tests.contract import transport_contract as contract
from tests.transports.rig import FakeDevice, FakePage, FakePhone, open_page, open_phone

Made = tuple[Transport, Callable[[Playhead], None]]


def stall_ms(faults: Sequence[str]) -> int | None:
    return 400 if "stall_playhead" in faults else None


class TestMemory(contract.TransportContract):
    transport: MemoryTransport

    async def make(self, *, faults: Sequence[str] = ()) -> Made:
        self.transport = MemoryTransport(decoder=vox.decode, faults=faults)
        await self.transport.open(PCM24, PCM24)
        return self.transport, lambda head: self.transport.feed(Played(head))

    def heard(self) -> bytes:
        return b"".join(pcm for _, pcm, _ in self.transport.played_runs())


class TestMemoryAsARemotePlayer(TestMemory):
    async def make(self, *, faults: Sequence[str] = ()) -> Made:
        self.transport = MemoryTransport(precision="mark", faults=faults)
        await self.transport.open(PCM24, PCM24)
        return self.transport, lambda head: self.transport.feed(Played(head))


class WithTasks(contract.TransportContract):
    """Runs what plays at the other end for the length of one test."""
    @pytest_asyncio.fixture(autouse=True)
    async def _tasks(self) -> AsyncIterator[None]:
        self.tasks: list[asyncio.Task[None]] = []
        yield
        for task in self.tasks:
            task.cancel()


class TestBrowser(WithTasks):
    trip_s = 0.03
    page: FakePage

    async def make(self, *, faults: Sequence[str] = ()) -> Made:
        self.page = FakePage(self.trip_s, stall_after_ms=stall_ms(faults))
        self.page.says_cleared = "no_cleared" not in faults
        self.tasks.append(asyncio.create_task(self.page.speaker.run()))
        transport = await open_page(self.page)

        def inject(head: Playhead) -> None:
            kind = "played" if head.epoch == transport.playhead().epoch else "cleared"
            self.page.answer({"type": kind, "samples": head.cursor, "epoch": head.epoch})
        return transport, inject

    def heard(self) -> bytes:
        return bytes(self.page.speaker.heard)


class TestTwilio(WithTasks):
    trip_s = 0.05
    amends = False
    phone: FakePhone

    async def make(self, *, faults: Sequence[str] = ()) -> Made:
        self.phone = FakePhone(self.trip_s, stall_after_ms=stall_ms(faults))
        self.tasks.append(asyncio.create_task(self.phone.speaker.run()))
        transport = await open_phone(self.phone)

        def inject(head: Playhead) -> None:
            """The mark that stands for this position, or an old one that Twilio returns late."""
            names = [message["mark"]["name"] for message in self.phone.json_sent() if message["event"] == "mark"]
            self.phone.answer({"event": "mark", "streamSid": "MZ1", "mark": {"name": names[0] if names else "m1"}})
        return transport, inject

    def heard(self) -> bytes:
        return bytes(self.phone.speaker.heard)



class TestLocal(contract.TransportContract):
    trip_s = 0.02                                          # what the device has taken is heard
    device: FakeDevice

    @pytest.fixture(autouse=True)
    def _patch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch

    async def make(self, *, faults: Sequence[str] = ()) -> Made:
        self.device = FakeDevice(latency_s=self.trip_s, stall_after_ms=stall_ms(faults))
        self.monkeypatch.setitem(sys.modules, "sounddevice", self.device)
        transport = LocalTransport(echo="headset")
        await transport.open(PCM24, PCM24)
        return transport, lambda head: transport._events.put(Played(head))

    def heard(self) -> bytes:
        return bytes(self.device.taken)
