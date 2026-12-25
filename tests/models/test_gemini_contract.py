"""The shared contract suite over the two fake Gemini servers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

import pytest

from easyv2v.models.gemini_bidi import GeminiLive
from easyv2v.models.gemini_li import GeminiDuplex
from tests.fakes.gemini_bidi_server import FakeBidiServer, GeminiFake
from tests.fakes.gemini_li_server import FakeLiveInteractionsServer

if TYPE_CHECKING:
    from easyv2v.models.protocol import VoiceModel
    from tests.contract import base as contract
    from tests.contract.base import ServerHandle
else:
    contract = pytest.importorskip("tests.contract.model_contract")


class _OverFakes(contract.VoiceModelContract):
    """The fakes check the client too: what one of them refused by raising fails the test here."""
    fakes: list[GeminiFake]

    @pytest.fixture(autouse=True)
    async def _close_fakes(self) -> AsyncIterator[None]:
        self.fakes = []
        yield
        for fake in self.fakes:
            await fake.connector.aclose()
            assert fake.unknown == []


class TestGeminiLive(_OverFakes):
    row_names = ("gemini/gemini-live-1",)

    async def make(self, row_name: str) -> tuple[VoiceModel, ServerHandle]:
        self.fakes.append(server := FakeBidiServer())
        return GeminiLive(api_key="test", connector=server.connector), server


class TestGeminiDuplex(_OverFakes):
    row_names = ("gemini/gemini-live-duplex-1",)

    async def make(self, row_name: str) -> tuple[VoiceModel, ServerHandle]:
        self.fakes.append(server := FakeLiveInteractionsServer())
        return GeminiDuplex(api_key="test", connector=server.connector), server
