"""The shared contract suite over the fake GPT-Live server."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from easyv2v.models.gpt_live import GPTLive
from tests.fakes.gpt_live_server import GPTLiveServer
from tests.fakes.memory_socket import MemoryConnector

if TYPE_CHECKING:
    from easyv2v.models.protocol import VoiceModel
    from tests.contract import base as contract
    from tests.contract.base import ServerHandle
else:
    contract = pytest.importorskip("tests.contract.model_contract")


class TestGPTLive(contract.VoiceModelContract):
    row_names = ("openai/gpt-live-1.2", "openai/gpt-live-1.1")

    async def make(self, row_name: str) -> tuple[VoiceModel, ServerHandle]:
        server = GPTLiveServer()
        return GPTLive(row_name, api_key="test", connector=MemoryConnector(server.serve)), server
