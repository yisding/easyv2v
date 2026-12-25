"""A real call over a real adapter and its fake provider server."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any, TypeVar

import pytest

from easyv2v import Session
from easyv2v.events import Event, Problem
from easyv2v.models import GeminiDuplex, GeminiLive, GPTLive
from easyv2v.testing import Caller
from tests.fakes.gemini_bidi_server import FakeBidiServer
from tests.fakes.gemini_li_server import FakeLiveInteractionsServer
from tests.fakes.gpt_live_server import GPTLiveServer
from tests.fakes.memory_socket import MemoryConnector

E = TypeVar("E", bound=Event)
Server = GPTLiveServer | FakeBidiServer | FakeLiveInteractionsServer


class FakeCall:
    """One call. `server` is the provider, `caller` the person on the line, `session` the product between them."""
    def __init__(self, server: Server, session: Session, caller: Caller, connector: MemoryConnector) -> None:
        self.server, self.session, self.caller, self.connector = server, session, caller, connector
        self.events: list[Event] = []
        session.subscribe(Event, self.events.append)

    def of(self, kind: type[E]) -> list[E]:
        return [event for event in self.events if isinstance(event, kind)]

    @property
    def heard(self) -> str:
        return self.caller.heard_text

    def frames(self, *types: str) -> list[Mapping[str, Any]]:
        """What the server received, without the audio: every message, or those of these provider names."""
        audio = ("session.input_audio.append", "input.audio.append")
        frames = [frame for frame in self.server.received if _name(frame) not in audio and "audio" not in frame.get("realtimeInput", {})]
        return [frame for frame in frames if not types or _name(frame) in types]

    def refused(self) -> list[str]:
        """Every client frame that the server turned down, on any connection."""
        if isinstance(self.server, GPTLiveServer):
            return [f"{code}: {message}" for call in self.server.calls for code, message in call.rejected]
        found = [f"unknown: {frame}" for frame in self.server.unknown]
        found += [f"closed: {sock.closed}" for sock in self.connector.servers if sock.closed is not None and sock.closed.code == 1007]
        return found + [str(event) for sock in self.connector.servers for frame in sock.sent
                        for event in frame.get("events", [frame]) if event.get("event_type") == "error"]


def _name(frame: Mapping[str, Any]) -> str:
    return str(frame.get("type") or frame.get("event_type") or next(iter(frame)))


@asynccontextmanager
async def over(server: Server, monkeypatch: pytest.MonkeyPatch, *, refusals: int = 0, **options: Any) -> AsyncIterator[FakeCall]:
    """A session over the adapter that speaks to this server. It must end without a refused frame and without a bug."""
    monkeypatch.setenv("EASYV2V_WIRE", "1")
    model: Any
    if isinstance(server, GPTLiveServer):
        connector = MemoryConnector(server.serve)
        model = GPTLive(api_key="test", connector=connector)
    else:
        connector = server.connector
        model = (GeminiLive if isinstance(server, FakeBidiServer) else GeminiDuplex)(api_key="test", connector=connector)
    caller = Caller()
    session = Session(model=model, transport=caller.transport, journal=False, **options)
    call = FakeCall(server, session, caller, connector)
    async with session:
        yield call
    await connector.aclose()                               # raises what the server found wrong with the client
    assert len(call.refused()) == refusals, call.refused()
    assert not [event for event in call.of(Problem) if event.code == "internal"], call.of(Problem)
