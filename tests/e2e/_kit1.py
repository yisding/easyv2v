"""Helpers of the end-to-end tests, part 1: one real call, with what a user can read of it."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, TypeVar
from unittest.mock import patch

from easyv2v import Session, SessionReport
from easyv2v.events import Event
from easyv2v.testing import Caller, ScriptedVoiceModel

LIVE, LIVE_1_1, BIDI = "openai/gpt-live-1.2", "openai/gpt-live-1.1", "gemini/gemini-live-1"
DUPLEX = "gemini/gemini-live-duplex-1"

E_ = TypeVar("E_", bound=Event)


class Talk:
    """A call: the session, both ends of it, its events and, once it has ended, its report and journal file."""
    def __init__(self, session: Session, model: ScriptedVoiceModel, caller: Caller) -> None:
        self.session, self.model, self.caller = session, model, caller
        self.seen: list[Event] = []
        self.records: list[Mapping[str, Any]] = []         # the journal file, after the call
        session.subscribe(Event, self.seen.append)

    def events(self, kind: type[E_]) -> list[E_]:
        return [event for event in self.seen if isinstance(event, kind)]

    @property
    def report(self) -> SessionReport:
        return self.session.report()

    async def until(self, done: Callable[[], object], what: str, *, limit_s: float = 60.0) -> None:
        for _ in range(int(limit_s / 0.02)):
            if done():
                return
            await asyncio.sleep(0.02)
        raise AssertionError(f"{what}: not within {limit_s:g} s. Heard: {self.caller.heard_text!r}")

    def journal(self, *names: str) -> list[Mapping[str, Any]]:
        return [record for record in self.records if record["name"] in names]

    def sent(self, *types: str, text: str = "") -> list[Mapping[str, Any]]:
        """Messages that we wrote to the voice model, in order: those of these types that hold this text."""
        return [record for record in self.journal("wire_out")
                if (not types or record["data"]["type"] in types) and text in str(record["data"])]

    def received(self, *types: str) -> list[Mapping[str, Any]]:
        return [record for record in self.journal("wire_in") if record["data"]["type"] in types]


@asynccontextmanager
async def talk(folder: Path, model: ScriptedVoiceModel, caller: Caller | None = None, **options: Any) -> AsyncIterator[Talk]:
    """A real Session over the memory transport, with a journal file that holds the wire. The scripted voice must find
    nothing to complain about at the end."""
    caller = caller or Caller()
    path = folder / f"call{len(list(folder.iterdir()))}.jsonl"
    with patch.dict(os.environ, {"EASYV2V_WIRE": "1"}):
        os.environ.pop("EASYV2V_JOURNAL", None)
        session = Session(model=model, transport=caller.transport, journal=path, **options)
    call = Talk(session, model, caller)
    async with session:
        yield call
    call.records = [json.loads(line) for line in path.read_text().splitlines()]
    model.assert_done()

