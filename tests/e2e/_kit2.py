"""Helpers of the end-to-end tests, part 2: one real call, and what a user can read of it."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, TypeVar
from unittest.mock import patch

from easyv2v import Clip, Session, SessionReport
from easyv2v.audio.formats import AudioFormat
from easyv2v.events import Event
from easyv2v.journal.metrics import render_timeline
from easyv2v.journal.writer import read_journal
from easyv2v.testing import Caller, ScriptedVoiceModel, vox

LIVE, BIDI, DUPLEX, TURN_BASED = (
    "openai/gpt-live-1.2", "gemini/gemini-live-1", "gemini/gemini-live-duplex-1", "scripted/turn-based")
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
         "eighteen nineteen twenty alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november "
         "oscar papa quebec romeo sierra tango uniform victor whiskey").split()

E_ = TypeVar("E_", bound=Event)


def story(count: int, first: int = 0) -> str:
    """`count` words, each different, so that what was heard of them can be compared."""
    return " ".join(WORDS[first:first + count])


def clip(text: str, id: str = "") -> Clip:
    return Clip(text, vox.encode(text, AudioFormat()), AudioFormat(), id=id)


class Call:
    """A call in progress. After it, `records` holds its journal file."""
    def __init__(self, session: Session, model: ScriptedVoiceModel, caller: Caller) -> None:
        self.session, self.model, self.caller = session, model, caller
        self.seen: list[Event] = []
        self.records: list[Mapping[str, Any]] = []
        self._zero = asyncio.get_running_loop().time()
        session.subscribe(Event, self.seen.append)

    @property
    def now(self) -> float:
        """Seconds since the start, as in `Event.at`."""
        return self.at(asyncio.get_running_loop().time())

    def at(self, loop_time: float) -> float:
        """What `Caller.hears()` returns, as seconds since the start."""
        return loop_time - self._zero

    @property
    def report(self) -> SessionReport:
        return self.session.report()

    def events(self, kind: type[E_], **fields: object) -> list[E_]:
        return [event for event in self.seen
                if isinstance(event, kind) and all(getattr(event, name) == value for name, value in fields.items())]

    async def until(self, done: Callable[[], object], what: str, *, limit_s: float = 60.0) -> None:
        for _ in range(int(limit_s / 0.02)):
            if done():
                return
            await asyncio.sleep(0.02)
        raise AssertionError(f"{what}: not within {limit_s:g} s. Heard: {self.caller.heard_text!r}")

    def journal(self, *names: str) -> list[Mapping[str, Any]]:
        return [record for record in self.records if record["name"] in names]

    def sent(self, *types: str, text: str = "") -> list[Mapping[str, Any]]:
        """Messages to the voice model, in order."""
        return [record for record in self.journal("wire_out")
                if (not types or record["data"]["type"] in types) and text in str(record["data"])]

    def received(self, *types: str) -> list[Mapping[str, Any]]:
        return [record for record in self.journal("wire_in") if record["data"]["type"] in types]


@asynccontextmanager
async def calling(folder: Path, model: ScriptedVoiceModel, caller: Caller | None = None, *, checked: bool = True,
                  **options: Any) -> AsyncIterator[Call]:
    """A real Session with a journal that holds the wire. At the end no task is left and the voice has no complaint.
    checked=False: a random call, whose rules need not all be used."""
    path, caller = folder / f"{len(list(folder.iterdir()))}.jsonl", caller or Caller()
    with patch.dict("os.environ", {"EASYV2V_WIRE": "1"}):
        session = Session(model=model, transport=caller.transport, journal=path, **options)
    call, before = Call(session, model, caller), asyncio.all_tasks()
    try:
        async with session:
            yield call
    except BaseException:
        print(render_timeline(read_journal(path)))
        raise
    call.records = list(read_journal(path))
    for _ in range(5):
        await asyncio.sleep(0)
    left = [task.get_name() for task in asyncio.all_tasks() - before]
    assert not left, f"still running after the call: {left}"
    if checked:
        model.assert_done()


def in_order(words: Sequence[str], whole: Sequence[str]) -> bool:
    """Is `words` what is left of `whole` when some words are taken out?"""
    rest = iter(whole)
    return all(word in rest for word in words)
