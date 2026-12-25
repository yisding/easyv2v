"""A whole session on a virtual clock: the real components, a model fed by hand, and a transport that plays in real time.

`async with calling(...) as call:` starts it. `call.voice` is the model's mouth, `call.caller` the person on the line."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any, TypeVar

from easyv2v.audio.formats import AudioFormat, Clip
from easyv2v.events import Event, Problem
from easyv2v.models import protocol as p
from easyv2v.models.capabilities import ModelRow, OutputTiming
from easyv2v.session.core import Core
from easyv2v.session.ports import CallerVoice
from easyv2v.session.session import Session
from easyv2v.testing import vox
from easyv2v.transports.memory import MemoryTransport
from tests.support import StubLink, StubModel, make_clip, make_row

E = TypeVar("E", bound=Event)
Op = TypeVar("Op")
FRAME_S = 0.02
EPOCH_S = 50_000.0                                 # a real loop's clock does not start at 0, and code must not count on it


class Voice:
    """The model's audio. Rows with continuous output get a frame every 20 ms, silence included; a burst arrives at once."""
    def __init__(self, call: Call) -> None:
        self._call = call
        self._frames: list[tuple[bytes, float, str | None]] = []
        self._loop: asyncio.Task[None] | None = None
        self._generations = 0
        self._sent_ms = 0                                              # of this connection's output timeline
        self._word_ms = 300
        self.transcribed = True

    @property
    def talking(self) -> bool:
        return bool(self._frames)

    def begin(self) -> None:
        if self._call.row.capabilities.output_timing is not OutputTiming.BURST:
            self._loop = asyncio.create_task(self._run())

    def end(self) -> None:
        if self._loop is not None:
            self._loop.cancel()

    def say(self, text: str, *, ms_per_word: int = 300, end: bool = True) -> str | None:
        """Speak. Every word brings its transcript with it. Returns the generation on rows that have them."""
        fmt, generation = self._call.link.setup.output_format, None
        self._word_ms = ms_per_word
        if self._loop is None:
            self._generations += 1
            generation = f"g{self._generations}"
        step = fmt.bytes_for(20)
        frames: list[tuple[bytes, float, str | None]] = []
        for index, word in enumerate(text.split()):
            pcm = vox.encode(word, fmt, ms_per_word=ms_per_word)
            for at in range(0, len(pcm), step):
                piece = (word if index == 0 else f" {word}") if at == 0 and self.transcribed else None
                frames.append((pcm[at:at + step], 0.25, piece))
        if self._loop is not None:
            self._frames += frames
            return None
        for frame in frames:
            self._feed(*frame, generation)
        if end:
            assert generation is not None
            self._call.link.feed(p.GenerationEnded(generation, "complete"))
        return generation

    def shut_up(self, *, at_once: bool = False) -> None:
        """The model yields: nothing more after the word it is saying."""
        rest = 0 if at_once else next((n for n, frame in enumerate(self._frames) if frame[2] is not None), len(self._frames))
        del self._frames[rest:]

    def _feed(self, pcm: bytes, rms: float, piece: str | None, generation: str | None = None) -> None:
        link = self._call.link
        link.feed(p.AudioOut(pcm, len(pcm) // 2, rms, generation))
        if piece is not None:
            timed = self._call.row.capabilities.transcript_times
            link.feed(p.Transcript("assistant", piece, self._sent_ms if timed else None,
                                   self._sent_ms + self._word_ms if timed else None, generation=generation))
        self._sent_ms += 20

    async def _run(self) -> None:
        due = asyncio.get_running_loop().time()
        while True:
            if self._call.model.links and not self._call.link._ended:
                quiet = bytes(self._call.link.setup.output_format.bytes_for(20))
                self._feed(*(self._frames.pop(0) if self._frames else (quiet, 0.0, None)))
            due += FRAME_S
            await asyncio.sleep(max(0.0, due - asyncio.get_running_loop().time()))


class Caller:
    def __init__(self, call: Call) -> None:
        self._call = call

    def starts(self) -> None:
        self._call.core.post(CallerVoice(at=self._call.now, speaking=True))

    def stops(self) -> None:
        self._call.core.post(CallerVoice(at=self._call.now, speaking=False, last_voiced_at=self._call.now))

    def words(self, text: str) -> None:
        """A transcript, without a sound of our own."""
        self._call.link.caller_says(text)

    async def says(self, text: str, *, seconds: float = 0.6) -> None:
        """Sound, then its transcript near the end of it, then quiet."""
        self.starts()
        await asyncio.sleep(seconds * 0.8)
        self.words(text)
        await asyncio.sleep(seconds * 0.2)
        self.stops()


class Call:
    def __init__(self, session: Session, model: StubModel, transport: MemoryTransport, *, ack: bool) -> None:
        self.session, self.model, self.transport, self.ack = session, model, transport, ack
        self.core: Core = session._core
        self.voice, self.caller = Voice(self), Caller(self)
        self.events: list[Event] = []
        session.subscribe(Event, self.events.append)

    @property
    def now(self) -> float:
        return asyncio.get_running_loop().time()

    @property
    def row(self) -> ModelRow:
        return self.session.row

    @property
    def link(self) -> StubLink:
        return self.model.link

    def got(self, kind: type[E]) -> list[E]:
        return [event for event in self.events if isinstance(event, kind)]

    def ops(self, kind: type[Op]) -> list[Op]:
        """What reached the model, over all connections."""
        return [op for link in self.model.links for op in link.ops if isinstance(op, kind)]

    @property
    def played(self) -> str:
        return self.transport.ground_truth() or ""

    def records(self, name: str) -> list[dict[str, Any]]:
        return [dict(record["data"]) for record in self.session._journal.records() if record["name"] == name]

    async def until(self, condition: Any, *, within: float = 30.0) -> float:
        """Wait for something to become true; returns when it did."""
        end = self.now + within
        while not condition():
            assert self.now < end, "it never happened"
            await asyncio.sleep(0.005)
        return self.now


async def speaker(text: str) -> Clip:
    return make_clip(text)


class AckingModel(StubModel):
    """Acknowledges every operation as soon as it arrives."""
    async def connect(self, setup: p.SessionSetup, *, tap: p.WireTap, conn: int) -> StubLink:
        link = await super().connect(setup, tap=tap, conn=conn)
        link.auto_ack = True
        return link


def make_call(row: ModelRow | str = "openai/gpt-live-1.2", *, ack: bool = True, transport: MemoryTransport | None = None,
              cls: type[Session] = Session, transport_options: dict[str, Any] | None = None, model: StubModel | None = None,
              **options: Any) -> Call:
    row = make_row(row) if isinstance(row, str) else row
    model = model or (AckingModel if ack else StubModel)(row=row)
    transport = transport or MemoryTransport(decoder=_decode, **(transport_options or {}))
    options.setdefault("idle", None)
    return Call(cls(model=model, transport=transport, journal=False, **options), model, transport, ack=ack)


def _decode(pcm: bytes, fmt: AudioFormat) -> str:
    return vox.decode(pcm, fmt)


@asynccontextmanager
async def calling(row: ModelRow | str = "openai/gpt-live-1.2", *, stop: bool = True, **options: Any) -> AsyncIterator[Call]:
    await asyncio.sleep(EPOCH_S)
    call = make_call(row, **options)
    await call.session.start()
    call.voice.begin()
    try:
        await asyncio.sleep(0.1)
        yield call
    finally:
        if stop:
            await call.session.stop(force=True)
        call.voice.end()


def codes(call: Call) -> Sequence[str]:
    """The problems reported: a bug inside a step shows up as "internal"."""
    return [f"{event.code}: {event.message}" for event in call.got(Problem)]
