"""A voice model fed by hand. The test decides every event; nothing is scripted or timed."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from easyv2v.errors import error
from easyv2v.models import protocol as p
from easyv2v.models.table import model_row, resolve_model
from easyv2v.testing import vox
from tests.support.build import LIVE

if TYPE_CHECKING:
    from easyv2v.models.capabilities import Capabilities, ModelRow


class StubLink:
    """Implements ModelLink. `feed()` hands the session an event; `ops` and `audio` hold what the session sent."""
    def __init__(self, setup: p.SessionSetup, row: ModelRow, conn: int, tap: p.WireTap) -> None:
        self.setup = setup
        self.row = row
        self.conn = conn
        self.tap = tap
        self.ops: list[p.ModelOp] = []
        self.audio: list[bytes] = []
        self.auto_ack = False                              # answer every op with OpAcked at once
        self.refuses: tuple[type[object], ...] = ()        # op classes that raise E402, as unsupported ones do
        self.close_calls = 0
        self._events: asyncio.Queue[p.ModelEvent] = asyncio.Queue()
        self._ended = False

    # ---- what a test does ----
    def feed(self, *events: p.ModelEvent) -> None:
        for event in events:
            if self._ended:
                raise AssertionError("a link reports exactly one Disconnected, and nothing after it")
            self._ended = isinstance(event, p.Disconnected)
            self._events.put_nowait(event)

    def say(self, text: str, *, generation: str | None = None, ms_per_word: int = 300) -> None:
        """Audio (vox speech in 20 ms frames) and its transcript, as one utterance."""
        fmt = self.setup.output_format
        pcm = vox.encode(text, fmt, ms_per_word=ms_per_word)
        step = fmt.bytes_for(20)
        for at in range(0, len(pcm), step):
            frame = pcm[at:at + step]
            self.feed(p.AudioOut(frame, len(frame) // fmt.sample_width, 0.25, generation))
        self.feed(p.Transcript("assistant", text, 0, fmt.ms_for(len(pcm)), generation=generation))

    def caller_says(self, text: str) -> None:
        self.feed(p.Transcript("caller", text))

    def ack(self, op_id: str) -> None:
        if not self._ended:                                # an op written to a dead link is never acknowledged
            self.feed(p.OpAcked(op_id))

    def drop(self, reason: str = "lost", *, last_op_id: str | None = None) -> None:
        """The connection dies on its own."""
        self.feed(p.Disconnected("transient", reason, "now", last_op_id=last_op_id))

    # ---- ModelLink ----
    @property
    def capabilities(self) -> Capabilities:
        return self.row.capabilities

    async def events(self) -> AsyncIterator[p.ModelEvent]:
        while True:
            event = await self._events.get()
            yield event
            if isinstance(event, p.Disconnected):
                return

    def push_audio(self, frame: bytes) -> None:
        self.audio.append(frame)

    def submit(self, op: p.ModelOp) -> None:
        if isinstance(op, self.refuses):
            raise error("E402", message=f"{type(op).__name__} is not supported by {self.setup.model}")
        self.ops.append(op)
        if self.auto_ack:
            self.ack(op.op_id)

    async def close(self, *, timeout_s: float = 15.0) -> None:
        self.close_calls += 1
        if not self._ended:
            self.feed(p.Disconnected("closed", "closed by us", "never", usage_confirmed=True))


class StubModel:
    """Implements VoiceModel with the shipped row of `name`, or with the row it is given."""
    def __init__(self, name: str = LIVE, *, row: ModelRow | None = None) -> None:
        self._name = name
        self._row = row
        self.checked: list[p.SessionSetup] = []
        self.links: list[StubLink] = []
        self.fail_check: Exception | None = None
        self.fail_connect: list[Exception] = []            # raised by the next connects, in order

    @property
    def name(self) -> str:
        return self._name

    @property
    def link(self) -> StubLink:
        """The newest connection."""
        return self.links[-1]

    def row(self, *, thinking_level: str | None = None) -> ModelRow:
        if self._row is not None:
            return self._row
        provider, model = resolve_model(self._name)
        return model_row(provider, model, thinking_level=thinking_level)

    def check(self, setup: p.SessionSetup) -> None:
        self.checked.append(setup)
        if self.fail_check is not None:
            raise self.fail_check

    async def connect(self, setup: p.SessionSetup, *, tap: p.WireTap, conn: int) -> StubLink:
        self.check(setup)
        if self.fail_connect:
            raise self.fail_connect.pop(0)
        link = StubLink(setup, self.row(thinking_level=setup.thinking_level), conn, tap)
        self.links.append(link)
        return link
