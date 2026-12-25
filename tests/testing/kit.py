"""One call with the scripted voice at the level of ModelLink: what a Session would send, and when each event came."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any

from easyv2v._clock import now as loop_now
from easyv2v.models import protocol as p
from easyv2v.models.table import resolve
from easyv2v.profiles import BALANCED
from easyv2v.testing.script import Rule
from easyv2v.testing.scripted import ScriptedVoiceModel
from tests.contract.model_contract import ASK_BACKEND, FIND_SLOTS, Call
from tests.support import make_transport_info


class Talk(Call):
    """A Call that also keeps the loop time of every event and the frames that crossed the wire."""
    voice: ScriptedVoiceModel
    wire: list[tuple[str, Mapping[str, Any]]]
    mark = 0.0                                               # a moment that a test wants to remember

    async def _read(self) -> None:
        self.times: list[float] = []
        self.began = loop_now()
        async for event in self.link.events():
            self.events.append(event)
            self.times.append(loop_now())

    def at(self, kind: type[p.ModelEvent], *, who: str = "") -> list[float]:
        """When events of this kind came. Audio counts only while there is a sound."""
        return [time for event, time in zip(self.events, self.times, strict=True) if isinstance(event, kind)
                and (not isinstance(event, p.AudioOut) or event.rms > 0.01)
                and (not isinstance(event, p.Transcript) or who in ("", event.who))]

    @property
    def acked(self) -> list[str]:
        return [event.op_id for event in self.of(p.OpAcked)]

    def heard(self, text: str) -> bool:
        return text in self.spoken()

    async def book(self) -> p.WorkCall:
        """The caller asks for something, and the voice hands it off."""
        count = len(self.of(p.WorkCall))
        await self.run(1.2, saying="please book me")
        await self.until(lambda: len(self.of(p.WorkCall)) > count, what="a hand-off")
        return self.of(p.WorkCall)[-1]

    def answer(self, work: p.WorkCall, text: str = "Friday at three.", *, op_id: str = "op_answer") -> None:
        self.link.submit(p.AnswerWork(op_id, work.work_id, text, name=work.tool))


def voice_setup(model: ScriptedVoiceModel, **changes: Any) -> p.SessionSetup:
    resolved = resolve(model, profile=BALANCED, transport=make_transport_info())
    tools = (ASK_BACKEND, FIND_SLOTS) if resolved.row.capabilities.voice_tools else ()
    setup = resolved.setup(instructions="You are a receptionist.", tools=tools, has_agent=changes.pop("has_agent", True))
    return replace(setup, **changes)


@asynccontextmanager
async def talking(rules: Sequence[Rule] = (), *, setup: Mapping[str, Any] | None = None, conn: int = 1,
                  **options: Any) -> AsyncIterator[Talk]:
    """`options` go to ScriptedVoiceModel, `setup` into the SessionSetup. Quirks are off unless they are asked for."""
    model = ScriptedVoiceModel(rules, **{"quirks": "none", **options})
    asked, wire = voice_setup(model, **(setup or {})), list[tuple[str, Mapping[str, Any]]]()
    link = await model.connect(asked, tap=lambda direction, frame: wire.append((direction, frame)), conn=conn)
    talk = Talk(model, link, asked)
    talk.voice, talk.wire = model, wire
    try:
        yield talk
    finally:
        await link.close()
        await talk.reader
