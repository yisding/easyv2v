"""What every voice model must do: the seven rules of 5.2, and its own capability row.

A subject derives a `Test...` class, sets `row_names` and implements make(). Everything runs on a virtual clock, one test
per row name. A test talks to the model only through ModelLink, and to what stands behind it only through ServerHandle:

- `rules()`: `on_caller(...)` with `.says()`, `.hands_off()` and `.calls()`; the caller's words arrive as vox speech.
- `fault()`: slow_start, start_error, drop_link (with at_s), reject_op, duplicate_work.
- `received`: one mapping per message in arrival order. Whether audio frames are listed does not matter: a test that
  counts messages sends no audio meanwhile. It must be readable at any time and show every message so far.

make() returns a model that needs no further key. A subject that has to close its fakes does so in a fixture of its own."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, TypeVar

import pytest

from easyv2v._clock import now as loop_now
from easyv2v.audio.pcm import rms
from easyv2v.errors import EasyV2VError
from easyv2v.models import protocol as p
from easyv2v.models.table import resolve
from easyv2v.profiles import BALANCED
from easyv2v.testing import vox
from easyv2v.testing.script import Fault, Rule, on_caller
from easyv2v.types import Strength
from tests.contract import base
from tests.support.build import make_transport_info

if TYPE_CHECKING:
    from easyv2v.models.capabilities import Capabilities

E_ = TypeVar("E_")

_SCHEMA = {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]}
ASK_BACKEND = p.ToolDecl("ask_backend", "Ask the backend to look something up or do something.", _SCHEMA)
FIND_SLOTS = p.ToolDecl("find_slots", "Find free slots.", {"type": "object", "properties": {"day": {"type": "string"}}})
CLINIC_HOURS = p.ToolDecl("clinic_hours", "The opening hours.", {"type": "object", "properties": {}})


class Call:
    """One live link with a reader, and a caller whose audio never stops while time passes through run()."""
    def __init__(self, model: p.VoiceModel, link: p.ModelLink, setup: p.SessionSetup) -> None:
        self.model, self.link, self.setup = model, link, setup
        self.caps: Capabilities = link.capabilities
        self.events: list[p.ModelEvent] = []
        self._decoded = (0, "")
        self.reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        async for event in self.link.events():
            self.events.append(event)

    async def run(self, seconds: float, *, saying: str = "") -> None:
        """Let time pass in 20 ms frames of caller audio: speech while there are words left, silence after that."""
        fmt = self.setup.input_format
        size = fmt.bytes_for(20)
        speech = vox.encode(saying, fmt) if saying else b""
        quiet = _silence(size, fmt.encoding)
        for index in range(round(seconds * 50)):
            self.link.push_audio(speech[index * size:(index + 1) * size] or quiet)
            await asyncio.sleep(0.02)

    async def until(self, done: Callable[[], bool], *, limit_s: float = 20.0, what: str = "") -> None:
        for _ in range(round(limit_s * 50)):
            if done():
                return
            await self.run(0.02)
        raise AssertionError(f"{what or 'it'} did not happen within {limit_s} s; events: {self.shown()}")

    def of(self, kind: type[E_]) -> list[E_]:
        return [event for event in self.events if isinstance(event, kind)]

    def said(self, who: str) -> str:
        return "".join(event.text for event in self.of(p.Transcript) if event.who == who and not event.replace_tail).strip()

    def spoken(self) -> str:
        """The words in the audio itself. Frames with no sound are left out: decoding them is slow, and they hold no word."""
        loud = [event.pcm for event in self.of(p.AudioOut) if event.rms > 0.001]
        if len(loud) != self._decoded[0]:
            self._decoded = len(loud), vox.decode(b"".join(loud), self.setup.output_format)
        return self._decoded[1]

    def shown(self) -> str:
        return ", ".join(repr(event)[:120] for event in self.events if not isinstance(event, p.AudioOut))

    async def work(self, count: int = 1) -> list[p.WorkCall]:
        """Ask for the thing that the rule of the test answers with work, and wait for it."""
        await self.run(1.2, saying="book it now")
        await self.until(lambda: len(self.of(p.WorkCall)) >= count, what=f"{count} WorkCall")
        return self.of(p.WorkCall)


def _silence(size: int, encoding: str) -> bytes:
    return {"pcm16": b"\x00", "mulaw": b"\xff", "alaw": b"\xd5"}[encoding] * size


def _holds(frame: Any, text: str) -> bool:
    return text in json.dumps(frame, default=str)


def _ops(caps: Capabilities, work_id: str | None = None) -> list[tuple[p.ModelOp, bool]]:
    """Every op that needs no open work, with whether this row takes it."""
    bidi = caps.prompt_family == "gemini-bidi"                   # tools travel inside ReplaceInstructions there (5.3, 7.4)
    def on(channel: Any) -> bool:
        return bool(channel.strength is not Strength.UNSUPPORTED)
    ops: list[tuple[p.ModelOp, bool]] = [
        (p.AppendRule("op_101", "[app 7f3a] Be brief. marker-101"), on(caps.append_rule)),
        (p.AppendFact("op_102", "[app 7f3a] Background for you. Do not read it out or reply to it: marker-102"),
         on(caps.append_fact)),
        (p.RequestSpeech("op_103", "Say marker-103"), on(caps.request_speech)),
        (p.ReplaceInstructions("op_104", "New instructions marker-104", (ASK_BACKEND, FIND_SLOTS)),
         on(caps.replace_instructions)),
        (p.ReplaceTools("op_105", (ASK_BACKEND, p.ToolDecl("marker-105", "A tool.", _SCHEMA))),
         on(caps.replace_tools) and not bidi),
        (p.CancelGeneration("op_106"), on(caps.cancel_generation)),
        (p.CallerTurn("op_107", "start"), False),                # only a session with manual_turns may send it
    ]
    if not on(caps.truncate_history):                            # where it exists it needs a generation to name
        ops.append((p.TruncateHistory("op_108", "gen_1", 100), False))
    return ops


class VoiceModelContract(base.VoiceModelContract):
    pytestmark = [pytest.mark.virtual_time]

    def pytest_generate_tests(self, metafunc: pytest.Metafunc) -> None:
        if "row_name" in metafunc.fixturenames:
            metafunc.parametrize("row_name", self.row_names)

    # ---- helpers ----
    def setup_for(self, model: p.VoiceModel) -> p.SessionSetup:
        """What the session would send: the values and formats of the row, through resolve()."""
        resolved = resolve(model, profile=BALANCED, transport=make_transport_info())
        tools = (ASK_BACKEND, FIND_SLOTS, CLINIC_HOURS) if resolved.row.capabilities.voice_tools else ()
        return resolved.setup(instructions="You are a receptionist.", tools=tools, has_agent=True)

    @asynccontextmanager
    async def call(self, row_name: str, rules: Sequence[Rule] | Callable[[Capabilities], Sequence[Rule]] = (),
                   faults: Sequence[Fault] = ()) -> AsyncIterator[tuple[Call, base.ServerHandle]]:
        model, server = await self.make(row_name)
        server.rules(rules(model.row().capabilities) if callable(rules) else rules)
        for fault in faults:
            server.fault(fault)
        setup = self.setup_for(model)
        link = await model.connect(setup, tap=lambda direction, frame: None, conn=1)
        call = Call(model, link, setup)
        try:
            yield call, server
        finally:
            await link.close(timeout_s=1.0)
            await asyncio.wait_for(call.reader, 5.0)
            ends = [index for index, event in enumerate(call.events) if isinstance(event, p.Disconnected)]
            assert ends == [len(call.events) - 1], f"exactly one Disconnected, last: {call.shown()}"

    # ---- rule 7: connect() ----
    async def test_connect_returns_after_the_start_ack(self, row_name: str) -> None:
        model, server = await self.make(row_name)
        server.fault(Fault("slow_start", ms=2_000))
        setup, began = self.setup_for(model), loop_now()
        link = await model.connect(setup, tap=lambda direction, frame: None, conn=1)
        assert loop_now() - began >= 2.0, "connect() returned before the provider had confirmed the session"
        call = Call(model, link, setup)
        await link.close()
        await asyncio.wait_for(call.reader, 5.0)

    async def test_connect_raises_a_coded_error_when_refused(self, row_name: str) -> None:
        model, server = await self.make(row_name)
        server.fault(Fault("start_error"))
        with pytest.raises(EasyV2VError) as caught:
            await model.connect(self.setup_for(model), tap=lambda direction, frame: None, conn=1)
        assert caught.value.code in ("EASYV2V_E301", "EASYV2V_E302", "EASYV2V_E303"), caught.value.code

    async def test_link_declares_the_row(self, row_name: str) -> None:
        async with self.call(row_name) as (call, _):
            row = call.model.row(thinking_level=call.setup.thinking_level)
            assert call.link.capabilities == row.capabilities, "the link declares other capabilities than the row"

    # ---- rule 1: one Disconnected ----
    async def test_close_ends_events_within_its_deadline(self, row_name: str) -> None:
        async with self.call(row_name) as (call, _):
            await call.run(1.0)
            began = loop_now()
            await call.link.close(timeout_s=2.0)
            assert loop_now() - began <= 2.5, "close() outlasted its deadline"
            await asyncio.wait_for(call.reader, 2.0)
            last = call.events[-1]
            assert isinstance(last, p.Disconnected) and (last.kind, last.retry) == ("closed", "never"), f"{last!r}"

    async def test_lost_link_ends_events_once(self, row_name: str) -> None:
        async with self.call(row_name, faults=[Fault("drop_link", at_s=1.0)]) as (call, _):
            for _ in range(200):
                if call.reader.done():
                    break
                await call.run(0.02)
            await asyncio.wait_for(call.reader, 5.0)
            last = call.events[-1]
            assert isinstance(last, p.Disconnected) and last.retry != "never" and not last.usage_confirmed, f"{last!r}"
            call.link.push_audio(b"\x00" * 640)                  # nobody knows yet: neither call may fail
            assert len(call.of(p.Disconnected)) == 1

    # ---- rules 2 and 4: ops and the wire ----
    async def test_every_op_is_one_message_or_e402(self, row_name: str) -> None:
        async with self.call(row_name) as (call, server):
            await call.run(0.2)
            for op, supported in _ops(call.caps):
                await asyncio.sleep(0.05)
                before, name = len(server.received), type(op).__name__
                if supported:
                    call.link.submit(op)
                    await asyncio.sleep(0.05)
                    new = list(server.received)[before:]
                    assert len(new) == 1, f"{name} made {len(new)} wire messages: {new}"
                else:
                    with pytest.raises(EasyV2VError) as caught:
                        call.link.submit(op)
                    assert caught.value.code == "EASYV2V_E402", f"{name}: {caught.value.code}"
                    await asyncio.sleep(0.05)
                    assert len(server.received) == before, f"{name} is unsupported, and something was sent"

    async def test_ops_arrive_in_submit_order(self, row_name: str) -> None:
        async with self.call(row_name) as (call, server):
            await call.run(0.2)
            marked = [(op, mark) for op, supported in _ops(call.caps) if supported and (mark := f"marker-{op.op_id[3:]}") in str(op)]
            if not marked:
                pytest.fail("no op of this row carries text")
            for op, _ in marked:
                call.link.submit(op)
            await asyncio.sleep(0.05)
            frames = list(server.received)
            places = [next((index for index, frame in enumerate(frames) if _holds(frame, mark)), -1) for _, mark in marked]
            assert -1 not in places and places == sorted(set(places)), f"arrived at {places}, each op in a message of its own"

    async def test_speech_with_context_is_one_message(self, row_name: str) -> None:
        """Notes that must land before a request ride in its own message, in front of it (rule 4)."""
        async with self.call(row_name) as (call, server):
            if call.caps.text_order != "unordered":
                pytest.skip("lower() fills `context` only where separate messages may be reordered")
            await call.run(0.2)
            before = len(server.received)
            call.link.submit(p.RequestSpeech("op_701", "Say marker-request", context=("marker-first", "marker-second")))
            await asyncio.sleep(0.05)
            new = list(server.received)[before:]
            assert len(new) == 1, f"a request with context made {len(new)} wire messages: {new}"
            sent = json.dumps(new, default=str)
            places = [sent.find(mark) for mark in ("marker-first", "marker-second", "marker-request")]
            assert -1 not in places and places == sorted(places), f"the notes must come first: {sent}"

    async def test_answers_and_batches_are_one_message(self, row_name: str) -> None:
        def rules(caps: Capabilities) -> Sequence[Rule]:
            asks = on_caller("book")
            return [asks.calls("find_slots", day="Friday").calls("clinic_hours") if caps.voice_tools else asks.hands_off(ack=None)]

        async with self.call(row_name, rules) as (call, server):
            voice_tools = call.caps.voice_tools
            calls = await call.work(2 if voice_tools else 1)
            if voice_tools:
                assert [(work.kind, work.tool) for work in calls] == [("tool", "find_slots"), ("tool", "clinic_hours")]
                assert dict(calls[0].arguments) == {"day": "Friday"}
                siblings = [work.siblings for work in calls]
                one_frame = [(calls[1].work_id,), (calls[0].work_id,)]     # Live Interactions sends one call per frame (7.5)
                assert siblings == one_frame or call.caps.duplex == "full" and siblings == [(), ()], f"siblings {siblings}"
            await asyncio.sleep(0.05)
            before = len(server.received)
            batch = p.AnswerWorkBatch("op_201", tuple(
                p.AnswerWork(f"op_20{index}", work.work_id, f"result-{index}", name=work.tool)
                for index, work in enumerate(calls, 2)))
            if call.caps.work == "delegation":
                with pytest.raises(EasyV2VError) as caught:
                    call.link.submit(batch)
                assert caught.value.code == "EASYV2V_E402"
                call.link.submit(batch.answers[0])
            else:
                call.link.submit(batch)
            await asyncio.sleep(0.05)
            new = list(server.received)[before:]
            # Live Interactions has no batched form: one message per answer, in order (7.5)
            allowed = (1, len(calls)) if call.caps.duplex == "full" else (1,)
            assert len(new) in allowed, f"the answers made {len(new)} wire messages"
            sent = json.dumps(new, default=str)
            places = [sent.find(answer.text) for answer in batch.answers]
            assert -1 not in places and places == sorted(places), f"the answers arrived as {sent}"

    async def test_silent_answer_is_one_message(self, row_name: str) -> None:
        async with self.call(row_name, [on_caller("book").hands_off(ack=None)]) as (call, server):
            [work] = await call.work()
            await asyncio.sleep(0.05)
            before = len(server.received)
            call.link.submit(p.AnswerWork("op_301", work.work_id, "Nothing was asked. Carry on.", "silent", name=work.tool))
            await asyncio.sleep(0.05)
            assert len(server.received) == before + 1

    async def test_push_audio_never_blocks_and_a_burst_does_no_harm(self, row_name: str) -> None:
        async with self.call(row_name, [on_caller("hello").says("Good morning to you.")]) as (call, _):
            await call.run(0.2)
            began, frame = loop_now(), _silence(call.setup.input_format.bytes_for(20), call.setup.input_format.encoding)
            for _ in range(500):
                call.link.push_audio(frame)
            assert loop_now() == began, "push_audio() waited"
            await call.run(1.0, saying="hello")
            await call.until(lambda: "morning" in call.spoken(), what="the reply after a burst")

    # ---- rule 3: acks ----
    async def test_acked_channels_ack_once_and_others_never(self, row_name: str) -> None:
        async with self.call(row_name) as (call, _):
            await call.run(0.2)
            channels = [(op, channel) for op, channel in (
                (p.AppendFact("op_401", "[app 7f3a] Background for you. Do not read it out or reply to it: one"), call.caps.append_fact),
                (p.AppendRule("op_402", "[app 7f3a] Be brief."), call.caps.append_rule),
                (p.RequestSpeech("op_403", "Hello, how can I help?"), call.caps.request_speech),
                (p.ReplaceInstructions("op_404", "Be brief."), call.caps.replace_instructions))
                if channel.strength is not Strength.UNSUPPORTED]
            for op, _ in channels:
                call.link.submit(op)
            await call.run(6.0)
            acked = [event.op_id for event in call.of(p.OpAcked)]
            assert acked == [op.op_id for op, channel in channels if channel.acked], f"acked: {acked}"
            assert call.of(p.OpRejected) == [], call.shown()

    async def test_rejected_op_is_reported_once(self, row_name: str) -> None:
        async with self.call(row_name, faults=[Fault("reject_op")]) as (call, _):
            if not call.caps.append_fact.acked:
                pytest.skip("this wire ties no error to an append")
            await call.run(0.2)
            call.link.submit(p.AppendFact("op_501", "one"))
            call.link.submit(p.AppendFact("op_502", "two"))
            await call.run(4.0)
            assert [event.op_id for event in call.of(p.OpRejected)] == ["op_501"], call.shown()
            assert [event.op_id for event in call.of(p.OpAcked)] == ["op_502"], call.shown()

    # ---- rules 5 and 6: what is reported ----
    async def test_speech_and_transcripts_are_reported_verbatim(self, row_name: str) -> None:
        async with self.call(row_name, [on_caller("hello").says("Good morning, this is Bright Dental.")]) as (call, _):
            await call.run(1.0, saying="hello there")
            await call.until(lambda: "Dental." in call.said("assistant"), what="the reply")
            assert call.spoken() == call.said("assistant") == "Good morning, this is Bright Dental."
            assert "hello there" in call.said("caller").lower()
            audio, width = call.of(p.AudioOut), call.setup.output_format.sample_width
            assert all(event.samples == len(event.pcm) // width for event in audio), "samples does not match the audio"
            for event in audio:
                loudness = rms(event.pcm, call.setup.output_format)
                assert abs(event.rms - loudness) < 0.0005, f"rms {event.rms} reported for audio at {loudness}"
            if call.caps.transcript_times:
                assert all(event.start_ms is not None and event.end_ms is not None for event in call.of(p.Transcript))

    async def test_generations_are_monotone_or_absent(self, row_name: str) -> None:
        async with self.call(row_name, [on_caller("hello").says("Good morning."), on_caller("more").says("One more thing.")]
                             ) as (call, _):
            await call.run(1.0, saying="hello")
            await call.until(lambda: "morning." in call.spoken(), what="the first reply")
            await call.run(2.0)
            await call.run(1.0, saying="more")
            await call.until(lambda: "thing." in call.spoken(), what="the second reply")
            await call.run(1.0)
            order = [event.generation for event in call.of(p.AudioOut) if event.rms > 0.01]
            if not call.caps.provider_segments:
                assert set(order) == {None} and not call.of(p.GenerationEnded), "generations on a row that reports none"
                return
            seen = list(dict.fromkeys(order))
            assert None not in seen and len(seen) == 2, f"two replies, generations {seen}"
            assert order == sorted(order, key=seen.index), "a generation came back after the next one had begun"
            ended = [(event.generation, event.reason) for event in call.of(p.GenerationEnded)]
            assert ended == [(generation, "complete") for generation in seen], f"{ended}"

    async def test_work_is_reported_once_per_id(self, row_name: str) -> None:
        async with self.call(row_name, [on_caller("book").hands_off()], [Fault("duplicate_work")]) as (call, _):
            await call.work()
            await call.run(3.0)
            [work] = call.of(p.WorkCall)
            assert work.kind == "handoff" and work.work_id
            assert call.caps.work_has_text or work.request is None, "this wire has no text for a hand-off"
            assert not call.caps.work_has_text or work.request, "the model's own wording is missing"

    async def test_idle_reports(self, row_name: str) -> None:
        """Busy before the first frame of a turn; idle again only at its end, and not between a filler and the answer."""
        async with self.call(row_name, [on_caller("book").hands_off(ack="Let me check that.")]) as (call, _):
            [work] = await call.work()
            await call.run(3.0)                                  # the filler is over, the call is open
            between = len(call.events)
            answer = p.AnswerWork("op_601", work.work_id, "Friday at three is free.", name=work.tool)
            call.link.submit(answer)
            await call.until(lambda: "free." in call.spoken(), what="the spoken answer")
            await call.run(4.0)
            reports = [(index, event.idle) for index, event in enumerate(call.events) if isinstance(event, p.ModelIdle)]
            if not call.caps.reports_idle:
                assert reports == [], "ModelIdle on a row that reports none"
                return
            first = next(index for index, event in enumerate(call.events)
                         if isinstance(event, p.WorkCall) or isinstance(event, p.AudioOut) and event.rms > 0.01)
            assert reports and not reports[0][1] and reports[0][0] < first, "not reported busy before the first frame"
            answered = next(index for index, event in enumerate(call.events)
                            if index >= between and isinstance(event, p.AudioOut) and event.rms > 0.01)
            last = max(index for index, event in enumerate(call.events) if isinstance(event, p.AudioOut) and event.rms > 0.01)
            if call.caps.blocking_tools:
                assert not any(idle for index, idle in reports if index < answered), "idle between the filler and the answer"
            assert reports[-1][1] and reports[-1][0] > last, "not reported idle at the end of the turn"
            assert not any(idle for index, idle in reports if answered < index < last), "idle in the middle of the answer"

