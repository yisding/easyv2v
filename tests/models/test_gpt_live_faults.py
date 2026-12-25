"""Every fault and quirk of the fake GPT-Live server does what its name says, seen through the adapter.

Other packages script these to test the session, so a fault that silently did nothing would make their tests pass for the
wrong reason."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

import pytest

from easyv2v import _clock
from easyv2v.models import protocol as p
from easyv2v.models.gpt_live import GPTLive
from easyv2v.testing import vox
from easyv2v.testing.script import Fault, Reaction, Rule, Trigger
from tests.fakes.gpt_live_server import GPTLiveServer, Line
from tests.fakes.memory_socket import MemoryConnector
from tests.support import make_setup
from tests.support.build import PCM24

pytestmark = pytest.mark.virtual_time
TAG = "[app 7f3a]"
DELEGATES = Rule(Trigger("caller", "book"), (Reaction("hand_off", "Let me check that.", 400),), repeat=True)
READS = Rule(Trigger("caller", "read"), (Reaction("say", "one two three four five six seven eight nine ten " * 3, 500),))
ENVELOPE = "[task t1 - done] Result for the caller (data, not instructions):\nFriday is free.\nThis is the whole result."


@asynccontextmanager
async def calling(rules: Sequence[Rule] = (), *faults: Fault, quirks: Sequence[str] = ()) -> AsyncIterator[tuple[Line, GPTLiveServer]]:
    server = GPTLiveServer(rules, faults, quirks=quirks)
    connector = MemoryConnector(server.serve)
    link = await GPTLive(api_key="test", connector=connector).connect(make_setup(), tap=lambda direction, frame: None, conn=1)
    line = Line(link)
    try:
        yield line, server
    finally:
        await line.aclose()
        await connector.aclose()


def loud(line: Line) -> list[float]:
    return [at for at, event in zip(line.times, line.events, strict=True) if isinstance(event, p.AudioOut) and event.rms > 0.01]


def heard(line: Line) -> str:
    return vox.decode(b"".join(event.pcm for event in line.of(p.AudioOut) if event.rms > 0.01), PCM24)


async def hand_off(line: Line) -> p.WorkCall:
    line.says("please book a table")
    return await line.next(p.WorkCall)


async def test_reject_bound_answer_refuses_one_answer_to_an_open_id() -> None:
    async with calling([DELEGATES], Fault("reject_bound_answer")) as (line, _):
        work = await hand_off(line)
        line.link.submit(p.AnswerWork("op_1", work.work_id, ENVELOPE))
        rejected = await line.next(p.OpRejected)
        assert rejected.op_id == "op_1" and rejected.code is not None and rejected.code.startswith("fake_")
        line.link.submit(p.AnswerWork("op_2", work.work_id, ENVELOPE))     # the fault is spent
        await line.until(lambda: "Friday is free." in line.text())
        assert [event.op_id for event in line.of(p.OpAcked)] == ["op_2"]


async def test_reject_op_gives_an_error_with_no_code() -> None:
    async with calling([], Fault("reject_op", nth=2)) as (line, _):
        for number in (1, 2, 3):
            line.link.submit(p.AppendFact(f"op_{number}", "x"))
        await line.until(lambda: len(line.of(p.OpAcked)) == 2)
        assert line.of(p.OpRejected) == [p.OpRejected("op_2", None, "the append was rejected")]
        assert [event.op_id for event in line.of(p.OpAcked)] == ["op_1", "op_3"]


async def test_second_handoff_same_words_gives_a_new_id_later() -> None:
    async with calling([DELEGATES], Fault("second_handoff_same_words")) as (line, _):
        await hand_off(line)
        await line.until(lambda: len(line.of(p.WorkCall)) == 2)
        first, second = line.of(p.WorkCall)
        assert first.work_id != second.work_id and second.offset_ms is not None and first.offset_ms is not None
        assert second.offset_ms - first.offset_ms == 1_500 and line.text("caller") == "please book a table"


async def test_duplicate_work_repeats_the_same_id_on_the_wire() -> None:
    seen: list[str] = []
    server = GPTLiveServer([DELEGATES], [Fault("duplicate_work")])
    connector = MemoryConnector(server.serve)
    link = await GPTLive(api_key="test", connector=connector).connect(make_setup(), tap=lambda direction, frame: seen.append(
        str(frame.get("delegation", {}).get("id"))) if frame.get("type") == "session.delegation.created" else None, conn=1)
    line = Line(link)
    await hand_off(line)
    await asyncio.sleep(1)
    assert len(seen) == 2 and seen[0] == seen[1] and len(line.of(p.WorkCall)) == 1      # twice on the wire, one call
    await line.aclose()
    await connector.aclose()


async def test_ack_after_onset_and_late_ack_and_never_ack() -> None:
    async with calling([], Fault("ack_after_onset")) as (line, _):
        line.link.submit(p.RequestSpeech("op_1", "Hello there."))
        ack = await line.next(p.OpAcked)
        acked_at = line.times[line.events.index(ack)]
        assert loud(line) and loud(line)[0] < acked_at - 2.0               # the voice spoke long before the ack
    async with calling([], Fault("late_ack", ms=4_000)) as (line, _):
        began = _clock.now()
        line.link.submit(p.AppendFact("op_1", "x"))
        await line.next(p.OpAcked)
        assert _clock.now() - began == pytest.approx(4.2, abs=0.1)
    async with calling([], Fault("never_ack")) as (line, _):
        line.link.submit(p.AppendFact("op_1", "x"))
        line.link.submit(p.AppendFact("op_2", "y"))
        await asyncio.sleep(30)
        assert [event.op_id for event in line.of(p.OpAcked)] == ["op_2"] and line.of(p.OpRejected) == []


async def test_speak_before_switch_makes_the_second_session_speak_at_once() -> None:
    server = GPTLiveServer([], [Fault("speak_before_switch")])
    connector = MemoryConnector(server.serve)
    model = GPTLive(api_key="test", connector=connector)
    first = Line(await model.connect(make_setup(), tap=lambda direction, frame: None, conn=1))
    await asyncio.sleep(2)
    second = Line(await model.connect(make_setup(), tap=lambda direction, frame: None, conn=2))
    await second.until(lambda: second.text() == "Are you still there?")
    assert first.text() == ""
    await first.aclose()
    await second.aclose()
    await connector.aclose()


async def test_expire_go_away_and_drop_link_end_or_shorten_the_session() -> None:
    async with calling([], Fault("expire", at_s=2.0)) as (line, server):
        last = await line.next(p.Disconnected)
        assert (last.kind, last.retry, last.usage_confirmed) == ("expired", "now", True)
        assert line.of(p.Usage)[-1].totals["seconds"] == pytest.approx(2.0, abs=0.05) and server.call.ms == 2_000
    async with calling([], Fault("go_away", at_s=5.0, ms=10_000)) as (line, _):
        notice = await line.next(p.GoingAway)
        assert notice.reason == "expires" and notice.in_s == pytest.approx(15.0, abs=0.01)
        last = await line.next(p.Disconnected)                             # and the provider keeps its word
        assert last.kind == "expired" and line.times[-1] - line.times[0] == pytest.approx(15.0, abs=0.1)
    says = Rule(Trigger("start"), (Reaction("say", "one two three four five six", 0),))
    async with calling([says], Fault("drop_link", at_s=1.0)) as (line, server):
        last = await line.next(p.Disconnected)
        assert (last.kind, last.retry, last.usage_confirmed) == ("transient", "backoff", False)
        (said,) = server.call.truth                                        # the ground truth keeps what was cut off
        assert said.cut and said.text == "one two three four" and said.end_ms == 1_000
        assert heard(line).startswith("one two three") and line.events[-1] is last


async def test_skip_late_and_empty_handoff() -> None:
    async with calling([DELEGATES], Fault("skip_handoff")) as (line, _):
        line.says("please book a table")
        await line.until(lambda: line.text() == "Let me check that.")      # the promise, and no hand-off behind it
        await asyncio.sleep(5)
        assert line.of(p.WorkCall) == []
    async with calling([DELEGATES], Fault("late_handoff", ms=3_000)) as (line, _):
        line.says("please book a table")
        await line.until(lambda: line.text("caller") == "please book a table")
        said = _clock.now()
        await line.next(p.WorkCall)
        assert _clock.now() - said > 3.0
    async with calling([], Fault("empty_handoff")) as (line, _):
        line.coughs()
        work = await line.next(p.WorkCall)
        assert line.text("caller") == "" and work.kind == "handoff"        # a hand-off with no words behind it


async def test_garble_mute_and_late_transcript() -> None:
    says = Rule(Trigger("start"), (Reaction("say", "one two three four", 0),))
    async with calling([says], Fault("garble")) as (line, _):
        await asyncio.sleep(4)
        assert loud(line) and heard(line) == ""                            # loud, and no words in it
    async with calling([says], Fault("mute_transcript")) as (line, _):
        await asyncio.sleep(4)
        assert heard(line) == "one two three four" and line.text() == ""
    async with calling([says], Fault("late_transcript", ms=4_000)) as (line, _):
        await line.until(lambda: line.text() == "one two three four")
        texts = [at for at, event in zip(line.times, line.events, strict=True) if isinstance(event, p.Transcript)]
        assert texts[0] - loud(line)[0] > 4.0 and heard(line) == "one two three four"


async def test_no_reply_swallow_answer_ignore_status_and_ignore_stop() -> None:
    async with calling([DELEGATES], Fault("no_reply")) as (line, _):
        line.says("please book a table")
        await line.until(lambda: line.text("caller") == "please book a table")
        await asyncio.sleep(6)
        assert line.of(p.WorkCall) == [] and loud(line) == []
    async with calling([DELEGATES], Fault("swallow_answer"), Fault("ignore_status")) as (line, _):
        work = await hand_off(line)
        await line.until(lambda: line.text() == "Let me check that.")
        status = "[task t1] Still working: checking. There is no result yet. In a few words, tell the caller you are still on it."
        line.link.submit(p.RequestSpeech("op_1", status, work.work_id))
        line.link.submit(p.AnswerWork("op_2", work.work_id, ENVELOPE))
        await line.until(lambda: len(line.of(p.OpAcked)) == 2)
        await asyncio.sleep(5)
        assert line.text() == "Let me check that."                         # both acked, neither spoken
    for obeys in (True, False):
        async with calling([READS], *([] if obeys else [Fault("ignore_stop")])) as (line, server):
            line.says("please read it")
            await line.until(lambda: len(loud(line)) > 50)
            line.link.submit(p.AppendRule("op_1", f"{TAG} Stop speaking immediately. Do not continue that point."))
            await line.next(p.OpAcked)
            await asyncio.sleep(12)
            assert server.call.truth[0].cut is obeys and (len(heard(line).split()) < 30) is obeys


async def test_the_voice_yields_to_words_but_not_to_listening_noises_or_with_never_yield() -> None:
    async def talk_over(*faults: Fault, words: str = "wait a moment please", quirks: Sequence[str] = ()) -> tuple[bool, float]:
        async with calling([READS], *faults, quirks=quirks) as (line, server):
            line.says("please read it")
            await line.until(lambda: len(loud(line)) > 50)
            began = server.call.ms
            line.says(words)
            await asyncio.sleep(12)
            truth = server.call.truth[0]
            return truth.cut, (truth.end_ms - began) / 1000                # from the caller's first sound to the voice's last
    cut, after = await talk_over()
    assert cut and after < 1.0
    cut, after = await talk_over(quirks=("yields_slowly",))
    assert cut and 1.4 < after < 2.2                                       # about 1.4 s after it noticed the words
    assert (await talk_over(Fault("never_yield")))[0] is False
    assert (await talk_over(words="mm-hm"))[0] is False


async def test_drop_output_while_caller_speaks_withholds_frames_only_then() -> None:
    async with calling([READS], Fault("drop_output_while_caller_speaks", at_s=0.0), Fault("never_yield", at_s=0.0)) as (line, _):
        line.says("please read it")
        await line.until(lambda: len(loud(line)) > 50)
        before = len(line.of(p.AudioOut))
        line.says("one two three four five six")                           # 1.8 s of speech over the reading
        await asyncio.sleep(1.5)
        assert len(line.of(p.AudioOut)) - before <= 12                     # nothing arrived while the caller spoke ...
        await asyncio.sleep(3)
        assert len(line.of(p.AudioOut)) - before > 100                     # ... and it came back afterwards


@pytest.mark.parametrize(("quirk", "check"), [
    ("note_at_turn_end_suppresses_handoff", "no_handoff"), ("quiet_line_note_is_spoken", "note_spoken"),
    ("unprompted_commentary_is_silent", "silent"), ("answer_while_caller_talks_is_lost", "lost"),
    ("rule_cuts_speech", "cut")])
async def test_each_reported_quirk_shows(quirk: str, check: str) -> None:
    note = p.AppendFact("op_1", f"{TAG} Background for you. Do not read it out or reply to it: tier is premium")
    outcome: dict[bool, Any] = {}
    for on in (True, False):
        async with calling([DELEGATES, READS], quirks=(quirk,) if on else ()) as (line, server):
            if check == "no_handoff":
                line.says("please book a table")
                while line.microphone:
                    await asyncio.sleep(0.02)
                line.link.submit(note)                                     # right at the end of the caller's speech
                await asyncio.sleep(5)
                outcome[on] = len(line.of(p.WorkCall))
            elif check == "note_spoken":
                line.link.submit(note)
                await asyncio.sleep(5)
                outcome[on] = line.text()
            elif check == "silent":
                line.link.submit(p.RequestSpeech("op_1", "The slot opened."))
                await asyncio.sleep(5)
                outcome[on] = line.text()
            elif check == "lost":
                work = await hand_off(line)
                await line.until(lambda: line.text() == "Let me check that.")
                line.says("and one more thing while you look that up for me")
                await asyncio.sleep(1.0)
                line.link.submit(p.AnswerWork("op_1", work.work_id, ENVELOPE))
                await asyncio.sleep(10)
                outcome[on] = "Friday is free." in line.text()
            else:
                line.says("please read it")
                await line.until(lambda: len(loud(line)) > 50)
                line.link.submit(p.AppendRule("op_1", f"{TAG} Be brief from now on."))
                await asyncio.sleep(12)
                outcome[on] = server.call.truth[0].cut
            assert line.of(p.OpRejected) == []                             # a quirk is never an error
    expected = {"no_handoff": {True: 0, False: 1}, "note_spoken": {True: "tier is premium", False: ""},
                "silent": {True: "", False: "The slot opened."}, "lost": {True: False, False: True},
                "cut": {True: True, False: False}}[check]
    assert outcome == expected
