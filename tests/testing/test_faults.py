"""Every fault can be injected, and does what its name says. Each check also runs without the fault, and must not hold."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, get_args

import pytest

from easyv2v._clock import now as loop_now
from easyv2v.errors import EasyV2VError
from easyv2v.models import protocol as p
from easyv2v.prompts import text as prompts
from easyv2v.testing.script import Fault, FaultName, on_caller, on_start
from easyv2v.testing.scripted import ScriptedVoiceModel
from tests.support.build import BIDI, DUPLEX, LIVE, TURN_BASED
from tests.testing.kit import Talk, talking

pytestmark = pytest.mark.virtual_time
TAG = "7f3a"
LONG = "one two three four five six seven eight nine ten eleven twelve"
Check = Callable[..., Awaitable[bool]]


def _sound(talk: Talk) -> bool:
    return any(event.rms > 0.01 for event in talk.of(p.AudioOut))


def _ended(talk: Talk, kind: str) -> bool:
    return any(event.kind == kind for event in talk.of(p.Disconnected))


async def slow_start(**faults: Any) -> bool:
    began = loop_now()
    async with talking(**faults):
        return loop_now() - began >= 5.0


async def start_error(**faults: Any) -> bool:
    try:
        async with talking(**faults):
            return False
    except EasyV2VError as problem:
        return problem.code == "EASYV2V_E302"


async def _append(**faults: Any) -> tuple[float | None, float | None, Talk]:
    """When a request to speak was acked, and when its first word sounded, both from the submit."""
    async with talking(**faults) as talk:
        await talk.run(0.5)
        start = loop_now()
        talk.link.submit(p.RequestSpeech("op_1", "Bring your card."))
        await talk.run(8.0)
        acks, sounds = talk.at(p.OpAcked), talk.at(p.AudioOut)
        return (acks[0] - start if acks else None), (sounds[0] - start if sounds else None), talk


async def never_ack(**faults: Any) -> bool:
    acked, sounded, _ = await _append(**faults)
    return acked is None and sounded is None


async def late_ack(**faults: Any) -> bool:
    acked, sounded, _ = await _append(**faults)
    return acked is not None and sounded is not None and 3.0 <= acked <= sounded


async def ack_after_onset(**faults: Any) -> bool:
    acked, sounded, _ = await _append(**faults)
    return acked is not None and sounded is not None and sounded < 1.5 < acked


async def reject_op(**faults: Any) -> bool:
    acked, sounded, talk = await _append(**faults)
    return [event.op_id for event in talk.of(p.OpRejected)] == ["op_1"] and acked is None and sounded is None


async def _booking(*, like: str = LIVE, wait: float = 1.0, **faults: Any) -> Talk:
    """A hand-off, and its answer `wait` seconds later if the call is still up."""
    async with talking([on_caller("book").hands_off(ack=None)], like=like, **faults) as talk:
        await talk.run(1.2, saying="please book me")
        await talk.run(wait)
        if talk.of(p.WorkCall):
            talk.answer(talk.of(p.WorkCall)[0])
        await talk.run(6.0)
        return talk


async def reject_bound_answer(**faults: Any) -> bool:
    talk = await _booking(**faults)
    return [event.op_id for event in talk.of(p.OpRejected)] == ["op_answer"] and not talk.heard("Friday")


async def drop_link(**faults: Any) -> bool:
    talk = await _booking(**faults)
    return _ended(talk, "transient") and not talk.of(p.WorkCall)


async def drop_after_write(**faults: Any) -> bool:
    talk = await _booking(**faults)
    return _ended(talk, "transient") and len(talk.of(p.WorkCall)) == 1 and not talk.heard("Friday")


async def expire(**faults: Any) -> bool:
    return _ended(await _booking(**faults), "expired")


async def go_away(**faults: Any) -> bool:
    talk = await _booking(wait=8.0, **faults)
    notice = talk.of(p.GoingAway)
    return len(notice) == 1 and notice[0].in_s == 10.0 and _ended(talk, "expired")


async def compact(**faults: Any) -> bool:
    used = [event.ratio for event in (await _booking(**faults)).of(p.ContextUsage)]
    return any(after < before / 2 for before, after in zip(used, used[1:], strict=False))


async def mute_transcript(**faults: Any) -> bool:
    talk = await _booking(**faults)
    return talk.heard("Friday at three.") and not talk.said("assistant")


async def late_transcript(**faults: Any) -> bool:
    talk = await _booking(**faults)
    text = talk.at(p.Transcript, who="assistant")
    return talk.heard("Friday at three.") and (not text or text[0] - talk.at(p.AudioOut)[0] > 3.5)


async def garble(**faults: Any) -> bool:
    talk = await _booking(**faults)
    return _sound(talk) and not talk.spoken()


async def skip_handoff(**faults: Any) -> bool:
    return not (await _booking(**faults)).of(p.WorkCall)


async def late_handoff(**faults: Any) -> bool:
    talk = await _booking(**faults)
    return talk.at(p.WorkCall)[0] - talk.began > 4.0


async def duplicate_work(**faults: Any) -> bool:
    talk = await _booking(**faults)
    assert len(talk.of(p.WorkCall)) == 1, "reported once per id (rule 6 of 5.2)"
    return sum(frame["type"] == "work_call" for way, frame in talk.wire if way == "in") == 2


async def second_handoff_same_words(**faults: Any) -> bool:
    ids = [work.work_id for work in (await _booking(**faults)).of(p.WorkCall)]
    return len(set(ids)) == 2


async def swallow_answer(**faults: Any) -> bool:
    talk = await _booking(**faults)
    return "op_answer" in talk.acked and not talk.heard("Friday")


async def withdraw_work(**faults: Any) -> bool:
    talk = await _booking(like=BIDI, wait=0.2, strict=False, **faults)
    return len(talk.of(p.WorkWithdrawn)) == 1


async def empty_handoff(**faults: Any) -> bool:
    async with talking(**faults) as talk:
        await talk.run(0.5)
        for _ in range(20):                                    # a cough: loud, and no word in it
            talk.link.push_audio(b"\x70\x17" * (talk.setup.input_format.bytes_for(20) // 2))
            await asyncio.sleep(0.02)
        await talk.run(2.0)
        return [work.request for work in talk.of(p.WorkCall)] == [None]


async def ignore_status(**faults: Any) -> bool:
    async with talking([on_caller("book").hands_off(ack=None)], **faults) as talk:
        work = await talk.book()
        talk.link.submit(p.RequestSpeech("op_1", prompts.status("t1", "checking the calendar"), work_id=work.work_id))
        await talk.run(5.0)
        return not talk.heard("Still working")


async def no_reply(**faults: Any) -> bool:
    async with talking(**faults) as talk:
        await talk.run(5.0, saying="hello")
        return not _sound(talk)


async def _barge_in(*, like: str = LIVE, **faults: Any) -> Talk:
    async with talking([on_start().says(f"{LONG} {LONG}", after_ms=0), on_caller("wait").ignores()], like=like, **faults) as talk:
        await talk.run(1.0)
        talk.mark = loop_now()
        await talk.run(9.0, saying="wait please stop now")
        return talk


async def drop_output_while_caller_speaks(**faults: Any) -> bool:
    talk = await _barge_in(quirks=["yields_slowly"], **faults)
    first = talk.mark
    return not [time for time in talk.at(p.AudioOut) if first + 0.1 < time < first + 1.0]


async def never_yield(**faults: Any) -> bool:
    return not (await _barge_in(**faults)).voice.truth[0].interrupted


async def late_interrupted(**faults: Any) -> bool:
    talk = await _barge_in(like=TURN_BASED, **faults)
    [when] = talk.at(p.GenerationEnded)
    return when - talk.mark > 1.5


async def ignore_stop(**faults: Any) -> bool:
    async with talking([on_start().says(LONG, after_ms=0)], **faults) as talk:
        await talk.run(1.0)
        talk.link.submit(p.AppendRule("op_1", prompts.stop_order(TAG)))
        await talk.run(6.0)
        return not talk.voice.truth[0].interrupted


async def speak_before_switch(**faults: Any) -> bool:
    async with talking(conn=2, **faults) as talk:
        await talk.run(1.0)
        return _sound(talk) and len(talk.of(p.WorkCall)) == 1


async def reorder_text(**faults: Any) -> bool:
    """The question is read before the note that answers it, so the pointer finds nothing."""
    async with talking(like=BIDI, **faults) as talk:
        talk.link.submit(p.AppendFact("op_1", prompts.fenced_fact(TAG, "r7", "The slot is open.")))
        talk.link.submit(p.RequestSpeech("op_2", prompts.pointer(TAG, "r7")))
        await talk.run(4.0)
        return not talk.heard("The slot is open.")


CHECKS: dict[str, Check] = {check.__name__: check for check in (
    slow_start, start_error, never_ack, late_ack, ack_after_onset, reject_op, reject_bound_answer, drop_link, drop_after_write,
    expire, compact, mute_transcript, late_transcript, drop_output_while_caller_speaks, garble, skip_handoff, late_handoff,
    empty_handoff, duplicate_work, second_handoff_same_words, swallow_answer, ignore_status, late_interrupted, never_yield,
    ignore_stop, withdraw_work, no_reply, go_away, speak_before_switch, reorder_text)}


@pytest.mark.parametrize("name", get_args(FaultName))
async def test_every_fault_is_injectable(name: FaultName) -> None:
    assert await CHECKS[name](faults=[Fault(name)]), f"{name} changed nothing"
    assert not await CHECKS[name](), f"{name}: the same happens without the fault"


async def test_fault_nth_and_at_s() -> None:
    async with talking([on_caller("book").hands_off(ack=None).always()], faults=[Fault("skip_handoff", nth=2)]) as talk:
        for _ in range(3):
            await talk.run(3.0, saying="please book me")
        assert len(talk.of(p.WorkCall)) == 2 and talk.at(p.WorkCall)[1] - talk.at(p.WorkCall)[0] > 5.0
    for name, ended in (("drop_link", "transient"), ("expire", "expired")):
        async with talking(faults=[Fault(name, at_s=2.0)]) as talk:          # type: ignore[arg-type]
            await talk.run(3.0)
            assert _ended(talk, ended) and abs(talk.at(p.Disconnected)[0] - talk.began - 2.0) < 0.05
    async with talking(faults=[Fault("empty_handoff", at_s=1.0)]) as talk:
        await talk.run(2.0)
        assert [work.request for work in talk.of(p.WorkCall)] == [None]


def test_a_fault_that_the_wire_cannot_have_is_refused() -> None:
    for like, name in ((BIDI, "late_ack"), (LIVE, "withdraw_work"), (LIVE, "reorder_text"), (LIVE, "no_such_fault"),
                       (TURN_BASED, "withdraw_work"), (DUPLEX, "withdraw_work"), (DUPLEX, "late_interrupted")):
        with pytest.raises(ValueError):
            ScriptedVoiceModel(like=like, faults=[Fault(name)])              # type: ignore[arg-type]
