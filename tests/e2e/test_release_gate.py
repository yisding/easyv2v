"""T23, the release gate: on an ordinary turn, balanced steering delays no frame of the voice.

The same ten turns are played twice, once with every feature that balanced has on and once with none of them. The voice
generates the same speech at the same moments, so any difference in when it is played was made by us."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from easyv2v import (
    Answer,
    ConversationView,
    DirectorPolicy,
    Guide,
    Monitor,
    Session,
    Speech,
    Stage,
    ToolRule,
    _clock,
)
from easyv2v.audio.pcm import rms
from easyv2v.events import Event, HoldChanged, Problem, QuestionAnswered, StageChanged
from easyv2v.models import model_row
from easyv2v.testing import (
    Call,
    Caller,
    ScriptedBrain,
    ScriptedVoiceModel,
    assert_no_added_delay,
    assert_task,
    assert_tool_ran,
    on_caller,
)
from easyv2v.testing.loop import VirtualTimeLoop
from easyv2v.transports import MemoryTransport

pytestmark = pytest.mark.virtual_time

LIVE, BIDI = "openai/gpt-live-1.2", "gemini/gemini-live-1"
EVERY_S = 15.0                                             # from one turn to the next: longer than any work takes
FRAME_S = 0.02
ORDINARY = {                                               # what the caller says -> what the voice answers by itself
    "hello": "good morning this is the front desk", "opening": "we are open from nine to five on weekdays",
    "parking": "there is parking behind the building", "dentists": "two dentists work here and both take new patients",
    "children": "yes we treat children from the age of three", "wheelchair": "there is a ramp at the side door",
    "card": "you can pay by card or in cash", "nervous": "that is fine many people are and we take our time"}
TURNS = (*list(ORDINARY)[:4], "refund", *list(ORDINARY)[4:6], "book", *list(ORDINARY)[6:])


@dataclass
class Played:
    """What one of the two calls left behind."""
    session: Session
    voice: ScriptedVoiceModel
    origin: float
    frames: dict[str, list[float]] = field(default_factory=dict)       # turn -> when each voiced frame of its reply was played
    events: list[Event] = field(default_factory=list)


async def ten_turns(like: str, *, during: Callable[[Session, int], object] = lambda session, turn: None, **options: Any) -> Played:
    rules = [on_caller(word).says(reply) for word, reply in ORDINARY.items()]
    rules += [on_caller("refund").promises("Sure, let me check that."), on_caller("book").hands_off(ack="One moment please."),
              on_caller("yes").says("thank you")]
    voice, caller = ScriptedVoiceModel(rules, like=like), Caller()
    session = Session(model=voice, transport=caller.transport, journal=False, **options)
    call = Played(session, voice, _clock.now())
    session.subscribe(Event, call.events.append)
    async with session:
        for number, word in enumerate(TURNS):
            await asyncio.sleep(call.origin + 1.0 + number * EVERY_S - _clock.now())
            during(session, number)
            await caller.says(f"well {word} please" if word != "refund" else "I want a refund", over=True)
            if word == "book":
                await asyncio.sleep(call.origin + 1.0 + (number + 0.6) * EVERY_S - _clock.now())
                await caller.says("yes please", over=True)
        await asyncio.sleep(EVERY_S)
    line = caller.transport
    assert isinstance(line, MemoryTransport)
    fmt, size = line.output_format, line.output_format.bytes_for(20)
    for run, pcm, _ in line.played_runs():
        for index in range(len(pcm) // size):
            if rms(pcm[index * size:(index + 1) * size], fmt) > 0.003:
                at = round(run.at + index * FRAME_S - call.origin, 6)
                call.frames.setdefault(TURNS[int((at - 1.0) // EVERY_S)], []).append(at)
    return call


async def everything(like: str, *, profile: str = "balanced", check: Callable[[Speech], None] | None = None) -> Played:
    """Stages, notes, a director, an observing monitor, recovery and a spoken approval, all in one call."""
    async def coach(view: ConversationView) -> Guide:
        await asyncio.sleep(0.4)
        return Guide(f"Mention topic {len(view.turns)} later.", key="coach")
    coach.policy = DirectorPolicy(min_interval_s=1.0)      # type: ignore[attr-defined]

    def during(session: Session, turn: int) -> None:
        session.steer.note(f"This is question {turn + 1}.", key="count")
        session.facts["ready"] = turn >= 3
    desk = ScriptedBrain(Answer("The refund is approved."), Call("book_slot", day="friday"), Answer("Friday is booked."))
    return await ten_turns(
        like, during=during, profile=profile, agent=desk, directors=[coach],
        monitors=[Monitor(check or (lambda speech: None), name="listener")],
        tool_rules={"book_slot": ToolRule(effect="irreversible", confirm="Shall I book {day} for you?")},
        stages=[Stage("welcome", "Be welcoming.", exits={"desk": lambda view: bool(view.facts.get("ready"))}),
                Stage("desk", "Answer briefly.", tools=["book_slot"])])


def assert_everything_happened(call: Played) -> None:
    """Frame times prove nothing about features that were not in use."""
    assert [event.after for event in call.events if isinstance(event, StageChanged)] == ["welcome", "desk"]
    assert_task(call.session, origin="recovered", status="done", told="heard")
    assert [event.kind for event in call.events if isinstance(event, QuestionAnswered)] == ["yes"]
    assert_tool_ran(call.session, "book_slot")
    sent = [receipt for receipt in call.session.report().receipts if receipt.held_ms is not None]
    assert sum(receipt.verb == "note" for receipt in sent) >= 8
    assert sum(receipt.verb == "guide" for receipt in sent) >= 8
    assert not [event for event in call.events if isinstance(event, Problem)
                and event.code not in ("slow_inline_check", "loop_lag")]


def assert_same_frames(call: Played, bare: Played, *, within_s: float = 0.0) -> None:
    for word in ORDINARY:
        ours, theirs = call.frames[word], bare.frames[word]
        assert len(ours) == len(theirs) == len(ORDINARY[word].split()) * 15, f"{word}: a frame is missing"
        late = max(abs(one - other) for one, other in zip(ours, theirs, strict=True))
        assert late <= within_s + 1e-6, f"the reply to {word!r} was played up to {late * 1000:.0f} ms off"


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_balanced_adds_zero_hold(like: str) -> None:
    bare, call = await ten_turns(like), await everything(like)
    assert_everything_happened(call)
    assert_same_frames(call, bare)
    assert not [event for event in call.events if isinstance(event, Problem)]

    # the journal's clocks say the same
    assert_no_added_delay(call.session)
    latency = call.session.report().latency
    reserve_ms = model_row(*like.split("/")).behaviour.reserve_ms.value
    assert latency.added_hold.count >= len(TURNS) and latency.reserve.max_ms == reserve_ms
    assert not [event for event in call.events if isinstance(event, HoldChanged)], "no hold was ever armed"

    # and against the voice itself: nothing beyond the reserve that is reported, and the frame grid
    for word, reply in ORDINARY.items():
        generated = next(turn.started_at for turn in call.voice.truth if turn.text == reply) - call.origin
        added = call.frames[word][0] - generated
        assert added <= reserve_ms / 1000 + 2 * FRAME_S, f"the reply to {word!r} waited {added * 1000:.0f} ms"


async def test_a_standing_hold_does_not_pass_the_gate() -> None:
    """The same comparison with the strict profile, which holds every utterance: this is what the gate would catch."""
    bare, call = await ten_turns(LIVE), await everything(LIVE, profile="strict")
    with pytest.raises(AssertionError, match="ms off"):
        assert_same_frames(call, bare)
    with pytest.raises(AssertionError, match="held the voice back"):
        assert_no_added_delay(call.session)


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_balanced_adds_zero_hold_with_a_slow_check(like: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A synchronous check that takes 30 ms is moved off the audio loop, and frame times stay within lead_ms.

    Virtual time: the check stops the loop's clock from being read for 30 ms while it runs on the loop, and costs the loop
    nothing in a worker, as with a real thread."""
    loop = asyncio.get_running_loop()
    assert isinstance(loop, VirtualTimeLoop)
    monkeypatch.setattr(_clock, "perf", loop.time)
    calls, in_worker = {"loop": 0, "worker": 0}, False
    real = loop.run_in_executor

    def worker(executor: Any, fn: Callable[..., Any], *args: Any) -> Any:
        nonlocal in_worker
        in_worker = True
        try:
            return real(executor, fn, *args)
        finally:
            in_worker = False
    monkeypatch.setattr(loop, "run_in_executor", worker)

    def slow(speech: Speech) -> None:
        calls["worker" if in_worker else "loop"] += 1
        if not in_worker:
            loop.advance(0.03)
    bare, call = await ten_turns(like), await everything(like, check=slow)
    assert_everything_happened(call)
    assert calls["loop"] == 2 and calls["worker"] > 50, calls
    problems = [event.code for event in call.events if isinstance(event, Problem)]
    assert problems.count("slow_inline_check") == 1 and problems.count("loop_lag") == 2, "both slow runs, and no third"
    lead_ms = Caller().transport.info.lead_ms
    assert_same_frames(call, bare, within_s=lead_ms / 1000)
    assert_no_added_delay(call.session)
