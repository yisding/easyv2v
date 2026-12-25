"""T52 and the K form of T03 with nothing hand-fed: the conversations and the checkers of tests/session, around a session
whose voice is ScriptedVoiceModel and whose caller is heard through the memory transport.

What the model does by itself is set before the call, as rules and faults at the time of the act. The caller speaks real
words, so an utterance takes 300 ms a word; the next one waits for it."""

from __future__ import annotations

import asyncio
import multiprocessing
import random
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any, cast
from unittest import mock

from easyv2v import Block, Monitor, Note, Session, Stage, ToolRule
from easyv2v.events import Problem, QuestionAsked
from easyv2v.models import model_row, protocol as p
from easyv2v.models.capabilities import OutputTiming
from easyv2v.steering.stages import Exit
from easyv2v.testing import Caller, Fault, ScriptedVoiceModel, at
from easyv2v.testing.script import Rule
from tests.session import test_interleavings as base
from tests.session.invariants import UNTRUSTED, Checker
from tests.session.kit import EPOCH_S, Call
from tests.session.test_interleavings import ROWS, Act, Desk

BY_THE_MODEL = {"handoff", "voice", "withdraw", "drop", "going_away", "untranscribed", "reject", "interrupted", "shut_up", "idle"}
BY_THE_CALLER = {"caller_starts", "caller_stops", "caller_words"}
ANY_TIME = ("late_ack", "ack_after_onset", "never_ack", "second_handoff_same_words", "late_handoff", "swallow_answer",
            "late_transcript", "reorder_text", "duplicate_work", "ignore_stop", "garble")


class Voice(ScriptedVoiceModel):
    """The scripted voice, with the checker looking on at both ends of every connection."""
    call: Call
    checker: Checker

    @property
    def links(self) -> Sequence[Any]:
        return self._links

    @property
    def link(self) -> Any:
        return self._links[-1]

    async def connect(self, setup: p.SessionSetup, *, tap: p.WireTap, conn: int) -> p.ModelLink:
        link: Any = await super().connect(setup, tap=tap, conn=conn)
        self.checker.watch_link(link)
        events, number = link.events, len(self._links)

        async def seen() -> AsyncIterator[p.ModelEvent]:
            async for event in events():
                if isinstance(event, p.WorkCall):
                    self.checker.fed_work.setdefault(event.work_id, number)
                elif isinstance(event, p.Disconnected):
                    self.checker.dropped.add(number)
                yield event
                if isinstance(event, p.WorkWithdrawn):               # it counts once the session has handled it
                    self.call.core.post(base._after(partial(self._gone, event.work_ids)))
        link.events = seen
        return cast("p.ModelLink", link)

    def _gone(self, work_ids: Sequence[str]) -> None:
        for work_id in work_ids:
            self.checker.withdrawn.setdefault(work_id, self.call.now)


def by_the_model(acts: list[Act], row: Any, rng: random.Random) -> tuple[list[Rule], list[Fault]]:
    """Acts of the model as rules and faults. What the wire of this row has nothing of is left out."""
    caps, rules, faults = row.capabilities, [], []
    for act in acts:
        when = max(act.at, 0.02)
        if act.do == "voice":
            rules.append(at(when).says(act.text, after_ms=0))
        elif act.do == "handoff" and caps.work != "none":
            rules.append(at(when).hands_off(after_ms=0, ack=rng.choice((None, "Let me check that."))))
        elif act.do == "withdraw" and caps.tool_withdrawal:
            faults.append(Fault("withdraw_work", nth=act.n, ms=rng.randint(20, 2000)))
        elif act.do == "drop":
            faults.append(Fault("drop_link", at_s=when))
        elif act.do == "going_away":
            faults.append(Fault("go_away", at_s=when, ms=2_000))
        elif act.do == "untranscribed":
            faults.append(Fault("mute_transcript", at_s=when))
        elif act.do == "reject":
            faults.append(Fault("reject_op", at_s=when))
        elif act.do == "interrupted" and caps.reports_interruption:
            faults.append(Fault("late_interrupted", at_s=when))
    for name in rng.sample(ANY_TIME, rng.randint(0, 2)):
        if not (name in ("late_ack", "ack_after_onset", "never_ack") and not caps.append_fact.acked
                or name == "reorder_text" and caps.text_order != "unordered"):
            faults.append(Fault(name, nth=rng.randint(1, 3)))          # type: ignore[arg-type]
    return rules, faults


async def play(seed: int, acts: list[Act]) -> list[str]:
    await asyncio.sleep(EPOCH_S)
    rng, like = random.Random(seed), ROWS[seed % len(ROWS)]
    row = model_row(*like.split("/"))
    rules, faults = by_the_model(acts, row, random.Random(seed + 1))
    ahead_ms = rng.choice((0, 2_500))
    voice = Voice(rules, like=like, faults=faults, seed=seed, ahead_ms=ahead_ms, obedience=rng.choice((1.0, 0.7)),
                  yield_ms=rng.choice((200, 1400)), generation_ms=rng.choice((100, 800)))
    desk = Desk(random.Random(seed + 2))
    person = Caller(precision=rng.choice(("device", "device", "mark")), phone=rng.random() < 0.3,
                    network_ms=rng.choice((0, 0, 60)),
                    transport_faults=rng.sample(base.FAULTS, rng.randint(0, 2)))        # type: ignore[arg-type]
    stages = [Stage("a", "Find out what they want.", tools=rng.choice((["look"], ["look", "book", "cancel"])), exits=["b", "c"]),
              Stage("b", "Book it.", tools="all", exits={"a": None, "c": Exit(lambda view: bool(view.facts.get("ok")))},
                    enter=[Note("open until five", key="hours")] if row.capabilities.append_fact.strength else ()),
              Stage("c", "Say goodbye.", tools=[], exits=["a"])]
    trip = Monitor(lambda speech: Block("forbidden") if "forbidden" in speech.text else None, name="words",
                   mode="hold" if rng.random() < 0.5 else "observe")
    session = Session(model=voice, transport=person.transport, agent=desk, journal=False, stages=stages, idle=None,
                      monitors=[trip] if rng.random() < 0.5 else [], profile=rng.choice(("fast", "balanced", "strict")),
                      greeting=rng.choice((None, "Hello there, how are you?")), facts={UNTRUSTED: UNTRUSTED},
                      tool_rules={"look": ToolRule(effect="read"), "book": ToolRule(),
                                  "cancel": ToolRule(effect="irreversible", confirm="Shall I book it for friday?")})
    call = Call(session, voice, person.transport, ack=True)            # type: ignore[arg-type]
    checker = Checker(call)
    voice.call = desk.call = call
    voice.checker = desk.checker = checker
    mouth, speaking = asyncio.Lock(), set[asyncio.Task[None]]()

    async def says(words: str, after_s: float = 0.0) -> None:
        await asyncio.sleep(after_s)
        async with mouth:
            if not call.core.closing:
                checker.spoken.append((call.now, words))
                await person.says(words, over=True)


    async def replies(words: str, blind: bool, after_s: float) -> None:
        """An answer: at any moment, or soon after the end of the question."""
        before, until = person.heard_text.count("for friday?"), call.now + 15.0
        while not blind and person.heard_text.count("for friday?") == before and call.now < until:
            await asyncio.sleep(0.1)
        await says(words, after_s)
    session.subscribe(QuestionAsked, lambda event: speaking.add(asyncio.ensure_future(replies(
        rng.choice(("yes", "yes please", "no")), rng.random() < 0.4, rng.uniform(0.2, 2.0)))))
    await session.start()
    began, issued = call.now, list[Any]()
    for act in acts:
        await asyncio.sleep(max(0.0, began + act.at - call.now))
        if act.do == "caller_starts":
            speaking.add(asyncio.ensure_future(says(act.text)))
        elif act.do not in BY_THE_MODEL | BY_THE_CALLER and not call.core.closing:
            base.perform(call, checker, act, issued)
    await asyncio.sleep(rng.choice((0.0, 3.0, 9.0, 14.0)))
    await session.stop(force=rng.random() < 0.3)
    await asyncio.sleep(2.0)                                            # what the stop left alone runs to its end
    for task in speaking:
        task.cancel()
    checker.finish()
    if unfinished := Counter(desk.started) - Counter(desk.finished):
        checker.fail("I7", f"begun and never finished: {dict(unfinished)}")
    for event in call.got(Problem):
        if event.code in ("internal", "task_failed"):
            checker.fail("bug", event.message)
    for problem in voice._problems:                                     # what `strict` saw: an op that no server would take
        checker.fail("wire", problem)
    if ahead_ms and row.capabilities.output_timing is OutputTiming.AHEAD:      # frames that came early wait their turn:
        return [text for text in checker.violations if not text.startswith("I19:")]      # I19 counts only when none did
    return checker.violations


def check(seeds: range) -> str:
    """The generator, the report and the shortening of tests/session, around the call above."""
    with mock.patch.object(base, "play", play):
        return base.check(seeds)


def test_random_interleavings_hold_invariants() -> None:
    """EASYV2V_SEEDS= runs fewer or more of them."""
    from tests.e2e.test_interleavings_real import check  # by the name under which a new process finds it
    batches = [range(first, min(first + 25, base.SEEDS)) for first in range(0, base.SEEDS, 25)]
    with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn")) as pool:
        broken = [report for report in pool.map(check, batches) if report]
    assert not broken, "\n\n".join(broken[:5])
