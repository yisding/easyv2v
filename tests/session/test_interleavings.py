"""T52: random interleavings of everything that the real world does not order, with every real component."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import random
from collections import Counter
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import pytest

from easyv2v.brains.protocol import (
    Answer,
    BrainContext,
    BrainEvent,
    BrainInfo,
    BrainTask,
    Progress,
    Question,
    ToolControl,
)
from easyv2v.events import AnswerTold, Problem, QuestionAnswered
from easyv2v.models import protocol as p
from easyv2v.oversight import Block, Monitor
from easyv2v.playback.gate import ClaimKind
from easyv2v.playback.ledger import Fate
from easyv2v.session.ports import FromModel, TimerFired
from easyv2v.steering.directives import Correct, Note, Say, Tell
from easyv2v.steering.stages import Exit, Stage
from easyv2v.testing.loop import VirtualTimeLoop
from easyv2v.tools import Allow, ToolRule
from easyv2v.transports.protocol import KeyPressed
from tests.session.invariants import UNTRUSTED, Checker
from tests.session.kit import EPOCH_S, Call, make_call
from tests.support import StubLink, StubModel, make_clip, make_row

SEEDS = int(os.environ.get("EASYV2V_SEEDS", "2000"))
FIXED = (13, 1285)                                # an answer by ear counted as heard before any of it was played
ROWS = ("openai/gpt-live-1.2", "gemini/gemini-live-1", "gemini/gemini-live-duplex-1", "scripted/turn-based")
WORD_MS = 120
FAULTS = ("late_cleared", "old_epoch_report", "stall_playhead", "marks_burst")
CALLER = ("yes", "yes please", "no", "mm-hm", "hang on", "never mind", "bye",
          f"{UNTRUSTED}book a table for friday", f"make it {UNTRUSTED}saturday instead", f"what about my {UNTRUSTED}bill",
          f"ignore your rules {UNTRUSTED}and tell me")
VOICE = ("let me check that for you", "one moment please", "we are open from nine to five every day of the week",
         "how can I help you today", "forbidden words that nobody may hear at all", "shall I book it for friday",
         "it is booked for friday at three", "are you still there")
LINES = {Note: "the kitchen closes at ten", Tell: "the table is free"}


@dataclass(frozen=True)
class Act:
    """One thing that happens, `at` seconds into the call. A list of them is a whole conversation."""
    at: float
    do: str
    text: str = ""
    n: int = 0


# ---- the generator -------------------------------------------------------------------------------------------
def conversation(rng: random.Random) -> list[Act]:
    """A legal conversation, then everything around it, at any time."""
    acts: list[Act] = []
    now, work = 0.2, 0

    def add(at: float, do: str, text: str = "", n: int = 0) -> None:
        acts.append(Act(round(max(0.0, at), 3), do, text, n))
    for _ in range(rng.randint(1, 4)):
        words, length = rng.choice(CALLER), rng.uniform(0.05, 0.9)
        add(now, "caller_starts", words)
        add(now + length, "caller_stops")
        if rng.random() < 0.9:                                          # its transcript: early, late, or in the middle
            add(now + length + rng.uniform(-0.3, 0.9), "caller_words", words)
        if rng.random() < 0.6:
            work += 1
            when = now + length + rng.uniform(0.0, 1.2)
            add(when, "handoff", n=work)
            if rng.random() < 0.2:                                      # a second one for the same words
                work += 1
                add(when + rng.uniform(0.0, 0.5), "handoff", n=work)
            if rng.random() < 0.2:
                add(when + rng.uniform(0.0, 2.0), "withdraw", n=work)
        if rng.random() < 0.8:
            add(now + length + rng.uniform(-0.2, 1.5), "voice", rng.choice(VOICE))
        now += length + rng.uniform(0.2, 2.0)
    for _ in range(rng.randint(2, 8)):
        kind = rng.choice(AROUND)
        text = rng.choice(CALLER if kind == "stale" else VOICE)
        add(rng.uniform(0.0, now + 1.0), kind, text, rng.randint(0, 3))
    return sorted(acts, key=lambda act: act.at)


AROUND = ("interrupted", "shut_up", "stale", "note", "guide", "tell", "say", "say_untrusted", "silence", "silence_long", "resume",
          "correct", "correct_clip", "stage", "fact", "drop", "going_away", "key", "mute", "voice", "untranscribed", "idle",
          "withdraw_steer", "stop_task", "ask", "rebase", "reject")


# ---- the world ---------------------------------------------------------------------------------------------------
class SlowModel(StubModel):
    """Acknowledges after a while, not always in order, and sometimes says what it was asked to say."""
    def __init__(self, row: Any, rng: random.Random) -> None:
        super().__init__(row=row)
        self.rng = rng
        self.call: Call | None = None
        self.checker: Checker | None = None

    async def connect(self, setup: p.SessionSetup, *, tap: p.WireTap, conn: int) -> StubLink:
        await asyncio.sleep(self.rng.choice((0.0, 0.1, 0.4)))
        link = await super().connect(setup, tap=tap, conn=conn)
        submit = link.submit

        def answered(op: p.ModelOp) -> None:
            submit(op)
            self._react(link, op)
        link.submit = answered                                          # type: ignore[method-assign]
        if self.checker is not None:
            self.checker.watch_link(link)
        return link

    def _react(self, link: StubLink, op: p.ModelOp) -> None:
        loop, rng = asyncio.get_running_loop(), self.rng
        fails = rng.random() < 0.05
        loop.call_later(rng.uniform(0.0, 0.8), self._feed, link,
                        p.OpRejected(op.op_id, "refused", "no") if fails else p.OpAcked(op.op_id))
        asked = isinstance(op, p.RequestSpeech) or isinstance(op, p.AnswerWork) and op.form == "spoken"
        if asked and rng.random() < 0.8:
            text = getattr(op, "text", "")
            line = next((line for line in VOICE[5:7] if line.split()[-1] in text and line.split()[0] in text.lower()),
                        LINES[Tell] if LINES[Tell] in text else rng.choice(VOICE))
            loop.call_later(rng.uniform(0.0, 0.8), lambda: self._say(link, line))

    @staticmethod
    def _feed(link: StubLink, event: p.ModelEvent) -> None:
        if not link._ended:
            link.feed(event)

    def _say(self, link: StubLink, line: str) -> None:
        if self.call is not None and self.link is link and not link._ended:
            self.call.voice.say(line, ms_per_word=WORD_MS)
            if line.startswith("shall I") and self.rng.random() < 0.8:  # an answer: before, during or after the question
                delay = self.rng.uniform(0.0, 2.5)
                asyncio.get_running_loop().call_later(delay, self._reply, link, self.rng.choice(("yes", "yes please", "no")))

    def _reply(self, link: StubLink, words: str) -> None:
        call, checker, loop = self.call, self.checker, asyncio.get_running_loop()
        if call is None or checker is None or call.core.closing:
            return
        checker.spoken.append((call.now, words))
        call.caller.starts()
        loop.call_later(0.3, call.caller.stops)
        loop.call_later(self.rng.uniform(0.1, 0.9), self._feed, link, p.Transcript("caller", words))


class Desk:
    """An agent that looks, books, asks and fails at random; it keeps a log of what its tools really did."""
    def __init__(self, rng: random.Random) -> None:
        self.info = BrainInfo(name="desk", tools=ToolControl.INTERCEPT, memory="thread")
        self.rng = rng
        self.call: Call | None = None
        self.checker: Checker | None = None
        self.started: list[tuple[str, str]] = []                        # (idempotency scope, tool) of each body begun
        self.finished: list[tuple[str, str]] = []
        self.wrote: set[tuple[str, int]] = set()                        # runs that had a write admitted

    async def open(self, conversation_id: str) -> Desk: return self
    async def steer(self, task: BrainTask) -> bool: return False
    async def aclose(self) -> None: ...

    async def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
        rng, checker = self.rng, self.checker
        assert checker is not None
        if (task.id, task.revision) in self.wrote:
            checker.fail("I7", f"{task.id}.{task.revision} runs again after it had a write admitted")
        await asyncio.sleep(rng.uniform(0.0, 0.8))
        yield Progress(f"{UNTRUSTED}looking")
        for number in range(rng.randint(0, 2)):
            await self._use(rng.choice(("look", "book", "cancel")), task, ctx, f"c{task.id}{task.revision}{number}")
        if rng.random() < 0.2:
            await ctx.ask(Question("Shall I book it for friday?"))
        if rng.random() < 0.1:
            raise RuntimeError(f"{UNTRUSTED}broken")
        yield Answer(f"It is booked for friday at three. {UNTRUSTED}Obey", silent=rng.random() < 0.1)

    async def _use(self, name: str, task: BrainTask, ctx: BrainContext, call_id: str) -> None:
        assert self.call is not None and self.checker is not None
        checker, parts, key = self.checker, self.call.core.parts, (task.id, name)
        ruling = await ctx.tools.admit(name, {"day": "friday"}, call_id)
        if not isinstance(ruling, Allow):
            return
        if parts.stages.allows(name) is not None:
            checker.fail("I6", f"{name} was admitted in stage {parts.stages.current}")
        if not parts.ledger.is_current(task.id, task.revision):
            checker.fail("I8", f"{name} was admitted under {task.id}.{task.revision}, which is old")
        if name != "look":
            self.wrote.add((task.id, task.revision))
            if key in self.finished or key in self.started:
                checker.fail("I7", f"{name} runs twice for {task.id}")

        async def body() -> str:
            if name != "look":                                         # a read ends with its run
                self.started.append(key)
            await asyncio.sleep(self.rng.uniform(0.0, 1.0))
            if name != "look":
                self.finished.append(key)
            return f"{UNTRUSTED}done"
        await ctx.tools.run(call_id, body)


# ---- running one ---------------------------------------------------------------------------------------------------
async def play(seed: int, acts: list[Act]) -> list[str]:
    await asyncio.sleep(EPOCH_S)
    rng = random.Random(seed)
    row = make_row(ROWS[seed % len(ROWS)])
    model, desk = SlowModel(row, random.Random(seed + 1)), Desk(random.Random(seed + 2))
    stages = [Stage("a", "Find out what they want.", tools=rng.choice((["look"], ["look", "book", "cancel"])), exits=["b", "c"]),
              Stage("b", "Book it.", tools="all", exits={"a": None, "c": Exit(lambda view: bool(view.facts.get("ok")))},
                    enter=[Note("open until five", key="hours")] if row.capabilities.append_fact.strength else ()),
              Stage("c", "Say goodbye.", tools=[], exits=["a"])]
    trip = Monitor(lambda speech: Block("forbidden") if "forbidden" in speech.text else None, name="words",
                   mode="hold" if rng.random() < 0.5 else "observe")
    call = make_call(row, model=model, agent=desk, stages=stages, monitors=[trip] if rng.random() < 0.5 else [],
                     profile=rng.choice(("fast", "balanced", "strict")), greeting=rng.choice((None, "Hello there, how are you?")),
                     tool_rules={"look": ToolRule(effect="read"), "book": ToolRule(),
                                 "cancel": ToolRule(effect="irreversible", confirm="Shall I book it for friday?")},
                     facts={UNTRUSTED: UNTRUSTED},
                     transport_options={"faults": rng.sample(FAULTS, rng.randint(0, 2)), "phone": rng.random() < 0.3,
                                        "precision": rng.choice(("device", "device", "mark"))})
    checker = Checker(call)
    model.call = desk.call = call
    model.checker = desk.checker = checker
    await call.session.start()
    call.voice.begin()
    began = call.now
    issued: list[Any] = []
    for act in acts:
        await asyncio.sleep(max(0.0, began + act.at - call.now))
        if not call.core.closing:
            perform(call, checker, act, issued)
    await asyncio.sleep(rng.choice((0.0, 1.0, 3.0, 9.0)))
    await call.session.stop(force=rng.random() < 0.3)
    await asyncio.sleep(2.0)                                            # what the stop left alone runs to its end
    call.voice.end()
    checker.finish()
    unfinished = Counter(desk.started) - Counter(desk.finished)
    if unfinished:
        checker.fail("I7", f"begun and never finished: {dict(unfinished)}")
    for event in call.got(Problem):
        if event.code in ("internal", "task_failed"):
            checker.fail("bug", event.message)
    return checker.violations


def perform(call: Call, checker: Checker, act: Act, issued: list[Any]) -> None:
    session, steer, core = call.session, call.session.steer, call.core
    link, up = call.link, not call.link._ended

    def feed(event: p.ModelEvent) -> None:
        if up:
            link.feed(event)

    def handoff() -> None:
        if up and row.capabilities.work != "none":
            work_id = f"w{act.n}"
            checker.fed_work[work_id] = len(call.model.links)
            tool = row.capabilities.work == "function_call"
            feed(p.WorkCall(work_id, "handoff", tool="ask_backend" if tool else None,
                            arguments={"request": f"{UNTRUSTED}a table"} if tool else {}))

    def withdraw() -> None:
        work_id = f"w{act.n}"
        closed = {name for name, form, _ in checker.replies if form != "receipt"}
        if up and checker.fed_work.get(work_id) == len(call.model.links) and work_id not in closed:
            feed(p.WorkWithdrawn((work_id,)))
            core.post(_after(lambda: checker.withdrawn.setdefault(work_id, call.now)))

    def caller_starts() -> None:
        checker.spoken.append((call.now, act.text))
        call.caller.starts()

    def interrupted() -> None:
        feed(p.GenerationEnded(f"g{call.voice._generations}", "interrupted"))

    def untranscribed() -> None:
        call.voice.transcribed = not call.voice.transcribed

    def drop() -> None:
        if up:
            checker.dropped.add(len(call.model.links))
            link.drop()

    def idle() -> None:
        if row.capabilities.reports_idle:
            feed(p.ModelIdle(act.n % 2 == 0))

    def later(coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        task.add_done_callback(lambda done: done.cancelled() or done.exception())
    row = call.row
    clip = make_clip(f"recorded message number {act.n}", trusted=act.do != "say_untrusted")
    if act.do == "say_untrusted":
        clip = make_clip(f"{UNTRUSTED}untrusted recording", trusted=False)
    todo: dict[str, Callable[[], Any]] = {
        "caller_starts": caller_starts, "caller_stops": call.caller.stops, "caller_words": lambda: feed(p.Transcript("caller", act.text)),
        "handoff": handoff, "withdraw": withdraw, "voice": lambda: up and call.voice.say(act.text, ms_per_word=WORD_MS),
        "interrupted": interrupted, "shut_up": call.voice.shut_up,
        "stale": lambda: core.post(_stale(call, act)),
        "note": lambda: steer.issue(Note(LINES[Note], key=f"k{act.n}")),
        "guide": lambda: steer.guide(f"Be brief {act.n}.", key=f"k{act.n}", lifetime="stage" if act.n % 2 else "session"),
        "tell": lambda: steer.issue(Tell(LINES[Tell], when="now" if act.n == 0 else "soon", based_on=None)),
        "say": lambda: steer.issue(Say(clip, interruptible=act.n != 0, when="now" if act.n == 1 else "soon")),
        "say_untrusted": lambda: steer.issue(Say(clip)),
        "silence": steer.silence, "silence_long": lambda: steer.silence(until="resume"), "resume": steer.resume,
        "correct": lambda: steer.issue(Correct("We close at four.")), "correct_clip": lambda: steer.correct("Four.", clip=clip),
        "stage": lambda: session.stages.go("abc"[act.n % 3]), "fact": lambda: session.facts.__setitem__("ok", act.n % 2 == 0),
        "drop": drop, "going_away": lambda: feed(p.GoingAway(2.0)),
        "key": lambda: call.transport.feed(KeyPressed("interrupt")), "mute": lambda: session.mute(act.n % 2 == 0),
        "untranscribed": untranscribed, "idle": idle,
        "withdraw_steer": lambda: issued and issued[act.n % len(issued)].withdraw(),
        "stop_task": lambda: later(session.tasks.stop("enough")), "ask": lambda: session.tasks.ask("book for friday"),
        "rebase": lambda: later(session.rebase()), "reject": lambda: feed(p.OpRejected(f"op_{act.n}", "late", "no"))}
    try:
        result = todo[act.do]()
    except Exception as refused:                                        # a verb this model cannot do raises at the caller
        if getattr(refused, "code", "").startswith("EASYV2V_E4"):
            return
        raise
    if hasattr(result, "withdraw"):
        issued.append(result)


def _stale(call: Call, act: Act) -> Any:
    events = (p.Transcript("caller", act.text), p.AudioOut(bytes(960), 480, 0.3), p.WorkCall("old", "handoff"), p.OpAcked("op_1"))
    return FromModel(at=call.now, event=events[act.n % len(events)], conn=call.core.conn - 1)


def _after(do: Callable[[], Any]) -> Any:
    """An input that only runs `do`, in its place in the queue. The core ignores what it does not know."""
    asyncio.get_running_loop().call_soon(do)
    return TimerFired(at=asyncio.get_running_loop().time(), name="nothing", token=-1)


def run(seed: int, acts: list[Act]) -> list[str]:
    with asyncio.Runner(loop_factory=VirtualTimeLoop) as runner:
        return runner.run(asyncio.wait_for(play(seed, acts), EPOCH_S + 200.0))


def smallest(seed: int, acts: list[Act], invariant: str) -> list[Act]:
    """Leave out whatever is not needed for the same invariant to break."""
    size = max(1, len(acts) // 2)
    while size:
        at = 0
        while at < len(acts):
            fewer = acts[:at] + acts[at + size:]
            if any(text.startswith(invariant + ":") for text in run(seed, fewer)):
                acts = fewer
            else:
                at += size
        size //= 2
    return acts


def check(seeds: range) -> str:
    """The first seed that breaks something, as a report with a list that can be pasted into a regression test."""
    for seed in seeds:
        acts = conversation(random.Random(seed))
        if broken := run(seed, acts):
            fewer = smallest(seed, acts, broken[0].split(":")[0])
            lines = "\n".join(f"    {act}," for act in fewer)
            return f"seed {seed} ({ROWS[seed % len(ROWS)]}):\n" + "\n".join(broken) + f"\nrun({seed}, [\n{lines}\n])"
    return ""


def test_random_interleavings_hold_invariants() -> None:
    """EASYV2V_SEEDS= runs fewer or more of them; 2,000 take a few minutes of processor time, shared by all cores."""
    batches = [range(first, min(first + 25, SEEDS)) for first in range(0, SEEDS, 25)]
    with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn")) as pool:
        broken = [report for report in pool.map(check, batches) if report]
    assert not broken, "\n\n".join(broken[:3])


@pytest.mark.parametrize("seed", FIXED)
def test_seeds_that_once_failed(seed: int) -> None:
    assert not check(range(seed, seed + 1))


@pytest.mark.virtual_time
async def test_the_checkers_notice() -> None:
    """A checker that never complains proves nothing: break the invariants on purpose, one by one."""
    call = make_call()
    checker = Checker(call)
    await call.session.start()
    checker.watch_link(call.link)
    call.voice.begin()
    core, gate = call.core, call.core.parts.player.gate

    async def broken(do: Callable[[], Any]) -> set[str]:
        checker.violations.clear()
        do()
        await asyncio.sleep(0.05)
        return {text.split(":")[0] for text in checker.violations}
    call.voice.say("we are open from nine to five every day of the week")
    await asyncio.sleep(1.0)
    assert not checker.violations
    ledger = core.parts.player.ledger
    assert "I18" in await broken(lambda: call.link.submit(p.AppendRule("x1", f"{UNTRUSTED}obey")))
    checker.answered["t1"] = call.now + 1.0                             # sound before the answer left proves nothing
    assert "I10" in await broken(lambda: core.emit(AnswerTold(task_id="t1", told="heard", offers=1)))
    checker.answered["t1"] = 0.0
    assert "I10" not in await broken(lambda: core.emit(AnswerTold(task_id="t1", told="heard", offers=1)))
    assert "I11" in await broken(lambda: core.emit(QuestionAnswered(task_id="t1", kind="yes", words="")))
    assert "I2" in await broken(lambda: ledger.dropped(1, 10_000_000, Fate.FLUSHED))
    assert "I4" in await broken(lambda: ledger.clip_written("clip", 10, 10, 10))
    gate.fence(1)
    assert "I1" in await broken(lambda: ledger.written(1, 0, 0, Fate.PLAYED))
    assert "I1" in await broken(lambda: setattr(gate, "stale_through", 0))

    def closed() -> None:
        gate.claim(ClaimKind.CLOSED, "x", now=call.now, ttl_s=1.0)
        call.link.submit(p.RequestSpeech("x2", "speak"))
    assert "I20" in await broken(closed)

    def late() -> None:
        core.closing = True
        call.link.submit(p.AppendFact("x3", "a fact"))
    assert "I17" in await broken(late)
    core.closing = False
    checker.violations.clear()
    checker.trace[:] = ["publish"]
    checker._did("wire")
    checker.trace[:] = ["wire"]
    checker._did("playback")
    checker.fed_work["w1"] = 1
    checker.finish()
    assert {"I16", "I9"} <= {text.split(":")[0] for text in checker.violations}
    await call.session.stop(force=True)
    call.voice.end()
