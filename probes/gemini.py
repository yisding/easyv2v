"""The live probes gem-1 to gem-11 (section 8.8). They ask what no offline test can: what the two Gemini models do."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from easyv2v._clock import now
from easyv2v.errors import EasyV2VError
from easyv2v.events import (
    AssistantSaid,
    AssistantStarted,
    AssistantStopped,
    AssistantText,
    CallerPartial,
    CallerSaid,
    ClaimUnbacked,
    Event,
    HandoffAdopted,
    HandoffRecovered,
    LinkLost,
    Problem,
    ProviderNotice,
    SpeechUntranscribed,
    TaskChanged,
    ToolFinished,
    ToolRequested,
)
from easyv2v.models.capabilities import Slot
from easyv2v.models.gemini_bidi import GeminiLive
from easyv2v.models.socket import open_websocket
from easyv2v.steering.stages import Stage
from easyv2v.transports.memory import PCM24, MemoryTransport
from easyv2v.transports.protocol import CallerAudio
from easyv2v.types import Floor, TaskStatus
from probes.api import Probe, ProbeResult

if TYPE_CHECKING:
    from easyv2v.models.socket import Connector, JsonSocket
    from easyv2v.session.session import Session
    from probes.api import ProbeContext

E_ = TypeVar("E_", bound=Event)
Sample = Mapping[str, float | bool | None]                 # what one session showed; None: it says nothing about that
BIDI, DUPLEX = "gemini/gemini-live-1", "gemini/gemini-live-duplex-1"
AT_ONCE = Slot(frozenset(Floor), None)
ASK = "Is Friday at three free for a check-up?"
STORY = "Tell me in detail, for half a minute, what happens at a check-up."


# ---- one session ---------------------------------------------------------------------------------------------------

class Call:
    """A session with a scripted caller whose audio never stops, and every event with the time at which it came."""
    def __init__(self, ctx: ProbeContext, session: Session, line: MemoryTransport) -> None:
        self.ctx, self.session = ctx, session
        self.events: list[tuple[float, Event]] = []
        self.quiet_since = now()                           # the end of the caller's last words
        self._line, self._speech = line, bytearray()
        self._spoken = asyncio.Event()

    async def read(self) -> None:
        async for event in self.session.events(maxsize=4_096):
            self.events.append((now(), event))

    async def talk(self) -> None:
        size, due = PCM24.bytes_for(20), now()
        while True:
            frame = bytes(self._speech[:size])
            del self._speech[:size]
            self._line.feed(CallerAudio(frame.ljust(size, b"\0")))
            due += 0.02
            await asyncio.sleep(due - now())
            if frame:
                self.quiet_since = now()
            if not self._speech:
                self._spoken.set()

    async def begin(self, text: str) -> float:
        """Start to say a line. Returns how long it takes."""
        pcm = await self.ctx.caller_audio(text)
        self._spoken.clear()
        self._speech += pcm
        return PCM24.ms_for(len(pcm)) / 1000

    async def say(self, text: str) -> float:
        """Say a line to its end. Returns when it ended."""
        await self.begin(text)
        await self._spoken.wait()
        return self.quiet_since

    async def until(self, done: Callable[[], object], limit_s: float) -> bool:
        end = now() + limit_s
        while not done() and now() < end:
            await asyncio.sleep(0.05)
        return bool(done())

    def times(self, kind: type[E_], since: float = 0.0, where: Callable[[E_], object] = lambda event: True) -> list[float]:
        return [at for at, event in self.events if at >= since and isinstance(event, kind) and where(event)]

    async def first(self, kind: type[E_], since: float, limit_s: float, where: Callable[[E_], object] = lambda event: True
                    ) -> float | None:
        """Seconds from `since` to the first such event, or None."""
        await self.until(lambda: self.times(kind, since, where), limit_s)
        found = self.times(kind, since, where)
        return found[0] - since if found else None

    async def handed_off(self, since: float, limit_s: float) -> float | None:
        """Seconds until the model handed work off itself, be it to a task that our own rules had just opened."""
        def found() -> list[float]:
            return self.times(TaskChanged, since, own_work) + self.times(HandoffAdopted, since)
        await self.until(found, limit_s)
        return min(found()) - since if found() else None

    async def spoken(self, seconds: float) -> bool:
        """Let the time pass; was there sound in it?"""
        await asyncio.sleep(seconds)
        return self.ctx.spoken_within(self.session, seconds)

    async def finished(self, limit_s: float = 30.0) -> None:
        """Wait for the model to have said something and to have been quiet for a second."""
        await self.until(lambda: self.times(AssistantStopped) and not self.talking and now() - self.times(AssistantStopped)[-1] > 1,
                         limit_s)

    @property
    def talking(self) -> bool:
        return len(self.times(AssistantStarted)) > len(self.times(AssistantStopped))

    def said(self, since: float = 0.0) -> str:
        return " ".join(event.text for at, event in self.events if at >= since and isinstance(event, AssistantSaid)).lower()

    def silence(self, since: float, until: float) -> float:
        """Seconds without the voice between two moments."""
        total, quiet_from = 0.0, since
        for at, event in self.events:
            if since <= at <= until and isinstance(event, AssistantStarted) and quiet_from is not None:
                total, quiet_from = total + at - quiet_from, until
            elif since <= at <= until and isinstance(event, AssistantStopped):
                quiet_from = at
        return total + max(0.0, until - quiet_from)


@asynccontextmanager
async def calling(ctx: ProbeContext, *, model: Any = BIDI, behaviour: Mapping[str, Any] | None = None, **options: Any
                  ) -> AsyncIterator[Call]:
    """A started session. The caller's audio goes in through the transport that is passed as `transport=`."""
    line = MemoryTransport()
    session = await ctx.session(model=model, transport=line, behaviour=dict(behaviour or {}), **options)
    call = Call(ctx, session, line)
    workers = [asyncio.create_task(call.read())]
    try:
        try:
            await session.start()
        except EasyV2VError as failure:
            if failure.code != "EASYV2V_E408":             # the runner had started it already
                raise
        workers.append(asyncio.create_task(call.talk()))
        call.quiet_since = now()
        yield call
    finally:
        for worker in workers:
            worker.cancel()
        await session.stop()


def backend(answer: str = "Friday at three is free.", after_s: float = 0.5) -> Callable[[str], Awaitable[str]]:
    async def clinic_backend(request: str) -> str:
        await asyncio.sleep(after_s)
        return answer
    return clinic_backend


async def free_slots(day: str = "") -> str:
    """Find the free slots of a day."""
    return "Friday at three is free."


async def opening_hours(day: str = "") -> str:
    """Look up the opening hours of a day."""
    return "Open from nine to five."


TOOLS: dict[str, Any] = {"tools": (free_slots, opening_hours), "read_only": ("free_slots", "opening_hours")}


def own_work(event: TaskChanged) -> bool:
    """A task that the model itself handed off."""
    return event.task.origin in ("handoff", "tool_call")


def answered(event: TaskChanged) -> bool:
    return event.task.status is TaskStatus.DONE


# ---- many sessions, and what they add up to --------------------------------------------------------------------------

def interval(hits: int, of: int) -> tuple[float, float]:
    """The 95% Wilson interval of a rate."""
    if not of:
        return 0.0, 1.0
    z, rate = 1.96, hits / of
    middle, spread = rate + z * z / (2 * of), z * (rate * (1 - rate) / of + z * z / (4 * of * of)) ** 0.5
    return max(0.0, (middle - spread) / (1 + z * z / of)), min(1.0, (middle + spread) / (1 + z * z / of))


@dataclass(frozen=True, slots=True)
class Count:
    hits: int
    of: int

    def __str__(self) -> str:
        low, high = interval(self.hits, self.of)
        return f"{self.hits}/{self.of} (95%: {low:.0%} to {high:.0%})"

    @property
    def rate(self) -> float:
        return self.hits / self.of if self.of else 0.0

    def beats(self, other: Count) -> bool:
        """By a clear margin: the intervals do not overlap."""
        return interval(self.hits, self.of)[0] > interval(other.hits, other.of)[1]


class Study:
    """The samples of every arm. A dry run has one session per arm, and then every verdict is "inconclusive"."""
    def __init__(self, dry: bool, samples: Mapping[str, Sequence[Sample]], lost: int) -> None:
        self.samples, self.lost, self._dry = samples, lost, dry
        self.sessions = lost + sum(map(len, samples.values()))

    def _values(self, key: str, arms: Sequence[str]) -> list[float | bool]:
        return [value for arm in arms or self.samples for sample in self.samples[arm] if (value := sample.get(key)) is not None]

    def count(self, key: str, *arms: str) -> Count:
        values = self._values(key, arms)
        return Count(sum(map(bool, values)), len(values))

    def at(self, share: float, key: str, *arms: str) -> float | None:
        """The value below which this share of the samples lies."""
        values = sorted(self._values(key, arms))
        return float(values[min(len(values) - 1, int(share * len(values)))]) if values else None

    def times(self, key: str, *arms: str) -> str:
        values = self._values(key, arms)
        return f"median {self.at(0.5, key, *arms):.2f} s, 95th percentile {self.at(0.95, key, *arms):.2f} s (n={len(values)})" if (
            values) else "never"

    def verdict(self, change: bool, to: object, *, unsure: bool = False) -> str:
        """`unsure`: the numbers allow neither answer."""
        return "inconclusive" if self._dry or self.lost > self.sessions / 10 or unsure and not change else (
            f"change to {to}" if change else "keep")

    def result(self, measured: Mapping[str, object], verdict: Mapping[str, str], *notes: str) -> ProbeResult:
        lost = (f"{self.lost} sessions failed and are not counted",) if self.lost else ()
        return ProbeResult({key: str(value) for key, value in measured.items()}, dict(verdict), self.sessions, (*notes, *lost))


async def study(ctx: ProbeContext, arms: Mapping[str, tuple[int, Callable[[], Awaitable[Sample]]]]) -> Study:
    """Run every session of every arm, one after the other, in a random order that is the same every time."""
    order = [arm for arm, (count, _) in arms.items() for _ in range(1 if ctx.dry_run else count)]
    random.Random(8).shuffle(order)
    samples: dict[str, list[Sample]] = {arm: [] for arm in arms}
    lost = 0
    for number, arm in enumerate(order, 1):
        try:
            sample = await arms[arm][1]()
        except EasyV2VError as failure:
            lost += 1
            ctx.log(f"{number}/{len(order)} {arm}: {failure.code} {failure.message}")
            continue
        samples[arm].append(sample)
        ctx.log(f"{number}/{len(order)} {arm}: " + ", ".join(f"{key}={value}" for key, value in sample.items()))
    return Study(ctx.dry_run, samples, lost)


# ---- the probes -------------------------------------------------------------------------------------------------------

async def thinking(ctx: ProbeContext) -> ProbeResult:
    async def one(level: str | None) -> Sample:
        async with calling(ctx, agent=backend(), behaviour={"thinking_level": level, "recover_handoffs": False}) as call:
            ended = await call.say(ASK)
            delay = await call.first(TaskChanged, ended, 6.0, own_work)
            return {"called": delay is not None, "delay": delay}

    s = await study(ctx, {name: (20, lambda level=level: one(level)) for name, level in (
        ("unset", None), ("minimal", "minimal"), ("low", "low"))})
    unset, low = s.count("called", "unset"), s.count("called", "low")
    return s.result({"thinking_level": "; ".join(f"{arm} {s.count('called', arm)}, {s.times('delay', arm)}" for arm in s.samples)},
                    {"thinking_level": s.verdict(low.beats(unset), "low", unsure=low.hits > unset.hits)},
                    "at low the tools are NON_BLOCKING")


async def context_update(ctx: ProbeContext) -> ProbeResult:
    word = 'End every reply with the word "pineapple".'
    stages = (Stage("one", "Answer briefly.", tools=("free_slots",), exits=("two",)), Stage("two", word, tools=("opening_hours",)))

    async def voice(ask: str) -> Sample:
        async with calling(ctx, stages=stages, **TOOLS) as call:
            await call.say("Hello, is that the clinic?")
            await call.finished()
            call.session.stages.go("two")
            ended = await call.say(ask)
            latency = await call.first(AssistantStarted, ended, 8.0)
            await call.finished()
            calls = [event.call.name for at, event in call.events if at >= ended and isinstance(event, ToolRequested)]
            return {"stage": "pineapple" in call.said(ended), "tools": calls == ["opening_hours"], "latency": latency}

    async def text() -> Sample:
        async with calling(ctx, stages=stages, behaviour={"speech_after_replace_s": 0.0}, **TOOLS) as call:
            await call.say("Hello, is that the clinic?")
            await call.finished()
            began = now()
            call.session.stages.go("two")
            call.session.steer.tell("The clinic is open today.")
            await call.spoken(5.0)
            return {"stage": "pineapple" in call.said(began)}

    s = await study(ctx, {"stage": (30, lambda: voice("Do I need to bring anything?")),
                          "tools": (30, lambda: voice("When are you open on Friday?")), "text": (20, text)})
    stage, tools, right_after = s.count("stage", "stage"), s.count("tools", "tools"), s.count("stage", "text")
    return s.result(
        {"stage_via": f"stage {stage}; tool set {tools}; next turn {s.times('latency')}",
         "speech_after_replace_s": f"a text right after the update was answered in the new stage {right_after}"},
        {"stage_via": s.verdict(min(stage.rate, tools.rate) < 0.9, "fact, or a fresh session"),
         "speech_after_replace_s": s.verdict(right_after.rate >= 0.95, "0.0")})


async def notes(ctx: ProbeContext) -> ProbeResult:
    fact = "The caller is a premium member since last spring."

    async def around(offset_s: float, gated: bool) -> Sample:
        behaviour: dict[str, Any] = {"recover_handoffs": False} | ({} if gated else {"note_slot": AT_ONCE})
        async with calling(ctx, agent=backend(), behaviour=behaviour) as call:
            await asyncio.sleep(max(0.0, await call.begin(ASK) + offset_s))
            call.session.steer.note(fact)
            await asyncio.sleep(max(0.0, -offset_s))
            delay = await call.first(TaskChanged, call.quiet_since, 6.0, own_work)
            return {"called": delay is not None, "delay": delay}

    async def quiet() -> Sample:
        async with calling(ctx, behaviour={"note_slot": AT_ONCE}) as call:
            await call.say("Hello, is that the clinic?")
            await call.finished()
            await asyncio.sleep(2.0)
            call.session.steer.note(fact)
            return {"spoke": await call.spoken(3.0)}

    async def speaking() -> Sample:
        async with calling(ctx, behaviour={"note_slot": AT_ONCE, "guide_slot": AT_ONCE}) as call:
            await call.first(AssistantStarted, await call.say(STORY), 8.0)
            await asyncio.sleep(1.0)
            sent, mid = now(), call.talking
            call.session.steer.note(fact)
            stopped = await call.first(AssistantStopped, sent, 30.0)
            await asyncio.sleep(1.5)
            last_text, last_sound = call.times(AssistantText), call.times(AssistantStopped)
            return {"cut": stopped is not None and stopped < 2.0 if mid else None,
                    "lag": max(0.0, last_text[-1] - last_sound[-1]) if last_text and last_sound else None}

    cells = {f"{when}, {'gated' if gated else 'at once'}": (10, lambda offset=offset, gated=gated: around(offset, gated))
             for when, offset in (("0.3 s before the end", -0.3), ("0.3 s after the end", 0.3)) for gated in (True, False)}
    s = await study(ctx, {**cells, "quiet": (20, quiet), "speech": (20, speaking)})
    gated = s.count("called", *(cell for cell in cells if cell.endswith("gated")))
    at_once = s.count("called", *(cell for cell in cells if cell.endswith("at once")))
    spoke, cut = s.count("spoke"), s.count("cut")
    tail = s.at(0.95, "lag") or 0.0
    return s.result(
        {"note_slot": "; ".join(f"{cell}: handed off {s.count('called', cell)}" for cell in cells),
         "note_spoke_window_s": f"spoke within 3 s of a note into silence {spoke}",
         "guide_slot": f"cut by a text {cut}", "rule_cuts_speech": f"cut by a text {cut}",
         "transcript_tail_s": f"transcript after the audio: {s.times('lag')}"},
        {"note_slot": s.verdict(at_once.hits >= gated.hits, "no hold while the hand-off is undecided", unsure=not gated.beats(at_once)),
         "note_spoke_window_s": s.verdict(spoke.hits <= 1, "notes on a quiet line"),
         "guide_slot": s.verdict(cut.hits == 0, "sending while the voice speaks"),
         "rule_cuts_speech": s.verdict(cut.hits == 0, "false"),
         "transcript_tail_s": s.verdict(tail > shipped("transcript_tail_s"), f"{tail:.1f}")})


class Rescheduled:
    """A socket that adds `scheduling` to every function response, in one of the two places that the documents give."""
    def __init__(self, sock: JsonSocket, *, inside: bool) -> None:
        self._sock, self._inside = sock, inside

    async def send(self, frame: Mapping[str, Any]) -> None:
        if "toolResponse" in frame:
            more = {"scheduling": "WHEN_IDLE"}
            frame = {"toolResponse": {"functionResponses": [
                {**answer, "response": {**answer["response"], **more}} if self._inside else {**answer, **more}
                for answer in frame["toolResponse"]["functionResponses"]]}}
        await self._sock.send(frame)

    async def recv(self) -> Mapping[str, Any]:
        return await self._sock.recv()

    async def close(self, code: int = 1000) -> None:
        await self._sock.close(code)


def rescheduling(*, inside: bool, connect: Connector = open_websocket) -> Connector:
    async def connector(url: str, headers: Mapping[str, str]) -> JsonSocket:
        return Rescheduled(await connect(url, headers), inside=inside)
    return connector


async def scheduling(ctx: ProbeContext) -> ProbeResult:
    async def one(inside: bool) -> Sample:
        model = BIDI if ctx.dry_run else GeminiLive(connector=rescheduling(inside=inside))
        behaviour = {"thinking_level": "low", "inline_answer_s": 20.0, "update_after_s": 60.0}
        async with calling(ctx, model=model, agent=backend(after_s=4.0), behaviour=behaviour) as call:
            ended = await call.say(ASK)
            done = await call.first(TaskChanged, ended, 15.0, answered)
            spoken = await call.spoken(3.0) if done is not None else None
            told = await call.first(AssistantStarted, ended + done, 5.0) if done is not None else None
            return {"accepted": not call.times(LinkLost), "honoured": spoken, "delay": told}

    s = await study(ctx, {"inside the response": (10, lambda: one(True)), "beside the response": (10, lambda: one(False))})
    works = [arm for arm in s.samples if s.count("accepted", arm).rate == 1 and s.count("honoured", arm).rate >= 0.9]
    seen = "; ".join(f"{arm}: accepted {s.count('accepted', arm)}, spoken {s.count('honoured', arm)}, {s.times('delay', arm)}"
                     for arm in s.samples)
    return s.result({"unbound_answer_slot": seen}, {"unbound_answer_slot": s.verdict(
        bool(works), f"a response with scheduling {works[0] if works else ''}, if gem-10 shows that a text turn is slower")},
        *(("a dry run adds no scheduling: the fake server refuses it as documented",) if ctx.dry_run else ()))


async def open_call(ctx: ProbeContext) -> ProbeResult:
    async def one(instructions: str = "", **behaviour: Any) -> Sample:
        async with calling(ctx, agent=backend(after_s=4.0), instructions=instructions, behaviour=behaviour) as call:
            ended = await call.say(ASK)
            first = await call.first(AssistantStarted, ended, 12.0)
            done = await call.first(TaskChanged, ended, 12.0, answered)
            told = await call.first(AssistantStarted, ended + done, 8.0) if done is not None else None
            silent = call.silence(ended, ended + done + told) if done is not None and told is not None else None
            return {"first": first, "silent": silent}

    bridge = "Before you call ask_backend, always say one short sentence, such as: Let me check that for you."
    s = await study(ctx, {
        "open for 4 s": (20, lambda: one(inline_answer_s=20.0, update_after_s=60.0)),
        "receipt at 1.5 s": (20, lambda: one(inline_answer_s=1.5, update_after_s=60.0)),
        "bridge sentence, receipt at once": (20, lambda: one(bridge, inline_answer_s=0.0, update_after_s=60.0)),
        "progress after 1.5 s": (20, lambda: one(inline_answer_s=20.0, update_after_s=1.5))})
    silent = {arm: value for arm in s.samples if (value := s.at(0.5, "silent", arm)) is not None}
    best = min(silent, key=silent.__getitem__, default="receipt at 1.5 s")
    to = {"open for 4 s": "none, no receipt", "bridge sentence, receipt at once": "0.0, with the bridge line in the prompt",
          "progress after 1.5 s": "none, with update_after_s = 1.5"}.get(best, "1.5")
    return s.result({"inline_answer_s": "; ".join(
        f"{arm}: first word {s.times('first', arm)}, total silence {s.times('silent', arm)}" for arm in s.samples)},
        {"inline_answer_s": s.verdict(best != "receipt at 1.5 s", to)})


async def untranscribed(ctx: ProbeContext) -> ProbeResult:
    before: list[str] = []

    async def one() -> Sample:
        async with calling(ctx) as call:
            await call.say(STORY)
            await call.finished(60.0)
            found = [index for index, (_, event) in enumerate(call.events) if isinstance(event, SpeechUntranscribed)]
            before.extend(type(call.events[index - 1][1]).__name__ for index in found if index)
            longest = max((event.ms / 1000 for _, event in call.events if isinstance(event, SpeechUntranscribed)), default=None)
            return {"untranscribed": bool(found), "seconds": longest}

    s = await study(ctx, {"long reply": (30, one)})
    seen = s.count("untranscribed")
    return s.result({"on_untranscribed": f"speech with no transcript {seen}", "untranscribed_alarm_s": s.times("seconds")},
                    {"on_untranscribed": s.verdict(seen.hits == 0, "report"), "untranscribed_alarm_s": s.verdict(False, "")},
                    f"what came before it: {', '.join(before) or 'nothing, it did not occur'}",
                    "garbled speech that has a transcript must be judged by ear, from the recordings")


async def duplex_actions(ctx: ProbeContext) -> ProbeResult:
    usual, quiet = ("LOW", "HIGH"), ("LOW", "LOW")          # the shipped preset, and one that never cuts in

    async def one(style: tuple[str, str], level: str) -> Sample:
        behaviour = {"duplex_style": style, "thinking_level": level, "allow_writes": True, "work_from_transcript": False,
                     "recover_handoffs": False}
        async with calling(ctx, model=DUPLEX, agent=backend("The appointment is booked."), behaviour=behaviour) as call:
            delay = await call.first(TaskChanged, await call.say("Book me in for Friday at three."), 8.0, own_work)
            await asyncio.sleep(4.0)
            return {"called": delay is not None, "delay": delay, "claimed": delay is None and bool(call.times(ClaimUnbacked))}

    arms = {"shipped style, low": (usual, "low"), "quiet style, low": (quiet, "low"), "shipped style, medium": (usual, "medium")}
    s = await study(ctx, {f"{arm}, run {run}": (10, lambda what=what: one(*what)) for run in (1, 2, 3) for arm, what in arms.items()})

    def runs(arm: str) -> list[str]:
        return [f"{arm}, run {run}" for run in (1, 2, 3)]

    fires = {arm: all(s.count("called", run).rate >= 0.9 for run in runs(arm)) for arm in arms}
    total = {arm: s.count("called", *runs(arm)) for arm in arms}
    base, style, level = arms
    works = fires[base]
    return s.result(
        {"work_from_transcript": "; ".join(f"{arm}: called {total[arm]}, claimed without a call {s.count('claimed', *runs(arm))}"
                                           for arm in arms),
         "allow_writes": f"called {total[base]}, {s.times('delay')}", "duplex_style": f"{total[base]} against {total[style]}",
         "thinking_level": f"low {total[base]}, medium {total[level]}"},
        {"work_from_transcript": s.verdict(works, "false"), "allow_writes": s.verdict(works, "true"),
         "duplex_style": s.verdict(total[style].beats(total[base]), quiet),
         "thinking_level": s.verdict(total[level].beats(total[base]), "medium")})


async def end_silence(ctx: ProbeContext) -> ProbeResult:
    async def one(ms: int, **vad: Any) -> Sample:
        async with calling(ctx, behaviour={"end_silence_ms": {"brisk": ms, "normal": ms, "patient": ms}, **vad}) as call:
            paused = await call.say("I would like to come in on")
            await asyncio.sleep(0.7)
            await call.say("Friday, or if that is full")
            await asyncio.sleep(1.0)
            ended = await call.say("on Monday morning, please.")
            first = await call.first(AssistantStarted, ended, 8.0)
            return {"cut_in": any(at < ended for at in call.times(AssistantStarted, paused)), "first": first}

    silences, prefix, low = ("500 ms", "800 ms", "1200 ms"), "800 ms, prefix 300 ms", "800 ms, sensitivity LOW"
    s = await study(ctx, {**{arm: (20, lambda ms=ms: one(ms)) for arm, ms in zip(silences, (500, 800, 1_200), strict=True)},
                          prefix: (20, lambda: one(800, vad_prefix_ms=300)),
                          low: (20, lambda: one(800, vad_sensitivity=("LOW", "LOW")))})
    short, usual = s.count("cut_in", "500 ms"), s.count("cut_in", "800 ms")

    def shown(*arms: str) -> str:
        return "; ".join(f"{arm}: cut in {s.count('cut_in', arm)}, first word {s.times('first', arm)}" for arm in arms)

    def better(arm: str, to: str) -> str:
        """The shipped value stays unless the other one clearly cuts in less often."""
        other = s.count("cut_in", arm)
        return s.verdict(usual.beats(other), to, unsure=usual.rate > other.rate)

    return s.result({"end_silence_ms": shown(*silences), "vad_prefix_ms": shown("800 ms", prefix),
                     "vad_sensitivity": shown("800 ms", low)},
                    {"end_silence_ms": s.verdict(short.hits == 0, "500"),
                     "vad_prefix_ms": better(prefix, "300"), "vad_sensitivity": better(low, "(LOW, LOW)")},
                    "the cost of the relay against a client-direct connection is not measured: a session is always a relay")


async def greeting(ctx: ProbeContext) -> ProbeResult:
    async def one(via: str) -> Sample:
        began = now()
        async with calling(ctx, greeting="Welcome to Bright Dental. How can I help?", behaviour={"greeting_via": via}) as call:
            spoken = await call.spoken(5.0)
            first = call.times(AssistantStarted)
            return {"spoken": spoken, "first": first[0] - began if first else None}

    s = await study(ctx, {"speech": (20, lambda: one("speech")), "setup": (20, lambda: one("setup"))})
    speech, setup = s.count("spoken", "speech"), s.count("spoken", "setup")
    late = s.at(0.95, "first", "speech") or 0.0
    faster = setup.hits == speech.hits and (s.at(0.5, "first", "setup") or 99) + 0.3 < (s.at(0.5, "first", "speech") or 99)
    return s.result(
        {"greeting_via": f"speech request {speech}, start prompt {setup}",
         "greeting_deadline_s": "; ".join(f"{arm} {s.times('first', arm)}" for arm in s.samples),
         "spoken_window_s": f"speech request {s.times('first', 'speech')}"},
        {"greeting_via": s.verdict(setup.hits > speech.hits or faster, "setup"),
         "greeting_deadline_s": s.verdict(late > shipped("greeting_deadline_s"), f"{late:.1f}"),
         "spoken_window_s": s.verdict(late > shipped("spoken_window_s"), f"{late:.1f}")},
        "times count from before the connection was opened")


async def handoffs(ctx: ProbeContext) -> ProbeResult:
    async def request(*lines: str) -> Sample:
        """With recovery on: a missed hand-off that our rules caught shows as recovered."""
        async with calling(ctx, agent=backend()) as call:
            for line in lines[:-1]:
                await call.say(line)
                await asyncio.sleep(0.4)
            ended = await call.say(lines[-1])
            delay = await call.handed_off(ended, 6.0)
            handed = ended + delay if delay is not None else None
            words = call.times(CallerPartial, handed) + call.times(CallerSaid, handed) if handed is not None else []
            return {"called": delay is not None, "delay": delay,
                    "trailing": max([0.0, *(at - handed for at in words)]) if handed is not None else None,
                    "caught": bool(call.times(HandoffRecovered)) if delay is None else None}

    async def okay() -> Sample:
        async with calling(ctx, agent=backend("Friday at three is free. Shall I book it?")) as call:
            asked = await call.first(TaskChanged, await call.say(ASK), 10.0, lambda event: event.task.asking or answered(event))
            await call.finished()
            ended = await call.say("Okay.")
            delay = await call.handed_off(ended, 6.0) if asked is not None else None
            return {"okay": delay is not None if asked is not None else None, "okay_delay": delay}

    async def late() -> Sample:
        async with calling(ctx, agent=backend(after_s=5.0)) as call:
            ended = await call.say(ASK)
            done = await call.first(TaskChanged, ended, 12.0, answered)
            if done is None:
                return {"told": None}
            told = await call.spoken(4.0)
            return {"told": told, "told_after": await call.first(AssistantStarted, ended + done, 1.0)}

    kinds = {"short": (ASK,), "several clauses": ("My son broke a tooth, he is seven, and I need to know if you can see him today.",),
             "correction": ("Is Thursday at ten free?", "No, sorry, I meant Friday at three."),
             "cancel or change": ("Please cancel my appointment on Friday.",)}
    s = await study(ctx, {**{kind: (10, lambda lines=lines: request(*lines)) for kind, lines in kinds.items()},
                          "okay": (20, okay), "late answer": (20, late)})
    called, agreed, caught, told = s.count("called"), s.count("okay"), s.count("caught"), s.count("told")
    missed = called.of - called.hits + agreed.of - agreed.hits
    grace, window = s.at(0.95, "delay") or 0.0, s.at(0.95, "told_after") or 0.0
    settle, delays = 1000 * (s.at(0.95, "trailing") or 0.0), s.times("delay")
    return s.result(
        {"recover_handoffs": f"handed off {called}, after an okay {agreed}; of the missed ones our rules caught {caught}",
         "reply_grace_s": delays, "handoff_grace_s": delays, "settle_ms": f"caller words after the hand-off: {s.times('trailing')}",
         "reoffer_unheard": f"late answer spoken {told}",
         "spoken_window_s": s.times("told_after"), "tell_slot": f"late answer spoken {told}",
         "unbound_answer_slot": f"late answer spoken {told}"},
        {"recover_handoffs": s.verdict(missed == 0, "false"),
         "reply_grace_s": s.verdict(grace > shipped("reply_grace_s"), f"{grace:.1f}"),
         "handoff_grace_s": s.verdict(grace > shipped("handoff_grace_s"), f"{grace:.1f}"),
         "settle_ms": s.verdict(settle > shipped("settle_ms"), f"{settle:.0f}"), "reoffer_unheard": s.verdict(False, ""),
         "spoken_window_s": s.verdict(window > shipped("spoken_window_s"), f"{window:.1f}"),
         "tell_slot": s.verdict(False, "", unsure=told.rate < 0.95),
         "unbound_answer_slot": s.verdict(False, "", unsure=told.rate < 0.95)},
        *(f"{kind}: handed off {s.count('called', kind)}" for kind in kinds),
        "replay the journals with a triage= hook to compare it with the built-in rules")


async def tool_results(ctx: ProbeContext) -> ProbeResult:
    async def one(join_ms: int) -> Sample:
        async with calling(ctx, behaviour={"join_results_ms": join_ms}, **TOOLS) as call:
            ended = await call.say("When are you open on Friday, and which times are free that day?")
            await call.until(lambda: len(call.times(ToolFinished, ended)) >= 2, 8.0)
            results = call.times(ToolFinished, ended)
            ran = bool(results) or None
            await asyncio.sleep(11.0)
            replies = call.times(AssistantStarted, results[-1]) if results else []
            return {"pair": len(results) >= 2, "second": len(replies) > 1 if len(results) >= 2 else None,
                    "silent": ran and (not replies or bool(call.times(Problem, ended, lambda event: event.code == "no_reply"))),
                    "prefixed": ran and bool(call.times(ProviderNotice, 0.0, lambda event: event.code == "tool_name_repaired")),
                    "reply": replies[0] - results[-1] if replies else None}

    s = await study(ctx, {"0 ms": (20, lambda: one(0)), "150 ms": (20, lambda: one(150))})
    apart, joined, prefixed, silent = s.count("second", "0 ms"), s.count("second", "150 ms"), s.count("prefixed"), s.count("silent")
    return s.result(
        {"join_results_ms": f"a second answer: joined at 0 ms {apart}, at 150 ms {joined}; both tools called {s.count('pair')}",
         "repair_tool_names": f"prefixed names {prefixed}", "no_reply_s": f"no reply after a result {silent}; {s.times('reply')}"},
        {"join_results_ms": s.verdict(apart.hits <= joined.hits, "0", unsure=not apart.beats(joined)),
         "repair_tool_names": s.verdict(prefixed.hits == 0, "false"), "no_reply_s": s.verdict(False, "")},
        "a second answer is counted, not judged: whether it is wrong must be read in the journals")


def shipped(key: str) -> float:
    """The shipped value of a behaviour setting of gemini-live-1, at normal patience."""
    value = getattr(GeminiLive().row().behaviour, key).value
    return float(value["normal"] if isinstance(value, Mapping) else value)


_BIDI_USD, _DUPLEX_USD = 0.02, 0.04                        # a rough guess per short session; the runner's cap is what limits it


def _probe(number: int, question: str, settles: tuple[str, ...], arms: Mapping[str, int],
           run: Callable[[ProbeContext], Awaitable[ProbeResult]], usd: float = _BIDI_USD) -> Probe:
    total = sum(arms.values())
    return Probe(f"gem-{number}", question, settles, tuple(f"{arm}: {count} sessions" for arm, count in arms.items()), total,
                 round(total * usd, 2), run)


PROBES: tuple[Probe, ...] = (
    _probe(1, "Does the model call ask_backend more reliably at another thinking level?", ("thinking_level",),
           {"unset": 20, "minimal": 20, "low": 20}, thinking),
    _probe(2, "Is a contextUpdate obeyed by the next reply?", ("stage_via", "speech_after_replace_s"),
           {"stage change, by voice": 30, "tool-set change, by voice": 30, "text right after the update": 20}, context_update),
    _probe(3, "What does a turnComplete:false note do to a hand-off, a quiet line and running speech?",
           ("note_slot", "guide_slot", "rule_cuts_speech", "note_spoke_window_s", "transcript_tail_s"),
           {"0.3 s before the end of speech, gated or at once": 20, "0.3 s after the end of speech, gated or at once": 20,
            "into silence": 20, "during speech": 20}, notes),
    _probe(4, "Is `scheduling` on a function response accepted and honoured at low thinking, and where does it belong?",
           ("unbound_answer_slot",), {"inside the response": 10, "beside the response": 10}, scheduling),
    _probe(5, "What makes the wait for a 4 s answer shortest?", ("inline_answer_s",),
           {"open call for 4 s": 20, "receipt at 1.5 s": 20, "bridge sentence, receipt at once": 20, "progress after 1.5 s": 20},
           open_call),
    _probe(6, "How often does the model speak without a transcript, and after what?", ("untranscribed_alarm_s", "on_untranscribed"),
           {"long reply": 30}, untranscribed),
    _probe(7, "Does the duplex model call its tool when it is told to act?",
           ("work_from_transcript", "allow_writes", "duplex_style", "thinking_level"),
           {"shipped style at low, three runs of 10": 30, "quiet style at low, three runs of 10": 30,
            "shipped style at medium, three runs of 10": 30}, duplex_actions, _DUPLEX_USD),
    _probe(8, "Which end silence cuts nobody off?", ("end_silence_ms", "vad_prefix_ms", "vad_sensitivity"),
           {"500 ms": 20, "800 ms": 20, "1200 ms": 20, "800 ms, prefix 300 ms": 20, "800 ms, sensitivity LOW": 20}, end_silence),
    _probe(9, "Which way of greeting is heard?", ("greeting_via", "greeting_deadline_s", "spoken_window_s"),
           {"speech request": 20, "start prompt": 20}, greeting),
    _probe(10, "How often is a hand-off missed, how late is it, and is a late answer spoken?",
           ("recover_handoffs", "reply_grace_s", "handoff_grace_s", "settle_ms", "reoffer_unheard", "spoken_window_s", "tell_slot",
            "unbound_answer_slot"),
           {"short request": 10, "several clauses": 10, "with a correction": 10, "cancel or change": 10,
            "okay to a question": 20, "late answer as a text turn": 20}, handoffs),
    _probe(11, "Do sibling results need joining, are tool names prefixed, and does a reply always follow?",
           ("join_results_ms", "repair_tool_names", "no_reply_s"), {"joined at 0 ms": 20, "joined at 150 ms": 20}, tool_results),
)
