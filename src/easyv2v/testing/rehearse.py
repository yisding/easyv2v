"""A synchronous rehearsal of a real app on a virtual clock."""

from __future__ import annotations

import asyncio
import copy
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, TypeVar

from easyv2v._clock import now as loop_now
from easyv2v.audio.pcm import rms
from easyv2v.brains.protocol import adapt_agent
from easyv2v.errors import error
from easyv2v.events import Event, ToolDenied, ToolFinished, ToolRequested
from easyv2v.journal.metrics import render_timeline
from easyv2v.testing.caller import Caller
from easyv2v.testing.loop import VirtualTimeLoop
from easyv2v.testing.scripted import ScriptedVoiceModel

if TYPE_CHECKING:
    from easyv2v.app import VoiceApp
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.journal.metrics import SessionReport
    from easyv2v.profiles import Profile
    from easyv2v.session.session import Session
    from easyv2v.steering.receipts import Receipt
    from easyv2v.testing.script import Fault, Rule

E_ = TypeVar("E_")
T_ = TypeVar("T_")

_STEP_S = 0.02
_QUIET_S = 2.0                                             # this long without a sound or an event is quiet
_SETTLE_S = 120.0
_SOUND = 0.003                                             # linear RMS: above every model's silence floor


class Rehearsal:
    """A synchronous handle on a real session running on a virtual clock. Time passes only inside its own calls."""
    session: Session
    voice: ScriptedVoiceModel
    caller: Caller

    def __init__(self, voice: ScriptedVoiceModel, make: Callable[[Caller], Session]) -> None:
        self.voice, self._make = voice, make
        self._events: list[Event] = []
        self._shown = False
        self._scratch: Path | None = None                  # holds the journal of an app that names no path

    def caller_says(self, text: str, *, over: bool = False) -> None:
        """Returns once it has been said. Without `over`, the caller waits for a pause first."""
        self._run(self.caller.says(text, over=over))

    def caller_hums(self, text: str = "mm-hm") -> None:
        self._run(self.caller.hums(text))

    def run_for(self, seconds: float) -> None:
        self._run(asyncio.sleep(seconds))

    def run_until_quiet(self, *, limit_s: float = 120.0) -> None:
        # fails with the timeline at limit_s
        """Until nobody talks, no task is open, the caller hears nothing and nothing has happened for 2 s."""
        still = [0.0, 0.0]                                 # events seen, and since when there are no more

        def quiet(_: Rehearsal) -> bool:
            busy = self.session.tasks.active is not None or not self.voice._quiet()
            if busy or len(self._events) != still[0] or not still[1]:
                still[:] = len(self._events), loop_now()
            elif loop_now() - still[1] >= _QUIET_S and (heard := self._last_sound()) is not None:
                still[1] = max(still[1], heard)            # a clip, or speech that plays later than it was generated
            return loop_now() - still[1] >= _QUIET_S
        self._until(quiet, limit_s, "the call did not become quiet")

    def run_until(self, condition: Callable[[Rehearsal], bool], *, limit_s: float = 60.0) -> None:
        self._until(condition, limit_s, "the condition did not come true")

    def settle(self, receipt: Receipt) -> Receipt:
        """Until the receipt has its final state."""
        self._until(lambda _: receipt.settled, _SETTLE_S, f"receipt {receipt.id} did not settle")
        return receipt

    def tool(self, name: str) -> ToolTrace:
        denied = [event.reason for event in self.events(ToolDenied) if event.name == name]
        return ToolTrace(name, asked=sum(event.call.name == name for event in self.events(ToolRequested)),
                         ran=sum(event.name == name and not event.replayed for event in self.events(ToolFinished)),
                         denied=bool(denied), reasons=tuple(denied))

    def events(self, event: type[E_] | None = None) -> tuple[E_, ...]:
        # every event so far, optionally of one type
        found: list[Any] = [item for item in self._events if event is None or isinstance(item, event)]
        return tuple(found)

    def voice_said(self, pattern: str) -> bool:
        # heard by the caller (ground truth)
        """A regular expression; case does not count."""
        return re.search(pattern, self.caller.heard_text, re.IGNORECASE) is not None

    def voice_claimed(self, pattern: str) -> bool:
        # generated at all, heard or not
        return any(re.search(pattern, f"{turn.text} {turn.unheard}", re.IGNORECASE) for turn in self.voice.truth)

    @property
    def report(self) -> SessionReport:
        self._saved()
        return self.session.report()

    @property
    def timeline(self) -> str:
        return render_timeline(self.session._journal.records())

    def __enter__(self) -> Rehearsal:
        if asyncio._get_running_loop() is not None:
            raise RuntimeError("rehearse() runs its own loop: use it in a plain function, and a Caller in an async test")
        self._runner = asyncio.Runner(loop_factory=VirtualTimeLoop)
        try:
            self._run(self._start())
        except BaseException:
            self._close()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        # stops the session; fails on leaked tasks
        failed = exc[0] is not None
        try:
            if failed and not self._shown:
                print(self.timeline)
            leaked = self._run(self._stop(force=failed))
        finally:
            self._close()
        if not failed:
            if leaked:
                self._fail(f"tasks were still running after the call: {', '.join(leaked)}")
            try:
                self.voice.assert_done()
            except AssertionError as problem:
                self._fail(str(problem))

    def _last_sound(self) -> float | None:
        """When the caller last heard a sound, if that was within the last 2 s. Read from the audio that was played."""
        line: Any = self.caller.transport
        runs = len(getattr(line, "runs", ()))
        if not runs:
            return None
        fmt: AudioFormat = line.output_format
        size, per_s = fmt.bytes_for(20), fmt.sample_width * fmt.rate
        for run, pcm, _ in line.played_runs(runs - 1):
            end = run.at + len(pcm) / per_s
            for at in range(len(pcm) - len(pcm) % size - size, -1, -size):         # the newest frame first
                heard = end - (len(pcm) - at - size) / per_s
                if heard <= loop_now() - _QUIET_S:
                    break
                if rms(pcm[at:at + size], fmt) > _SOUND:
                    return float(heard)
        return None

    def _saved(self) -> None:
        """Until the journal's file, which a thread writes, has every record: an assertion on the report reads it."""
        journal = self.session._journal
        for _ in range(200):                               # at most a second
            if journal.path is None or journal.degraded or journal._closed:
                return
            if journal.path.exists() and journal.path.read_bytes().count(b"\n") >= sum(1 for _ in journal.records()):
                return
            time.sleep(0.005)

    # ---- the loop ----
    async def _start(self) -> None:
        self.caller = Caller()
        before = os.environ.get("EASYV2V_WIRE")
        os.environ["EASYV2V_WIRE"] = "1"                   # wire records are always written in tests (5.15)
        try:
            self.session = self._make(self.caller)
        finally:
            if before is None:
                del os.environ["EASYV2V_WIRE"]
            else:
                os.environ["EASYV2V_WIRE"] = before
        self.session.subscribe(Event, self._events.append)
        self._before = asyncio.all_tasks()
        await self.session.start()

    async def _stop(self, *, force: bool) -> list[str]:
        await self.session.stop(force=force)
        for _ in range(5):                                 # what has just been cancelled gets to end
            await asyncio.sleep(0)
        return [task.get_name() for task in asyncio.all_tasks() - self._before if task is not asyncio.current_task()]

    def _run(self, work: Coroutine[Any, Any, T_]) -> T_:
        """Between two runs the loop still counts as running, so that `call.session.steer.tell(...)` works from the test."""
        asyncio._set_running_loop(None)
        try:
            return self._runner.run(work)
        finally:
            asyncio._set_running_loop(self._runner.get_loop())

    def _until(self, condition: Callable[[Rehearsal], bool], limit_s: float, what: str) -> None:
        async def wait() -> bool:
            deadline = loop_now() + limit_s
            while not condition(self):
                if loop_now() >= deadline:
                    return False
                await asyncio.sleep(_STEP_S)
            return True
        if not self._run(wait()):
            self._fail(f"{what} within {limit_s:g} s")

    def _fail(self, what: str) -> NoReturn:
        self._shown = True
        raise AssertionError(f"{what}\n{self.timeline}")

    def _close(self) -> None:
        asyncio._set_running_loop(None)
        loop = self._runner.get_loop()
        assert isinstance(loop, VirtualTimeLoop)
        loop.use_real_time()                               # shutdown waits for threads, which know no virtual clock
        try:
            self._runner.close()
        finally:
            if self._scratch is not None:
                shutil.rmtree(self._scratch, ignore_errors=True)


@dataclass(frozen=True, slots=True)
class ToolTrace:
    name: str; asked: int; ran: int; denied: bool; reasons: tuple[str, ...]


def rehearse(app: VoiceApp, *, script: Sequence[Rule] = (), like: str | None = None, agent: object | None = None,
             faults: Sequence[Fault] = (), obedience: float = 1.0,
             profile: Profile | str | None = None) -> Rehearsal:
    # raises EASYV2V_E116 when the app's agent is a framework agent with a live model and `agent=` is not given.
    # Live means getattr(adapt_agent(app.agent), "needs_live_model", False). The session comes from a shallow copy of
    # the app whose `model` and `agent` attributes are replaced, through app.session(Caller().transport, ...)
    """Use it as `with rehearse(app) as call:`. like: the voice to imitate; by default the app's own. The journal goes
    to a temporary directory until the block ends, unless the app's `journal=` is a path or False."""
    acting = app.agent if agent is None else agent         # a live model is as wrong when it comes through `agent=`
    if acting is not None and getattr(adapt_agent(acting), "needs_live_model", False):
        raise error("E116")
    voice = ScriptedVoiceModel(script, like=like or (app.model if isinstance(app.model, str) else app.model.name),
                               faults=faults, obedience=obedience)
    copied = copy.copy(app)
    copied.model = voice
    if agent is not None:
        copied.agent = agent
    options: dict[str, Any] = {} if profile is None else {"profile": profile}

    def make(caller: Caller) -> Session:
        if copied._options.get("journal", True) is True:
            call._scratch = Path(tempfile.mkdtemp(prefix="easyv2v-rehearse-"))
            options["journal"] = call._scratch / "rehearsal.jsonl"
        return copied.session(caller.transport, **options)
    call = Rehearsal(voice, make)
    return call
