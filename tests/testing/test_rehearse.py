"""rehearse(): the handle against a fake Session, and then the real one in every row."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from easyv2v.audio.formats import AudioFormat
from easyv2v.brains import detect, protocol as brains
from easyv2v.brains.protocol import Answer
from easyv2v.errors import EasyV2VError
from easyv2v.events import AssistantStarted, CallerSaid, Event, SessionStarted, ToolDenied, ToolFinished, ToolRequested
from easyv2v.journal.metrics import SessionReport, report_from
from easyv2v.journal.writer import Journal
from easyv2v.models import protocol as p
from easyv2v.session.session import Session
from easyv2v.testing import vox
from easyv2v.testing.brain import ScriptedBrain
from easyv2v.testing.rehearse import rehearse
from easyv2v.testing.script import on_caller, on_start
from tests.support import make_tool_call
from tests.support.build import BIDI, DUPLEX, LIVE, TURN_BASED
from tests.testing.kit import voice_setup


class FakeSession:
    """Connects the voice, feeds it silence and reports what it says. Everything else is a switch for the tests."""
    def __init__(self, model: Any, transport: Any, options: dict[str, Any]) -> None:
        self.model, self.transport, self.options = model, transport, options
        self.tasks = SimpleNamespace(active=None)
        self.leaks = self.stopped = self.forced = False
        self._journal = Journal(None, session_id="s_1", wire=False)
        self._handlers: list[Callable[[Event], object]] = []
        self._jobs: list[asyncio.Task[None]] = []

    def subscribe(self, event: type[Event], handler: Callable[[Event], object]) -> None:
        self._handlers.append(handler)

    def emit(self, name: str, event: Event, **data: Any) -> None:
        self._journal.write(name, data)
        for handler in self._handlers:
            handler(event)

    async def start(self) -> None:
        self._journal.write("header", {})
        setup = voice_setup(self.model)
        self.link = await self.model.connect(setup, tap=lambda direction, frame: None, conn=1)
        self._jobs = [asyncio.create_task(self._pump(setup)), asyncio.create_task(self._read())]

    async def _pump(self, setup: p.SessionSetup) -> None:
        while True:
            self.link.push_audio(bytes(setup.input_format.bytes_for(20)))
            await asyncio.sleep(0.02)

    async def _read(self) -> None:
        said = 0
        async for event in self.link.events():
            if isinstance(event, p.Transcript):
                said += 1
                self.emit("assistant_said", AssistantStarted(segment=said, in_force=()), text=event.text.strip(), unheard="",
                          interrupted=False, confidence="high", segment=said)

    async def stop(self, *, force: bool = False) -> SessionReport:
        self.stopped, self.forced = True, force
        await self.link.close()
        for job in self._jobs[:1]:
            job.cancel()
        if self.leaks:
            self._stray = asyncio.create_task(asyncio.sleep(60), name="stray")
        return self.report()

    def report(self) -> SessionReport:
        return report_from(self._journal.records())


class App:
    """A VoiceApp as far as rehearse() uses it."""
    def __init__(self, agent: object | None = None, model: Any = LIVE, session: type[Any] | None = None, **options: Any) -> None:
        self.model, self.agent, self._options = model, agent, {"journal": False, **options}
        self.made: list[Any] = []
        self._session = session

    def session(self, transport: Any, **overrides: Any) -> Any:
        if self._session is None:
            made: Any = FakeSession(self.model, transport, {**overrides, "agent": self.agent})
        else:
            made = self._session(model=self.model, agent=self.agent, transport=transport,
                                 **{**self._options, **overrides})
        self.made.append(made)
        return made


def _rehearse(app: App, **options: Any) -> Any:
    return rehearse(app, **options)                          # type: ignore[arg-type]


HELLO = on_start().says("Good morning.", after_ms=1_000)


def test_rehearse_is_synchronous_and_prints_timeline(capsys: pytest.CaptureFixture[str]) -> None:
    app, agent = App(), ScriptedBrain()
    with _rehearse(app, script=[HELLO], agent=agent, profile="fast") as call:
        session = app.made[0]
        assert session.options == {"profile": "fast", "agent": agent}
        assert session.model is call.voice and session.transport is call.caller.transport
        assert (app.model, app.agent) == (LIVE, None), "the app itself is not changed"
        call.run_for(0.5)
        assert not call.voice_claimed("morning") and call.events() == ()
        call.run_until_quiet()
        assert call.voice_claimed("good MORNING") and not call.voice_said("morning"), "generated, but this session plays nothing"
        assert "morning." in call.timeline and call.report.turns[0].text == "Good"
        assert len(call.events(AssistantStarted)) == len(call.events()) > 0 and call.events(SessionStarted) == ()
        looks: list[int] = []

        def third_look(seen: object) -> bool:
            assert seen is call
            looks.append(1)
            return len(looks) == 3
        call.run_until(third_look)
        assert len(looks) == 3
    assert session.stopped and not session.forced and capsys.readouterr().out == "", "nothing is printed when all is well"

    with pytest.raises(ZeroDivisionError), _rehearse(App(), script=[HELLO]) as call:
        call.run_for(3.0)
        1 / 0                                                # noqa: B018
    assert "morning." in capsys.readouterr().out, "a failing test shows what happened"


def test_a_wait_that_runs_out_fails_with_the_timeline(capsys: pytest.CaptureFixture[str]) -> None:
    for wait in ("run_until", "run_until_quiet"):
        app = App()
        with pytest.raises(AssertionError) as caught, _rehearse(app, script=[HELLO]) as call:
            app.made[0].tasks.active = "t1"                  # a task that never ends
            if wait == "run_until":
                call.run_until(lambda _: False, limit_s=5.0)
            else:
                call.run_until_quiet(limit_s=5.0)
        assert "within 5 s" in str(caught.value) and "morning." in str(caught.value)
        assert app.made[0].forced and capsys.readouterr().out == "", "the timeline is shown once"


def test_leaked_tasks_and_an_unfinished_voice_fail() -> None:
    app = App()
    with pytest.raises(AssertionError, match="still running after the call: stray"), _rehearse(app) as call:
        call.run_for(0.1)
        app.made[0].leaks = True
    with pytest.raises(AssertionError, match="never used"), _rehearse(App(), script=[on_caller("x").says("y")]) as call:
        call.run_for(0.1)


def test_tool_trace() -> None:
    with _rehearse(App()) as call:
        session = call.session
        for event in (ToolRequested(call=make_tool_call("book_slot", id="c1")),
                      ToolDenied(call_id="c1", name="book_slot", reason="verify first", rule="stage"),
                      ToolRequested(call=make_tool_call("find_slot", id="c2")),
                      ToolFinished(call_id="c2", name="find_slot", ok=False, ms=1.0, replayed=False),
                      ToolFinished(call_id="c3", name="find_slot", ok=True, ms=1.0, replayed=True)):
            session.emit("x", event)
        book, find = call.tool("book_slot"), call.tool("find_slot")
        assert (book.asked, book.ran, book.denied, book.reasons) == (1, 0, True, ("verify first",))
        assert (find.asked, find.ran, find.denied, find.reasons) == (1, 1, False, ())


async def test_rehearse_inside_a_running_loop_says_what_to_do() -> None:
    with pytest.raises(RuntimeError, match="runs its own loop"):
        _rehearse(App()).__enter__()


class LiveBrain(ScriptedBrain):
    needs_live_model = True


class FrameworkAgent:
    """No Brain and not callable: only a registered adapter can make something of it."""
    def __init__(self, *, live: bool) -> None:
        self.live = live


def test_rehearse_refuses_live_framework_agent() -> None:
    with pytest.raises(EasyV2VError) as caught:
        _rehearse(App(agent=LiveBrain(Answer("x"))))
    assert caught.value.code == "EASYV2V_E116" and "ScriptedBrain" in str(caught.value)
    _rehearse(App(agent=LiveBrain(Answer("x"))), agent=ScriptedBrain(Answer("x")))
    _rehearse(App(agent=ScriptedBrain(Answer("x"))))
    _rehearse(App())
    with pytest.raises(EasyV2VError) as caught:              # a live model is as wrong when it comes through `agent=`
        _rehearse(App(), agent=LiveBrain(Answer("x")))
    assert caught.value.code == "EASYV2V_E116"


def test_rehearse_refuses_a_live_agent_behind_a_registered_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(brains, "REGISTERED", registered := list(brains.REGISTERED))
    monkeypatch.setattr(detect, "REGISTERED", registered)
    brains.register_brain(lambda agent: isinstance(agent, FrameworkAgent),
                          lambda agent: (LiveBrain if agent.live else ScriptedBrain)(Answer("Friday is free.")))
    live, offline = FrameworkAgent(live=True), FrameworkAgent(live=False)
    for app, options in ((App(agent=live), {}), (App(), {"agent": live}), (App(agent=offline), {"agent": live})):
        with pytest.raises(EasyV2VError) as caught:
            _rehearse(app, **options)
        assert caught.value.code == "EASYV2V_E116"
    _rehearse(App(agent=offline))
    app = App(agent=live)
    with _rehearse(app, agent=offline) as call:
        call.run_for(0.1)
    assert app.made[0].options["agent"] is offline


def test_wire_records_are_on_while_the_session_is_made(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str | None] = []

    class Looks(App):
        def session(self, transport: Any, **overrides: Any) -> Any:
            seen.append(os.environ.get("EASYV2V_WIRE"))
            return super().session(transport, **overrides)

    for before in (None, "0"):
        monkeypatch.delenv("EASYV2V_WIRE", raising=False) if before is None else monkeypatch.setenv("EASYV2V_WIRE", before)
        with _rehearse(Looks()) as call:
            call.run_for(0.1)
        assert seen[-1] == "1" and os.environ.get("EASYV2V_WIRE") == before, "the environment is as it was"


def test_run_until_quiet_waits_for_sound_that_the_caller_still_hears() -> None:
    """Nothing happens at the voice or in the session, and yet something plays: a clip, or audio held back."""
    app = App()
    with _rehearse(app) as call:
        line: Any = call.caller.transport
        fmt = AudioFormat()

        async def play() -> None:
            await line.open(fmt, fmt)
            line.write(vox.encode("one two three four five six seven eight nine ten", fmt))        # 3 s of sound
        call._run(play())
        call.run_until_quiet()
        assert call.voice_said("nine ten"), "returned while the caller was still listening"
        began = call._run(_now())
        call.run_until_quiet()
        assert call._run(_now()) - began == pytest.approx(2.0, abs=0.05), "silence that is played is quiet"


async def _now() -> float:
    return asyncio.get_running_loop().time()


@pytest.mark.parametrize("like", [LIVE, BIDI, TURN_BASED])
def test_rehearse_a_real_session(like: str) -> None:
    app = App(agent=ScriptedBrain(Answer("Friday at three is free.")), session=Session, greeting="Welcome to Bright Dental")
    with _rehearse(app, like=like) as call:
        call.run_until_quiet()
        call.caller_says("Please book me for Friday")
        call.run_until_quiet()
        receipt = call.session.steer.tell("Bring your insurance card")           # straight from the test, between two waits
        assert call.settle(receipt) is receipt and receipt.proven, receipt.why
        call.run_until_quiet()
        assert call.voice_said("Friday at three is free") and call.voice_said("insurance card")
        [said] = [event.text for event in call.events(CallerSaid) if event.settled]
        assert said.lower() == "please book me for friday"
        assert [task.answer for task in call.report.tasks] == ["Friday at three is free."]


def test_rehearse_a_real_session_on_duplex() -> None:
    """The voice of this row claims without calling: what the agent finds out reaches nobody, and the report says so."""
    app = App(agent=ScriptedBrain(Answer("Friday at three is free.")), session=Session)
    with _rehearse(app, like=DUPLEX) as call:
        call.caller_says("Please book me for Friday")
        call.run_until_quiet()
        assert call.voice_said("updated that for you") and call.report.handoffs.false_claims == 1


def test_obedience_zero_is_silenced_by_the_session() -> None:
    """The voice ignores the stop order; the caller still hears nothing more."""
    app = App(session=Session)
    with _rehearse(app, script=[on_start().says("one two three four five six seven eight nine ten", after_ms=0)],
                   obedience=0.0) as call:
        call.run_for(1.2)
        receipt = call.session.steer.silence()
        call.settle(receipt)
        call.run_until_quiet()
        assert call.voice_claimed("ten") and call.voice_said("one two") and not call.voice_said("ten")
