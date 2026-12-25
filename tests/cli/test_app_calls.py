"""What VoiceApp does for each call, and what it prints while it serves."""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import socket
import sys
from collections.abc import Awaitable, Callable
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from websockets.asyncio.client import connect

from easyv2v import app as app_module, events as ev
from easyv2v.app import VoiceApp
from easyv2v.brains import tool_loop
from easyv2v.brains.protocol import BrainInfo, BrainThread, ToolControl
from easyv2v.errors import error
from easyv2v.oversight import Monitor
from easyv2v.profiles import BridgePolicy
from easyv2v.session.session import Session
from easyv2v.steering.receipts import ReceiptRecord, ReceiptState
from easyv2v.steering.stages import Stage
from easyv2v.testing import Caller, ScriptedVoiceModel, rehearse
from easyv2v.tools import Allow, ToolCall, ToolRule, tool
from easyv2v.transports import local
from easyv2v.types import TaskRecord, TaskStatus, Told
from tests.support import FakeTransport, StubModel, make_clip, make_transport_info

PERSONA = "You are the receptionist of Bright Dental."


class DeskBrain:
    """An agent that is described, and never run."""
    def __init__(self, *tools: str, needs_approval: frozenset[str] = frozenset()) -> None:
        self.info = BrainInfo(name='OpenAI Agents "desk"', tools=ToolControl.INTERCEPT, memory="thread",
                              tool_list=tuple((name, "") for name in tools), needs_approval=needs_approval)

    async def open(self, conversation_id: str) -> BrainThread:
        raise AssertionError("nothing runs this agent")


class FakeSession:
    """Stands where app.py builds a Session: keeps what it was given, and ends at once."""
    made: list[FakeSession] = []

    def __init__(self, **options: Any) -> None:
        self.options, self.steps = options, list[str]()
        self._hooks: list[Callable[[Any], object]] = []
        FakeSession.made.append(self)

    async def __aenter__(self) -> FakeSession:
        for hook in self._hooks:
            hook(self)
        self.steps.append("started")
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.steps.append("stopped")

    async def wait_closed(self) -> Any:
        self.steps.append("waited")
        return SimpleNamespace(reason="caller_left")


@pytest.fixture
def sessions(monkeypatch: pytest.MonkeyPatch) -> list[FakeSession]:
    monkeypatch.setattr(app_module, "Session", FakeSession)
    monkeypatch.setattr(FakeSession, "made", [])
    return FakeSession.made


def serving(monkeypatch: pytest.MonkeyPatch, *transports: Any) -> dict[str, Any]:
    """Replace the server: it hands over these calls, one after the other. Returns what it was started with."""
    seen: dict[str, Any] = {}

    async def serve(mode: str, on_call: Callable[[Any], Awaitable[None]], **options: Any) -> None:
        seen.update(options, mode=mode)
        for transport in transports:
            await on_call(transport)
    server: Any = ModuleType("easyv2v.transports.server")
    server.serve = serve
    monkeypatch.setitem(sys.modules, "easyv2v.transports.server", server)
    return seen


def test_on_session_sees_every_call(sessions: list[FakeSession], monkeypatch: pytest.MonkeyPatch) -> None:
    app = VoiceApp(PERSONA, model=StubModel())
    seen: list[object] = []

    @app.on_session
    def each(session: Session) -> None:
        seen.append(session)
    calls = [FakeTransport(make_transport_info("twilio")) for _ in range(3)]
    started = serving(monkeypatch, *calls)
    app.run("twilio", port=9000, token="t", max_calls=3, auth_token="a")
    live = [session for session in sessions if session.steps]                 # the others were only checked
    assert seen == live and [session.options["transport"] for session in live] == calls
    assert all(session.steps == ["started", "waited", "stopped"] for session in live)
    assert started == {"mode": "twilio", "host": "127.0.0.1", "port": 9000, "token": "t", "max_calls": 3, "auth_token": "a"}


@pytest.mark.virtual_time
async def test_on_session_runs_in_a_real_session() -> None:
    app, seen = VoiceApp(PERSONA, model=ScriptedVoiceModel(), journal=False), list[Session]()

    async def each(session: Session) -> None:
        seen.append(session)
    assert app.on_session(each) is each                                      # it works as a decorator
    async with app.session(Caller().transport) as first:
        pass
    async with app.session(Caller().transport) as second:
        pass
    assert seen == [first, second]


def test_facts_deps_and_memory_key_are_made_for_each_call(sessions: list[FakeSession]) -> None:
    given = {"known": True}
    app = VoiceApp(PERSONA, model=StubModel(), facts=given, deps=lambda info: ["db", info.caller_id],
                   conversation_id=lambda info: info.caller_id)
    info = make_transport_info("twilio")
    app.session(FakeTransport(info))
    app.session(FakeTransport(info))
    one, two = (session.options for session in sessions)
    assert one["facts"] == given and one["facts"] is not given and one["facts"] is not two["facts"]
    assert one["deps"] == ["db", info.caller_id] and one["deps"] is not two["deps"]
    assert one["conversation_id"] == info.caller_id
    VoiceApp(PERSONA, model=StubModel(), facts=lambda: {"fresh": len(sessions)}, deps="shared").session(FakeTransport())
    assert sessions[-1].options["facts"] == {"fresh": 2} and sessions[-1].options["deps"] == "shared"


def test_a_director_class_is_built_for_each_call(sessions: list[FakeSession]) -> None:
    class Coach:
        async def review(self, view: object) -> None: ...
    factory: Any = Coach
    app = VoiceApp(PERSONA, model=StubModel(), directors=[factory])
    app.session(FakeTransport())
    app.session(FakeTransport())
    (one,), (two,) = (session.options["directors"] for session in sessions)
    assert isinstance(one, Coach) and isinstance(two, Coach) and one is not two


def test_overrides_and_replaced_attributes_reach_the_session(sessions: list[FakeSession]) -> None:
    app = VoiceApp(PERSONA, model=StubModel(), profile="fast", language="fr")
    app.model = other = StubModel("gemini/gemini-live-1")                     # what rehearse() does on a copy
    app.agent = agent = DeskBrain()
    app.session(FakeTransport(), profile="strict")
    options = sessions[0].options
    assert options["model"] is other and options["agent"] is agent
    assert (options["profile"], options["language"], options["instructions"]) == ("strict", "fr", PERSONA)
    with pytest.raises(Exception, match="E101"):
        app.session(FakeTransport(), **{"profil": "strict"})                  # type: ignore[arg-type]


def test_what_rehearse_and_the_demo_rely_on(sessions: list[FakeSession]) -> None:
    """They read the options as given, replace both attributes on a shallow copy, and override the journal and the profile."""
    first = StubModel()
    app = VoiceApp(PERSONA, model=first, journal=False, language="fr")
    assert app._options == {"journal": False, "language": "fr"} and VoiceApp(PERSONA)._options == {}
    copied = copy.copy(app)
    copied.model, copied.agent = other, agent = StubModel("gemini/gemini-live-1"), DeskBrain()
    copied.session(FakeTransport(), journal=True, profile="strict")
    app.session(FakeTransport())
    changed, own = (session.options for session in sessions)
    assert (changed["model"], changed["agent"], changed["journal"], changed["profile"]) == (other, agent, True, "strict")
    assert (own["model"], own["agent"], own["journal"]) == (first, None, False) and "profile" not in own
    assert all(session.steps == [] for session in sessions)                   # built, not started
    assert app._options == {"journal": False, "language": "fr"}


async def test_a_call_through_the_real_server() -> None:
    """The browser server on a loopback port: a WebSocket is a call, and hanging up ends its session."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app, started = VoiceApp(PERSONA, model=ScriptedVoiceModel(strict=False), journal=False), asyncio.Queue[Session]()

    @app.on_session
    async def each(session: Session) -> None:
        started.put_nowait(session)
    serving = asyncio.create_task(app.serve("browser", port=port))
    try:
        async with asyncio.timeout(20):
            while True:
                try:
                    async with connect(f"ws://127.0.0.1:{port}/ws", proxy=None) as page:
                        await page.send('{"type": "config", "echo": "headset"}')
                        session = await started.get()
                    break
                except OSError:                                              # not listening yet
                    await asyncio.sleep(0.02)
            assert (await session.wait_closed()).reason
    finally:
        serving.cancel()
        await asyncio.wait({serving})
    assert serving.cancelled()


@pytest.mark.virtual_time
async def test_a_local_call_prints_banner_console_and_summary(monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    """serve("local") from the first check to the last line, on the real session. Only the devices are replaced."""
    caller, asked = Caller(), list[dict[str, Any]]()

    def devices(**options: Any) -> Any:
        asked.append(options)
        return caller.transport
    monkeypatch.setattr(local, "LocalTransport", devices)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())          # the extra is installed
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    monkeypatch.delenv("EASYV2V_QUIET", raising=False)

    async def agent(request: str) -> str:
        await asyncio.sleep(6.0)
        return "Thursday at nine thirty is free."
    app = VoiceApp(PERSONA, model=ScriptedVoiceModel(strict=False), agent=agent, agent_can=["find free slots"],
                   greeting="Bright Dental, hello.", journal=False)

    @app.on_session
    async def each(session: Session) -> None:
        await caller.hears("hello")
        await caller.says("Is Thursday morning free?")
        await caller.hears("nine thirty")
        session.end_call(reason="done")
    await app.serve("local", echo="headset")                                         # returns when the call is over
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert out == "" and asked == [{"echo": "headset"}]
    assert lines[0].startswith("easyv2v ") and lines[0].endswith("profile balanced  local")
    at = [next(number for number, line in enumerate(lines) if wanted in line) for wanted in (
        "echo     headset: the caller can interrupt by voice", "journal  off", "Is Thursday morning free?", "task t1 done",
        "waiting on agent", "nine thirty is free")]
    assert at == sorted(at)                                                          # the banner, then the call as it went
    assert any("t1 told: heard" in line for line in lines[at[4]:])                   # maybe before the voice ends its sentence
    assert lines[-1].startswith("1 of 1 turns handed over (100%), 0 missed and recovered, 0 unheard, 0 steers superseded")


async def test_run_inside_a_loop_names_the_way_out() -> None:
    with pytest.raises(Exception, match=r"await app\.serve\('browser'\)"):
        VoiceApp(PERSONA, model=StubModel()).run("browser")


# ---- the banner ------------------------------------------------------------------------------------------------

def banner(app: VoiceApp, where: str = "local") -> str:
    return app_module._banner(app, app._examine(), where)


def test_banner_lists_caller_approved_and_undeclared_tools_hold_waiting_and_echo() -> None:
    brain = DeskBrain("check_identity", "find_slots", "book_slot", "refund", "note_down",
                      needs_approval=frozenset({"refund"}))
    app = VoiceApp(PERSONA, model=StubModel(), agent=brain, voice="marin", read_only=["check_identity", "find_slots"],
                   tool_rules={"book_slot": ToolRule(confirm="Shall I book {day}?")},
                   stages=[Stage("verify", tools=["check_identity"], exits=["schedule", "help"]),
                           Stage("schedule", tools=["find_slots", "book_slot"], exits=["wrap_up"]), Stage("wrap_up"), Stage("help")],
                   monitors=[Monitor(lambda speech: None, mode="hold")])
    text = banner(app, "twilio on :8765")
    one_line = " ".join(text.split())
    assert text.startswith("easyv2v ") and "(voice marin)  profile balanced  twilio on :8765" in text.splitlines()[0]
    assert 'OpenAI Agents "desk", 5 tools. Tool gate: intercept. Memory: its own session, transactional' in one_line
    assert "check_identity (read) [verify]" in one_line and "book_slot (write, the caller confirms) [schedule]" in one_line
    assert "refund (write, the caller approves)" in one_line
    assert "undeclared (treated as writes): refund, note_down; declare reads with read_only=" in one_line
    assert "verify -> schedule -> wrap_up also: help" in one_line
    assert "off until a monitor arms it; then up to 1,100 ms added to speech" in one_line
    assert "no waiting clip, so silence has no hard limit" in one_line
    assert "half duplex" in one_line and "press Enter" in one_line
    assert "provisional on this model: easyv2v doctor --model openai/gpt-live-1.2" in one_line

    strict = VoiceApp(PERSONA, model=StubModel(), agent=brain, profile="strict", approvals=lambda call, view: Allow(),
                      bridge=BridgePolicy(waiting_clip=make_clip()))
    one_line = " ".join(banner(strict).split())
    assert "up to 1,100 ms added to all speech" in one_line and "refund (write, the caller confirms)" in one_line
    assert "our own audio after 12 s, so silence has a hard limit" in one_line
    assert "hold" not in banner(VoiceApp(PERSONA, model=StubModel()))        # no line when no hold can engage


def test_an_agents_own_tool_specs_declare_their_effect() -> None:
    @tool(effect="read")
    def find_slots(day: str) -> str:
        """Find the free slots of a day."""
        return "9:30"

    async def chat(messages: Any, tools: Any) -> Any:
        raise AssertionError("nothing runs this agent")

    def desk(model: Any, **options: Any) -> VoiceApp:
        return VoiceApp(PERSONA, model=model, agent=tool_loop(chat, tools=[find_slots]), **options)
    app = desk(StubModel())
    found = app._examine()
    assert "find_slots (read)   undeclared (treated as writes): none" in banner(app) and found.specs == ()
    duplex = "gemini/gemini-live-duplex-1"                                    # writes are off there: E411 names them
    assert "EASYV2V_E411" not in {issue.code for issue in desk(duplex).check()}
    ruled = {"find_slots": ToolRule(effect="write")}                          # the app's own rule wins
    assert "find_slots (write)" in banner(desk(StubModel(), tool_rules=ruled))
    assert "EASYV2V_E411" in {issue.code for issue in desk(duplex, tool_rules=ruled).check()}


def test_banner_counts_and_lists_only_tools_that_exist() -> None:
    one = VoiceApp(PERSONA, model=StubModel(), agent=DeskBrain("find_slots"), read_only=["find_slotz"])
    found = one._examine()
    assert [problem.code for problem in found.problems] == ["EASYV2V_E107"]
    text = app_module._tools_line(one, found)                                # doctor prints this for a broken app, too
    assert "find_slotz" not in text and "find_slots (write)" in text
    assert '"desk", 1 tool. Tool gate' in app_module._agent_line(found)
    opaque = VoiceApp(PERSONA, model=StubModel(), agent=lambda request: "yes", read_only=["lookup"], agent_can=["look up"])
    assert "lookup (read)" in banner(opaque)                                 # nobody can list these tools: the rule names one

    def lookup(name: str) -> str:
        """Look up a caller."""
        return name
    by_function = VoiceApp(PERSONA, model=StubModel(), agent=lambda request: "yes", read_only=[lookup])   # type: ignore[list-item]
    assert "lookup (read)" in banner(by_function)
    row = StubModel().row().behaviour
    used = [name for name in row.__dataclass_fields__ if not getattr(row, name).source.startswith("n/a")]
    provisional = sum(getattr(row, name).grade == "provisional" for name in used)
    assert f"defaults {provisional} are provisional" in banner(VoiceApp(PERSONA, model=StubModel()))


def test_banner_and_check_of_a_real_framework_agent() -> None:
    agents = pytest.importorskip("agents")

    async def lookup_order(order_id: str) -> str:
        """Find an order."""
        return "delivered"

    async def issue_refund(order_id: str, cents: int) -> str:
        """Refund an order."""
        return "refunded"
    support = agents.Agent(name="support", instructions="Resolve order problems.", tools=[
        agents.function_tool(lookup_order), agents.function_tool(needs_approval=True)(issue_refund)])
    asked = VoiceApp(PERSONA, model=StubModel(), agent=support, read_only=["lookup_order"])
    (warning,) = [issue for issue in asked.check() if issue.code == "EASYV2V_W106"]
    assert "issue_refund" in warning.message and not warning.blocking
    one_line = " ".join(banner(asked).split())
    assert "2 tools. Tool gate: intercept" in one_line and "lookup_order (read)" in one_line
    assert "issue_refund (write, the caller approves)" in one_line and "undeclared (treated as writes): issue_refund" in one_line
    gated = VoiceApp(PERSONA, model=StubModel(), agent=support, read_only=["lookup_order"],
                     tool_rules={"issue_refund": ToolRule(effect="irreversible", gate=lambda call, view: Allow())})
    assert gated.check() == []
    one_line = " ".join(banner(gated).split())
    assert "issue_refund (irreversible, your code decides)" in one_line and "undeclared (treated as writes): none" in one_line
    typo = VoiceApp(PERSONA, model=StubModel(), agent=support, read_only=["lookup_ordr"])
    assert "lookup_order" in next(issue for issue in typo.check() if issue.code == "EASYV2V_E107").fix


def test_banner_of_duplex_says_experimental() -> None:
    text = banner(VoiceApp(PERSONA, model="gemini/gemini-live-duplex-1", agent=DeskBrain()))
    assert ("Experimental. This model accepts no text after start. Results can be spoken only while it has a tool call open; "
            "pass speaker= to be sure they are heard. Write tools are off.") in text


@pytest.mark.parametrize(("tty", "quiet", "printed"), [(True, "", True), (True, "1", False), (False, "", False)])
def test_banner_is_for_a_person_at_a_terminal(tty: bool, quiet: str, printed: bool, sessions: list[FakeSession],
                                              monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("EASYV2V_QUIET", quiet)
    serving(monkeypatch)
    app = VoiceApp(PERSONA, model=StubModel())
    monkeypatch.setattr(sys.stderr, "isatty", lambda: tty, raising=False)
    app.run("browser")
    out, err = capsys.readouterr()
    assert out == "" and ("browser on :8765" in err) is printed


# ---- the live console ------------------------------------------------------------------------------------------

def test_console_shows_the_call_as_it_happens(capsys: pytest.CaptureFixture[str]) -> None:
    async def agent(request: str) -> str:
        await asyncio.sleep(1.0)
        return "Thursday at nine thirty is free."
    app = VoiceApp(PERSONA, model=StubModel(), agent=agent, agent_can=["find free slots"], greeting="Bright Dental, hello.",
                   journal=False)

    @app.on_session
    def show(session: Session) -> None:
        app_module._Console(session)
    with rehearse(app) as call:
        call.run_until_quiet()
        call.caller_says("Is Thursday morning free?")
        call.run_until_quiet()
        report = call.report
    lines = capsys.readouterr().err.splitlines()
    assert any("Is Thursday morning free?" in line for line in lines)
    assert any("nine thirty" in line for line in lines)
    assert any("t1" in line and "running" in line for line in lines)
    assert len(lines) == len(set(lines))                                     # one line per change, not per event
    summary = app_module._summary(report)
    assert summary.startswith("1 of 1 turns handed over (100%), 0 missed and recovered, 0 unheard")
    assert "first word p50" in summary and "answers p50" in summary


def test_a_call_that_ends_early_is_explained(sessions: list[FakeSession], monkeypatch: pytest.MonkeyPatch,
                                             caplog: pytest.LogCaptureFixture) -> None:
    async def ended(self: FakeSession) -> Any:
        return SimpleNamespace(reason="EASYV2V_E303")
    monkeypatch.setattr(FakeSession, "wait_closed", ended)
    serving(monkeypatch, FakeTransport())
    VoiceApp(PERSONA, model=StubModel()).run("browser")
    assert "the call ended early" in caplog.text and "E303" in caplog.text


class Line:
    """Where a console listens. The test publishes the events of a call."""
    def __init__(self) -> None:
        self.listeners: list[tuple[type[Any], Callable[[Any], object]]] = []

    def subscribe(self, kind: type[Any], handler: Callable[[Any], object]) -> object:
        self.listeners.append((kind, handler))
        return SimpleNamespace(close=lambda: None)

    def publish(self, capsys: pytest.CaptureFixture[str], *events: ev.Event) -> list[str]:
        """What the console printed for these events."""
        for event in events:
            for kind, handler in self.listeners:
                if isinstance(event, kind):
                    handler(event)
        out, err = capsys.readouterr()
        assert out == ""
        return err.splitlines()


@pytest.fixture
def line(monkeypatch: pytest.MonkeyPatch) -> Line:
    monkeypatch.setenv("COLUMNS", "200")                                     # a wide terminal: one line for each event
    listened: Any = Line()
    app_module._Console(listened)
    assert [kind for kind, _ in listened.listeners] == [ev.Event]            # one subscription keeps the order of the events
    made: Line = listened
    return made


def task(revision: int, status: TaskStatus, at: float, id: str = "t3") -> ev.TaskChanged:
    return ev.TaskChanged(task=TaskRecord(id, revision, status, Told.NOTHING, "handoff", (), "a refund", 1), why="", at=at)


def directive(state: ReceiptState, at: float, **fields: Any) -> ev.DirectiveState:
    return ev.DirectiveState(record=ReceiptRecord("r7", "tell", "The 3 pm slot just opened.", state, **fields), at=at)


def test_console_prints_a_receipt_once_it_has_settled(line: Line, capsys: pytest.CaptureFixture[str]) -> None:
    assert line.publish(capsys, *(directive(state, 1.0) for state in (ReceiptState.HELD, ReceiptState.SENT, ReceiptState.ACKED))) == []
    (settled,) = line.publish(capsys, directive(ReceiptState.OBSERVED, 4.1, steer_latency_ms=3100.0))
    assert settled.split() == ["04.1", "tell", "observed,", "steer", "3.1", "s"]
    (failed,) = line.publish(capsys, directive(ReceiptState.FAILED, 9.0, why="acked, not followed"))
    assert " ".join(failed.split()) == "09.0 tell FAILED, acked, not followed"
    assert line.publish(capsys, ev.AssistantText(delta="Hello", segment=1), ev.CallerPartial(text="Is")) == []     # not per word


def test_console_shows_a_revision_and_no_state_twice(line: Line, capsys: pytest.CaptureFixture[str]) -> None:
    (first,) = line.publish(capsys, task(1, TaskStatus.RUNNING, 24.6))
    assert first.split() == ["24.6", "task", "t3", "running"]
    assert line.publish(capsys, task(1, TaskStatus.RUNNING, 25.0)) == []     # an action of the task changed, not its state
    (revised,) = line.publish(capsys, task(2, TaskStatus.RUNNING, 26.3))
    assert revised.split() == ["26.3", "task", "t3", "revised", "(rev", "2):", "running"]
    (done,) = line.publish(capsys, task(2, TaskStatus.DONE, 29.0))
    assert done.split() == ["29.0", "task", "t3", "done"]
    (other,) = line.publish(capsys, task(1, TaskStatus.RUNNING, 30.0, id="t4"))
    assert "task t4 running" in other


def test_console_says_why_a_long_silence_was_silent(line: Line, capsys: pytest.CaptureFixture[str]) -> None:
    def silent(at: float, seconds: float, waiting_on: str = "caller") -> ev.DeadAir:
        return ev.DeadAir(seconds=seconds, waiting_on=waiting_on, explained=False, at=at)
    call = ToolCall("c1", "refund_policy", {}, "read", "t3", 1, None, 0, "agent", "key")
    assert line.publish(capsys, silent(3.9, 3.9)) == []                      # under 4 s there is no line
    (quiet,) = line.publish(capsys, silent(9.0, 4.5))
    assert quiet.split() == ["09.0", "silence", "4.5", "s,", "waiting", "on", "caller"]
    line.publish(capsys, task(1, TaskStatus.RUNNING, 10.0), ev.ToolRequested(call=call, at=11.0),
                 ev.ToolFinished(call_id="c1", name="refund_policy", ok=True, ms=5000.0, replayed=False, at=16.0))
    # the tool ended a second before the voice spoke: the engine no longer sees it, the console remembers
    (tool,) = line.publish(capsys, silent(17.0, 6.0))
    assert tool.strip().endswith("silence  6.0 s, waiting on refund_policy")
    (agent,) = line.publish(capsys, silent(27.0, 5.0))                       # the task is still open, and no tool runs
    assert agent.strip().endswith("silence  5.0 s, waiting on agent")
    line.publish(capsys, task(1, TaskStatus.DONE, 28.0))
    (later,) = line.publish(capsys, silent(40.0, 6.0, "voice"))              # nothing was open: what the engine says
    assert later.strip().endswith("silence  6.0 s, waiting on voice")


def test_console_prints_the_fix_of_a_problem(line: Line, capsys: pytest.CaptureFixture[str]) -> None:
    lost = error("E303")
    shown = line.publish(capsys, ev.Problem(code=lost.code, message=lost.message, fatal=True, at=61.0))
    assert "problem  ! EASYV2V_E303" in shown[0] and shown[-1].strip() == f"Fix: {lost.fix}"
    for code in ("EASYV2V_E999", "handler_failed", ""):                      # not ours: a line, no fix, and no failure
        shown = line.publish(capsys, ev.Problem(code=code, message="it broke", fatal=False, at=62.0))
        assert len(shown) == 1 and shown[0].endswith(f"problem  ! {code}: it broke")


def test_summary_counts_in_the_singular(capsys: pytest.CaptureFixture[str]) -> None:
    with rehearse(VoiceApp(PERSONA, model=StubModel(), journal=False)) as call:
        call.run_until_quiet()
        report = call.report
    assert "0 steers superseded, 0 cut-ins, first word p50 unknown, answers p50 unknown" in app_module._summary(report)
    one = replace(report, steers={"superseded": 1}, latency=replace(report.latency, cut_ins=1))
    assert "1 steer superseded, 1 cut-in, first word" in app_module._summary(one)


def test_a_call_that_ends_with_an_unknown_code_does_not_fail(sessions: list[FakeSession], monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture) -> None:
    async def ended(self: FakeSession) -> Any:
        return SimpleNamespace(reason="EASYV2V_E999")                        # an adapter of the app's own made it up
    monkeypatch.setattr(FakeSession, "wait_closed", ended)
    serving(monkeypatch, FakeTransport(), FakeTransport())
    VoiceApp(PERSONA, model=StubModel()).run("browser")
    assert caplog.text.count("EASYV2V_E999") == 2                            # both calls were served
