"""The support kit against the Protocols it stands in for. The typed assignments are checked by mypy."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping
from typing import Any, cast

import pytest

from easyv2v import text, view
from easyv2v.brains.protocol import BrainContext, Question, ToolGateway
from easyv2v.errors import EasyV2VError
from easyv2v.events import AssistantStarted, CallerStarted
from easyv2v.models import protocol as p
from easyv2v.models.socket import Connector, JsonSocket, SocketClosed
from easyv2v.playback.player import Player
from easyv2v.session.ports import Input, Runtime, TimerFired
from easyv2v.session.session import Session
from easyv2v.steering.directives import Guide, Note, Say, Silence, Tell
from easyv2v.steering.receipts import Receipt, ReceiptState
from easyv2v.testing import vox
from easyv2v.tools import Allow, Deny, Replayed, ToolRefused
from easyv2v.transports.protocol import CallerAudio, Played, Transport, TransportClosed
from easyv2v.types import Floor
from easyv2v.view import CallHandle
from probes.api import ProbeContext
from tests.contract.base import BrainContract, TransportContract, VoiceModelContract
from tests.fakes.memory_socket import MemoryConnector, MemorySocket, socket_pair
from tests.support import (
    ALL_ROW_NAMES,
    FakeBrainContext,
    FakePlayer,
    FakeProbeContext,
    FakeRuntime,
    FakeToolGateway,
    FakeTransport,
    StubLink,
    StubModel,
    all_rows,
    assistant,
    caller,
    make_action,
    make_brain_task,
    make_clip,
    make_floor,
    make_row,
    make_setup,
    make_task,
    make_tool,
    make_tool_call,
    make_view,
)
from tests.support.build import PCM24


def ignore_wire(direction: str, frame: Mapping[str, Any]) -> None:
    """A WireTap."""


def _same_shape(protocol: type, fake: type) -> list[str]:
    """Members of the Protocol that the fake lacks, or has as another kind of thing."""
    wrong = []
    for name, wanted in vars(protocol).items():
        if name.startswith("_") or not (inspect.isfunction(wanted) or isinstance(wanted, property)):
            continue
        found = inspect.getattr_static(fake, name, None)
        if isinstance(wanted, property):
            fine = found is None or isinstance(found, property)     # an instance attribute; mypy checks its type
        else:
            fine = inspect.isfunction(found) and list(inspect.signature(found).parameters) == list(
                inspect.signature(wanted).parameters)
            fine = fine and (inspect.iscoroutinefunction(found) == inspect.iscoroutinefunction(wanted))
        if not fine:
            wrong.append(f"{fake.__name__}.{name}")
    return wrong


async def test_support_kit_fakes_satisfy_protocols() -> None:
    fakes = ((Runtime, FakeRuntime), (p.VoiceModel, StubModel), (p.ModelLink, StubLink), (Transport, FakeTransport),
             (BrainContext, FakeBrainContext), (ToolGateway, FakeToolGateway), (ProbeContext, FakeProbeContext),
             (JsonSocket, MemorySocket), (Player, FakePlayer))
    assert [problem for protocol, fake in fakes for problem in _same_shape(cast(type, protocol), cast(type, fake))
            if not problem.endswith("MemorySocket.close")] == []        # it takes one more argument, with a default

    runtime: Runtime = FakeRuntime()
    model: p.VoiceModel = StubModel()
    transport: Transport = FakeTransport()
    context: BrainContext = FakeBrainContext(replies=["yes"])
    probe: ProbeContext = FakeProbeContext(spoken=[True], make_session=lambda **options: cast(Session, options))

    assert runtime.new_id("r") == "r1" and runtime.on_loop and not runtime.has_speaker
    assert runtime.submit(p.AppendRule("op_1", "x")) and runtime.floor().floor is Floor.QUIET
    handle: CallHandle = runtime.call_handle(make_tool_call())
    assert handle.session_id == "s1" and handle.tool_call is not None
    link: p.ModelLink = await model.connect(make_setup(), tap=ignore_wire, conn=1)
    link.submit(p.AppendFact("op_2", "y"))
    await link.close()
    assert [event async for event in link.events()] == [p.Disconnected("closed", "closed by us", "never", True)]
    await transport.open(PCM24, PCM24)
    assert transport.write(b"\0\0" * 10) == 10 and transport.clear().epoch == 0
    assert (await context.ask(Question("Shall I?"))).approved
    session = await probe.session(model="x")
    assert probe.spoken_within(session, 1.0) and vox.decode(await probe.caller_audio("hello you"), PCM24) == "hello you"
    probe.log("done")


# ---- FakeRuntime -------------------------------------------------------------------------------------------

def test_runtime_timers_fire_in_order_with_new_tokens() -> None:
    def handle(item: Input) -> None:
        if isinstance(item, TimerFired) and item.name == "a":
            runtime.arm("late", 1.0)

    runtime = FakeRuntime(now=10.0, on_input=handle)
    runtime.arm("b", 2.0)
    runtime.arm("a", 5.0)
    runtime.arm("a", 1.0)                                   # re-armed: only the new one fires
    runtime.arm("never", 1.0)
    runtime.disarm("never")
    fired = [item for item in runtime.advance(3.0) if isinstance(item, TimerFired)]
    assert [(item.name, item.at) for item in fired] == [("a", 11.0), ("b", 12.0), ("late", 12.0)]
    assert fired[0].token == 3 and runtime.now == 13.0 and not runtime.timers


def test_runtime_records_in_one_order() -> None:
    runtime = FakeRuntime()
    player = FakePlayer(log=runtime.log)
    player.cut("silence:r1", runtime.now)
    runtime.submit(p.AppendRule("op_1", "stop"))
    runtime.emit(CallerStarted())
    runtime.journal("cut", {"ms": 3}, cause="r1")
    assert [kind for kind, _ in runtime.log] == ["player.cut", "submit", "emit", "journal"]
    assert runtime.emitted(CallerStarted) == [CallerStarted()] and runtime.emitted(AssistantStarted) == []
    assert runtime.journaled("cut") == [{"ms": 3}] and runtime.records[0][2] == "r1"
    runtime.link_up = False
    assert not runtime.submit(p.AppendRule("op_2", "x")) and len(runtime.ops) == 1 and len(runtime.unsent) == 1


async def test_runtime_owns_its_tasks() -> None:
    runtime = FakeRuntime()

    async def fails() -> None:
        raise ValueError("contained")

    runtime.spawn("bad", fails())
    runtime.spawn("stuck", asyncio.sleep(3_600))
    runtime.cancel("stuck")
    await runtime.settle()
    assert isinstance(runtime.failures["bad"], ValueError) and "stuck" not in runtime.failures


async def test_runtime_speaks_only_with_a_speaker() -> None:
    with pytest.raises(EasyV2VError) as raised:
        await FakeRuntime().speak("Hello.")
    assert raised.value.code == "EASYV2V_E404"

    async def speaker(words: str) -> Any:
        return make_clip(words)

    runtime = FakeRuntime(speaker=speaker)
    assert runtime.has_speaker and (await runtime.speak("Hello.")).text == "Hello."


async def test_receipts_are_moved_by_hand() -> None:
    runtime = FakeRuntime()
    receipt = runtime.issue(Tell("The slot opened.", key="slot"))
    settled: list[Receipt] = []
    receipt.on_settled(settled.append)
    waiting = asyncio.ensure_future(_wait(receipt))
    await asyncio.sleep(0)
    assert receipt.state is ReceiptState.HELD and receipt.waiting_for and not receipt.settled and not receipt.proven
    receipt.move(ReceiptState.SENT)
    await asyncio.sleep(0)
    assert not waiting.done()
    receipt.move(ReceiptState.OBSERVED, "heard")
    assert await waiting is receipt and settled == [receipt] and receipt.proven
    assert receipt.record().verb == "tell" and receipt.record().text == "The slot opened."
    with pytest.raises(AssertionError):
        receipt.move(ReceiptState.FAILED)
    lost = runtime.issue(Note("x")).move(ReceiptState.LOST)
    assert lost.unknown
    with pytest.raises(EasyV2VError) as raised:
        lost.raise_if_failed()
    assert raised.value.code == "EASYV2V_E409"
    held = runtime.issue(Guide("y"))
    assert held.withdraw() and held.state is ReceiptState.CANCELLED


async def _wait(receipt: Receipt) -> Receipt:
    return await receipt


def test_steering_issues_what_the_verbs_say() -> None:
    runtime = FakeRuntime()
    clip = make_clip()
    runtime.steer.note("premium", key="tier")
    runtime.steer.tell("The slot opened.")
    runtime.steer.say(clip, interruptible=False)
    runtime.steer.silence("wrong topic")
    assert [receipt.directive for receipt in runtime.issued] == [
        Note("premium", key="tier"), Tell("The slot opened."), Say(clip, interruptible=False), Silence("wrong topic")]
    with pytest.raises(EasyV2VError) as raised:
        runtime.steer.say("exact words, but no speaker")
    assert raised.value.code == "EASYV2V_E404"


def test_call_handle_moves_stages_and_facts() -> None:
    runtime = FakeRuntime()
    runtime.set_view(make_view(caller("hi"), stage="verify", stage_revision=1))
    runtime.refuse_stages.add("pay")
    handle = runtime.call_handle()
    handle.facts["verified"] = True
    handle.facts.set("tier", "gold", share=True)
    assert handle.view.facts == {"verified": True, "tier": "gold"} and handle.facts.shared == {"tier"}
    assert not handle.go_to_stage("pay").moved and handle.view.stage == "verify"
    assert handle.go_to_stage("schedule").moved and (handle.view.stage, handle.view.stage_revision) == ("schedule", 2)
    handle.end_call(reason="done")
    assert runtime.stage_moves == [("schedule", "")] and runtime.ended_calls == [(None, "done")]


# ---- FakeTransport, FakePlayer -----------------------------------------------------------------------------

async def test_transport_playhead_and_epochs() -> None:
    transport = FakeTransport()
    pcm = vox.encode("one two three four", PCM24)            # 300 ms a word, 7,200 samples
    assert transport.write(pcm, mark="end") == 4 * 7_200
    assert transport.playhead().cursor == 0
    head = transport.play(600)
    assert (head.cursor, head.epoch, head.confirmed) == (2 * 7_200, 0, True)
    assert transport.play_to(100).cursor == 2 * 7_200       # never backwards
    final = transport.clear()
    assert (final.cursor, final.epoch) == (2 * 7_200, 0)
    assert transport.write(vox.encode("five", PCM24)) == 7_200          # cursor 0 of the next epoch
    assert transport.play(10_000).cursor == 7_200           # never past what was written
    assert transport.report_late(3 * 7_200).epoch == 0      # the ended epoch had played a word more
    assert transport.ground_truth() == "one two three five"
    transport.hear(b"\0\0")
    transport.hang_up()
    events = [event async for event in transport.events()]
    played = [event.head for event in events if isinstance(event, Played)]
    assert [(at.epoch, at.cursor) for at in played] == [(0, 14_400), (0, 14_400), (1, 7_200), (0, 21_600)]
    assert isinstance(events[-2], CallerAudio) and events[-1] == TransportClosed("caller_left")


def test_player_gate_and_calls() -> None:
    player = FakePlayer()
    player.segment_now, player.speaking_now, player.audible_now = 3, True, True
    claim, cut = player.close("barge_in", 1.0, ttl_s=8.0)
    assert cut.segment == 3 and player.gate.state() == "closed" and not player.audible
    clip = player.play_clip(make_clip(), "say:r1", 1.0)
    assert player.gate.state() == "exclusive" and player.gate.admits(0, "say:r1") and not player.gate.admits(4)
    player.release(clip)
    player.release(claim)
    assert player.gate.admits(4) and not player.gate.admits(3)
    player.duck("barge_in", 1.0)
    assert player.gate.gain_db() == -15.0 and player.gate.state() == "open"
    player.arm_hold("stage")
    assert player.hold_armed and player.called("arm_hold") == [("stage",)]


# ---- StubModel ---------------------------------------------------------------------------------------------

async def test_stub_model_is_fed_by_hand() -> None:
    model = StubModel("gemini/gemini-live-1")
    assert model.row(thinking_level="low").capabilities.blocking_tools is False
    link = await model.connect(make_setup(model="gemini-live-1"), tap=ignore_wire, conn=2)
    assert model.link is link and link.conn == 2
    link.auto_ack, link.refuses = True, (p.AppendRule,)
    link.submit(p.RequestSpeech("op_1", "hello"))
    with pytest.raises(EasyV2VError) as raised:
        link.submit(p.AppendRule("op_2", "x"))
    assert raised.value.code == "EASYV2V_E402"
    link.say("we open at nine")
    link.drop("gone", last_op_id="op_1")
    with pytest.raises(AssertionError):
        link.feed(p.ModelIdle(True))
    link.submit(p.RequestSpeech("op_3", "written to a dead link"))      # recorded, and never acknowledged
    assert link.ops[-1].op_id == "op_3"
    events = [event async for event in link.events()]
    assert events[0] == p.OpAcked("op_1") and isinstance(events[-1], p.Disconnected)
    assert events[-1].resumable                             # only an adapter that must not reuse its handle says False
    audio = b"".join(event.pcm for event in events if isinstance(event, p.AudioOut))
    assert vox.decode(audio, PCM24) == "we open at nine"
    model.fail_connect.append(OSError("refused"))
    with pytest.raises(OSError, match="refused"):
        await model.connect(make_setup(), tap=ignore_wire, conn=3)


# ---- FakeBrainContext --------------------------------------------------------------------------------------

async def test_gateway_rulings_and_log() -> None:
    async def book(day: str) -> str:
        return f"booked {day}"

    gateway = FakeToolGateway(rulings={"book": [Deny("not yet"), Replayed("booked Monday"), Allow({"day": "Friday"})]},
                              not_now={"refund": "wrong stage"}, tools=[make_tool("book", book)])
    with pytest.raises(ToolRefused, match="not yet"):
        await gateway.call("book", day="Monday")
    assert await gateway.call("book", day="Monday") == "booked Monday"
    assert await gateway.call(book, day="Monday") == "booked Friday"                # the ruling rewrote the arguments
    assert gateway.allowed_now("refund") == Deny("wrong stage") and gateway.allowed_now("book") is None
    assert gateway.log[:3] == [("admit", "book")] * 3 and gateway.outcomes == {"direct3": (True, "booked Friday")}
    with pytest.raises(AssertionError, match="skipped the gate"):
        await gateway.run("unknown", lambda: book("x"))


async def test_gateway_shields_writes_and_not_reads() -> None:
    gateway = FakeToolGateway(effects={"look": "read"})
    release = asyncio.Event()

    async def body() -> str:
        await release.wait()
        return "done"

    for name in ("look", "write"):
        assert isinstance(await gateway.admit(name, {}, name), Allow)
        run = asyncio.ensure_future(gateway.run(name, body))
        await asyncio.sleep(0.001)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
    release.set()
    await gateway.drain()
    assert gateway.outcomes == {"write": (True, "done")}
    assert ("cancelled", "look") in gateway.log


async def test_context_times_out_without_replies() -> None:
    context = FakeBrainContext(replies=["on Friday"], deps="db")
    assert (await context.ask(Question("When?", kind="open"))).text == "on Friday"
    late = await context.ask(Question("Sure?"), tool="book", arguments={"day": "Friday"}, call_id="c1")
    assert late.kind == "timeout" and not late.approved
    assert context.asked[1][1:] == ("book", {"day": "Friday"}, "c1")
    context.progress("looking")
    assert context.progress_texts == ["looking"] and context.call.deps == context.deps == "db"


# ---- builders and stand-ins --------------------------------------------------------------------------------

def test_builders_make_valid_objects() -> None:
    assert set(all_rows()) == set(ALL_ROW_NAMES)
    row = make_row("gemini/gemini-live-1", capabilities={"text_order": "ordered"}, reply_grace_s=0.1)
    assert row.capabilities.text_order == "ordered" and row.behaviour.reply_grace_s.value == 0.1
    for floor in Floor:
        assert make_floor(floor).floor is floor
    assert make_floor(Floor.VOICE).voice_audible and make_floor(Floor.CALLER).caller_talking
    assert make_floor(Floor.VOICE).voice_heard_at is None and make_floor(voice_heard_at=2.5).voice_heard_at == 2.5
    assert make_action("x").arguments == {} and make_brain_task().addendum == ""
    now = make_view(caller("two slots?", 1.0), assistant("Yes, nine", 2.0, unheard="or ten"), tools_done=frozenset({"book"}))
    assert now.revision == 1 and now.last_caller == "two slots?" and now.last_assistant == "Yes, nine" and now.did("book")
    assert now.transcript(1) == "Assistant: Yes, nine [not heard: or ten]"
    assert make_task("t2").id == make_brain_task(id="t2").id == "t2" and make_action("x").tool == "x"


def test_simple_text_stands_in(simple_text: None) -> None:
    assert text.normalise("Hello, World!") == "hello world"
    assert text.number_words_to_digits("forty two and nine") == "42 and 9"
    assert text.wer("one two three", "one two") == pytest.approx(1 / 3)
    assert text.trailing_question("Fine. Which card?") == "Which card?"
    assert text.stop_phrase("Stop!") == "only" and text.stop_phrase("wait, not that") == "begins"
    assert text.yes_no("yes please") == "yes" and text.yes_no("yes but later") == "unclear"


def test_current_call_stands_in(simple_calls: None) -> None:
    with pytest.raises(EasyV2VError) as raised:
        view.current_call()
    assert raised.value.code == "EASYV2V_E113"
    handle = FakeRuntime().call_handle()
    token = view.bind_call(handle)
    assert view.current_call() is handle
    view.unbind_call(token)
    with pytest.raises(EasyV2VError):
        view.current_call()


# ---- the in-memory socket ----------------------------------------------------------------------------------

async def test_memory_sockets_deliver_then_close() -> None:
    client, server = socket_pair()
    await client.send({"type": "a"})
    await client.send({"type": "b"})
    await client.close(1000)
    assert [await server.recv(), await server.recv()] == [{"type": "a"}, {"type": "b"}]
    for _ in range(2):
        with pytest.raises(SocketClosed) as closed:
            await server.recv()
        assert closed.value.code == 1000
    with pytest.raises(SocketClosed):
        await server.send({"type": "c"})
    with pytest.raises(TypeError):
        await socket_pair()[0].send({"not": object()})


async def test_memory_socket_can_stall() -> None:
    client, server = socket_pair()
    client.stall()
    sending = asyncio.ensure_future(client.send({"n": 1}))
    await asyncio.sleep(0)
    assert not sending.done()
    client.unstall()
    await sending
    assert await server.recv() == {"n": 1}


async def test_memory_connector_runs_a_server_per_connection() -> None:
    async def serve(sock: MemorySocket) -> None:
        while True:
            await sock.send({"echo": dict(await sock.recv())})

    connector = MemoryConnector(serve, refuse=[OSError("refused")])
    seam: Connector = connector
    with pytest.raises(OSError, match="refused"):
        await seam("wss://x", {})
    socket = await seam("wss://x", {"Authorization": "test"})
    await socket.send({"n": 1})
    assert await socket.recv() == {"echo": {"n": 1}}
    assert connector.calls[1] == ("wss://x", {"Authorization": "test"})
    await connector.aclose()

    async def broken(sock: MemorySocket) -> None:
        raise ValueError("bug in the fake")

    failing = MemoryConnector(broken)
    client = await failing("wss://x", {})
    with pytest.raises(SocketClosed):
        await client.recv()
    with pytest.raises(ValueError, match="bug in the fake"):
        await failing.aclose()


# ---- the contract bases ------------------------------------------------------------------------------------

async def test_contract_hooks_must_be_implemented() -> None:
    with pytest.raises(NotImplementedError):
        await VoiceModelContract().make("openai/gpt-live-1.2")
    with pytest.raises(NotImplementedError):
        await TransportContract().make()
    with pytest.raises(NotImplementedError):
        BrainContract().make_brain([])
