"""What the other packages need on the bare skeleton: stand-ins for each other's helpers, doubles, and data that works."""

from __future__ import annotations

import asyncio
import sys
import types
from typing import Any

import pytest

from easyv2v._clock import IdSource
from easyv2v.audio.formats import AudioFormat
from easyv2v.brains.protocol import Answer, BrainInfo, ToolControl, adapt_agent
from easyv2v.errors import EasyV2VError
from easyv2v.models import protocol as p
from easyv2v.models.socket import open_websocket
from easyv2v.profiles import BALANCED
from easyv2v.session.ports import Parts
from easyv2v.steering.delivery import Delivery, Pending
from easyv2v.steering.directives import Kind, Note, Tell
from easyv2v.steering.floor import FloorTracker
from easyv2v.steering.planner import Situation
from easyv2v.steering.receipts import Plan, Route
from easyv2v.steering.stages import StageMachine
from easyv2v.testing import vox
from easyv2v.testing.script import Reaction, Rule, Trigger
from easyv2v.transports.server import serve
from easyv2v.types import Floor, LatencyClass, LatencyCost, Strength
from tests.support import (
    FakePlayer,
    FakeRuntime,
    assistant,
    make_brain_task,
    make_row,
    make_view,
    simple_audio,
    simple_parts,
)
from tests.support.double import calls_to, double, make_parts, script
from tests.support.stand_in import fill, is_stub

PCM24 = AudioFormat("pcm16", 24_000)


def test_rule_is_plain_data_on_the_skeleton() -> None:
    rule = Rule(Trigger("caller", "book"), (Reaction("hand_off", "Let me check that.", 400),))
    assert (rule.trigger.kind, rule.trigger.contains, rule.repeat) == ("caller", "book", False)
    assert rule.reactions == (Reaction("hand_off", "Let me check that.", 400),)
    assert Rule(Trigger("start"), repeat=True).reactions == ()


async def test_cross_package_entry_points_exist_and_name_their_owner() -> None:
    with pytest.raises(NotImplementedError, match="WP0b"):
        await open_websocket("wss://example.invalid", {})
    with pytest.raises(NotImplementedError, match="WP1"):
        await serve("browser", lambda transport: asyncio.sleep(0))


def test_fill_replaces_only_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("easyv2v.zz_probe")

    def stub() -> str:
        raise NotImplementedError("WP7")

    def real() -> str:
        return "real"

    module.stub, module.real = stub, real                  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert is_stub(stub) and not is_stub(real)
    assert fill(monkeypatch, module.__name__, "stub", lambda: "stand-in")
    assert not fill(monkeypatch, module.__name__, "real", lambda: "stand-in")
    assert (module.stub(), module.real()) == ("stand-in", "real")


def test_wrapper_stand_ins_show_their_arguments(stand_ins: None) -> None:
    from easyv2v.prompts import text as wrap
    envelope = wrap.answer_envelope("t1", Answer("Friday at 3 is free.", next="ask which card"), max_tokens=400)
    assert "t1" in envelope and "Friday at 3 is free." in envelope and "ask which card" in envelope
    assert "7f3a" in wrap.note("7f3a", ["tier=premium"]) and "tier=premium" in wrap.note("7f3a", ["tier=premium"])
    assert wrap.tell_speech(None, "say hi") == "say hi"
    assert wrap.receipt_object("working")["status"] == "working"
    assert "book a table" in make_brain_task().render()


def test_planner_stand_in_lowers_one_bare_op_per_route() -> None:
    plan = Plan(Route.FACT, Strength.ADVISORY, LatencyCost(LatencyClass.NEXT_UTTERANCE))
    batch = [Pending("r1", Note("a"), plan, Kind.NOTE, 0.0, 0), Pending("r2", Note("b"), plan, Kind.NOTE, 0.0, 0)]
    situation = Situation(1.0, 1, "7f3a", None, 0, "You are a receptionist.", ())
    ids = IdSource("s1")
    assert simple_parts.lower(batch, plan, make_row(), situation, ids) == (p.AppendFact("op_1", "a\nb"),)
    answer = Pending("r3", Tell("done", work_id="w1"), plan, Kind.TELL, 0.0, 0)
    bound = Plan(Route.WORK_ANSWER, Strength.NATIVE, LatencyCost(LatencyClass.BRAIN))
    assert simple_parts.lower([answer], bound, make_row(), situation, ids) == (p.AnswerWork("op_2", "w1", "done"),)
    assert simple_parts.plan(Note("a"), make_row(), BALANCED, None).route is Route.FACT   # type: ignore[arg-type]


def test_agent_stand_in_takes_a_brain_and_refuses_the_rest(simple_agents: None) -> None:
    class Brain:
        info = BrainInfo(name="fake", tools=ToolControl.INTERCEPT, memory="none")
        async def open(self, conversation_id: str) -> Any: ...

    brain = Brain()
    assert adapt_agent(brain) is brain
    with pytest.raises(EasyV2VError, match="E104"):
        adapt_agent(object())


async def test_tool_stand_ins(simple_tools: None) -> None:
    from easyv2v.tools import ToolSpec, tool, tool_spec

    @tool(effect="read", when="the caller asks for a date")
    def find_slots(day: str) -> list[str]:
        """Find free slots."""
        return [day]

    spec = tool_spec(find_slots)
    assert isinstance(spec, ToolSpec) and spec.name == "find_slots" and spec.rule.effect == "read"
    assert spec.decl().name == "find_slots" and find_slots("Friday") == ["Friday"]
    assert await spec.run(day="Friday") == ["Friday"]


def test_audio_stand_ins() -> None:
    speech = vox.encode("hello there", PCM24)
    assert simple_audio.rms(speech, PCM24) > 0.01 > simple_audio.rms(simple_audio.silence(PCM24, 20), PCM24)
    assert len(simple_audio.silence(AudioFormat("mulaw", 8_000), 20)) == 160
    down = simple_audio.Resampler(PCM24, AudioFormat("pcm16", 16_000))
    assert len(down.feed(speech[:960]) + down.feed(speech[960:1920])) == 1280
    assert simple_audio.Resampler(PCM24, PCM24).feed(speech) == speech
    quiet = simple_audio.apply_gain(speech[:960], PCM24, -15.0, -15.0)
    assert simple_audio.rms(quiet, PCM24) < simple_audio.rms(speech[:960], PCM24)
    assert vox.decode(simple_audio.apply_gain(speech, PCM24, -15.0, -15.0), PCM24) == "hello there"
    vad = simple_audio.EnergyVad(PCM24)
    edges = [vad.feed(speech[at:at + 960]) for at in range(0, 960 * 5, 960)]
    assert edges == [None, None, True, None, None] and vad.last_voiced_frame == 4


def test_view_stand_ins(simple_calls: None) -> None:
    from easyv2v.view import ConversationView, Facts
    changed: list[tuple[str, ...]] = []
    facts = Facts({"tier": "gold"}, on_change=changed.append)
    facts["plan"] = "premium"
    assert changed == [("plan",)] and dict(facts) == {"tier": "gold", "plan": "premium"}
    made = make_view(assistant("Friday is free."))
    plain = ConversationView(**{name: getattr(made, name) for name in ConversationView.__dataclass_fields__})
    assert plain.last_assistant == "Friday is free." and "Assistant: Friday is free." in plain.transcript()


async def test_double_records_and_answers() -> None:
    log: list[tuple[str, Any]] = []
    stages = double(StageMachine, log, allows="book_slot is not available in stage 'verify'.", revision=3)
    assert stages.allows("book_slot") == "book_slot is not available in stage 'verify'." and stages.revision == 3
    assert stages.current is None and stages.evaluate(make_view()) is None
    script(stages, allows=lambda tool, any_stage=False: None if any_stage else "closed")
    assert stages.allows("x", any_stage=True) is None and stages.allows("x") == "closed"
    assert calls_to(stages, "allows") == [("book_slot",), ("x", {"any_stage": True}), ("x",)]
    delivery = double(Delivery, log)
    assert delivery.due(FakeRuntime().floor(), 1.0) == () and delivery.withdraw("r1") is False
    assert [name for name, _ in log][-2:] == ["Delivery.due", "Delivery.withdraw"]
    from easyv2v.bridge.bridge import Bridge
    bridge = double(Bridge, log)
    await bridge.warm("c1")
    assert bridge.stop("caller asked", 2.0) is False and log[-2] == ("Bridge.warm", ("c1",))
    with pytest.raises(AttributeError):
        double(FloorTracker, no_such_method=1)
    from easyv2v.journal.writer import Journal
    journal = double(Journal, log, degraded=True)
    assert journal.degraded is True and journal.write("call.started", {}) == 0


def test_make_parts_gives_a_core_every_component() -> None:
    runtime = FakeRuntime()
    parts = make_parts(runtime)
    assert isinstance(parts, Parts) and isinstance(parts.player, FakePlayer) and parts.steering is runtime.steer
    runtime.set_floor(Floor.CALLER)
    assert parts.floor.state(runtime.now).floor is Floor.CALLER
    parts.floor.caller_voice(True, 1.0, newest_segment=2)
    parts.player.arm_hold("monitor:m")
    parts.gateway.on_floor(runtime.floor(), 1.0)
    assert [name for name, _ in runtime.log] == [
        "FloorTracker.state", "FloorTracker.caller_voice", "player.arm_hold", "Gateway.on_floor"]
    own = double(Delivery, runtime.log)
    assert make_parts(runtime, delivery=own).delivery is own


def test_fake_ledger_answers_what_the_test_set() -> None:
    player = FakePlayer()
    player.ledger.played_times[(2, 0)] = 12.5
    player.ledger.clips_heard["disclosure"] = 0.4
    player.ledger.spoken = (assistant("Hello."),)
    assert player.ledger.played_at(2, 0) == 12.5 and player.ledger.played_at(2, 1) is None
    assert player.ledger.clip_heard("disclosure") == 0.4 and not player.ledger.clip_confirmed("disclosure")
    assert player.ledger.turns()[0].text == "Hello." and player.ledger.heard().text == ""
