"""Session: validation, assembly, stage steps, events and the public verbs."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any

import pytest

from easyv2v.audio.formats import AudioFormat, Clip
from easyv2v.brains.plain import tool_loop
from easyv2v.brains.protocol import Answer, BrainContext, BrainEvent, BrainInfo, BrainTask, ToolControl
from easyv2v.bridge.gateway import Gateway
from easyv2v.errors import EasyV2VError
from easyv2v.events import (
    AssistantSaid,
    AssistantStarted,
    CallerSaid,
    CallerStopped,
    ClaimUnbacked,
    ConsumerLagged,
    DeadAir,
    Event,
    FactsChanged,
    HoldChanged,
    MonitorTripped,
    Problem,
    PromiseUnbacked,
    ReplyTimed,
    SessionEnded,
    SessionStarted,
    StageChanged,
    StageRefused,
    StopPhrase,
)
from easyv2v.models import protocol as p, table as resolution
from easyv2v.oversight import Block, Monitor, Speech
from easyv2v.profiles import FAST, BridgePolicy, IdlePolicy
from easyv2v.session import session as session_module
from easyv2v.session.ports import Parts
from easyv2v.session.session import Session
from easyv2v.steering.directives import Directive, Guide, Note, Retraction, Say, Tell, mentions
from easyv2v.steering.receipts import Receipt, ReceiptState
from easyv2v.steering.stages import Exit, Stage
from easyv2v.tools import Allow, Deny, ToolRule, ToolSpec, tool
from easyv2v.transports.memory import MemoryTransport
from easyv2v.types import TaskStatus
from easyv2v.view import ConversationView
from tests.session.kit import calling, codes, make_call, speaker
from tests.support import calls_to, double, make_clip

pytestmark = pytest.mark.virtual_time

MULAW8 = AudioFormat("mulaw", 8_000)
BIDI, DUPLEX = "gemini/gemini-live-1", "gemini/gemini-live-duplex-1"


class Agent:
    """A Brain that answers at once, or when `wait` is set."""
    def __init__(self, *, tools: ToolControl = ToolControl.INTERCEPT, known: tuple[tuple[str, str], ...] | None = None) -> None:
        self.info = BrainInfo(name="desk", tools=tools, memory="thread", tool_list=known)
        self.wait: asyncio.Event | None = None
        self.tasks: list[BrainTask] = []
        self.warmed: list[str] = []

    async def open(self, conversation_id: str) -> Agent:
        self.warmed.append(conversation_id)
        return self

    async def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
        self.tasks.append(task)
        if self.wait is not None:
            await self.wait.wait()
        yield Answer("Friday at three is free")

    async def steer(self, task: BrainTask) -> bool: return False
    async def aclose(self) -> None: ...


@tool(effect="read", when="the caller asks for a time")
async def find_slot(day: str) -> str:
    """Look up free times."""
    return "three"


@tool(effect="write")
async def book_slot(day: str) -> str:
    """Book a time."""
    return "booked"


async def test_session_calls_resolve_and_builds_parts_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[str] = []
    for name in ("Player", "FloorTracker", "Delivery", "ReceiptBook", "Verifier", "DirectiveStore", "Steering", "StageMachine",
                 "TaskLedger", "Approvals", "Gateway", "Results", "RequestBuilder", "Bridge", "Recovery", "Oversight"):
        real = getattr(session_module, name)

        def make(*args: Any, _name: str = name, _real: Any = real, **kwargs: Any) -> Any:
            built.append(_name)
            return _real(*args, **kwargs)
        monkeypatch.setattr(session_module, name, make)
    resolved: list[dict[str, Any]] = []
    real_resolve = resolution.resolve

    def resolve(model: Any, **options: Any) -> Any:
        assert not built                                               # before anything is made
        resolved.append(options)
        return real_resolve(model, **options)
    monkeypatch.setattr(session_module, "resolve", resolve)
    call = make_call(profile="fast", patience="patient", behaviour={"barge_confirm_ms": 500})
    assert built == ["Player", "FloorTracker", "Delivery", "ReceiptBook", "Verifier", "DirectiveStore", "Steering",
                     "StageMachine", "TaskLedger", "Approvals", "Gateway", "Results", "RequestBuilder", "Bridge", "Recovery",
                     "Oversight"]
    assert resolved == [{"profile": FAST, "patience": "patient", "overrides": {"barge_confirm_ms": 500},
                         "transport": call.transport.info}]
    assert call.row.behaviour.barge_confirm_ms.value == 500
    assert len(call.model.checked) == 1 and not call.model.links        # the setup was checked; nothing was opened
    assert not call.transport.opened.is_set()


async def test_parts_hook_replaces_a_component() -> None:
    log: list[tuple[str, Any]] = []

    class WithFakeGateway(Session):
        def _parts(self, parts: Parts) -> Parts:
            parts.gateway = double(Gateway, log)
            return parts
    async with calling(cls=WithFakeGateway) as call:
        await asyncio.sleep(0.1)
        assert calls_to(call.core.parts.gateway, "on_floor")


async def test_on_commit_performs_stage_steps_2_to_6() -> None:
    hold = Monitor(lambda speech: None, name="prices", mode="hold", stages=("schedule",), arm_if=lambda view: True)
    stages = [Stage("verify", "Ask for the name.", exits=["schedule"]),
              Stage("schedule", "Offer the free times.", exits=["verify"], enter=[Note("open until five", key="hours")])]
    async with calling(stages=stages, monitors=[hold]) as call:
        steer, parts = call.session.steer, call.core.parts
        call.voice.say("could you tell me your name please and also when you were born")
        await asyncio.sleep(0.5)
        sent = steer.guide("Speak slowly.", key="pace")                 # reaches the model
        await call.until(lambda: sent.state is not ReceiptState.HELD)
        await asyncio.sleep(0.1)
        assert sent.state in (ReceiptState.ACKED, ReceiptState.DELIVERED)
        await call.until(lambda: not parts.player.audible)
        call.caller.starts()
        await asyncio.sleep(0.1)
        held = steer.guide("Ask for the middle name.", key="middle")     # waits while the caller talks
        assert held.waiting_for
        order: list[str] = []
        issue = parts.steering.issue

        def noted(directive: Directive) -> Receipt:
            order.append(type(directive).__name__)
            return issue(directive)
        parts.steering.issue = noted                                     # type: ignore[method-assign]
        decision = call.session.stages.go("schedule", reason="known")
        assert decision.moved and decision.revision == 2 and parts.stages.allows("anything") is not None
        assert held.state is ReceiptState.SUPERSEDED                     # step 2: what was held ends ...
        assert order == ["Retraction", "StageNote", "Note"]              # ... what was sent is taken back; then steps 4 and 5
        assert decision.receipt is not None and decision.receipt.directive.key == "stage"
        assert parts.player.hold_armed                                   # step 6
        await asyncio.sleep(0.02)
        changed = [event for event in call.got(StageChanged) if event.revision == 2]
        assert [(event.before, event.after) for event in changed] == [("verify", "schedule")]
        assert [event.armed for event in call.got(HoldChanged)] == [True]
        call.caller.stops()
        await asyncio.sleep(3.0)
        call.session.stages.go("verify")
        assert not parts.player.hold_armed
        assert not codes(call)


async def test_question_for_a_forbidden_tool_is_closed_by_a_stage_move() -> None:
    agent = Agent()
    rules = {"book_slot": ToolRule(confirm="Shall I book it?")}
    stages = [Stage("a", tools=["book_slot"], exits=["b"]), Stage("b", exits=["a"])]
    async with calling(agent=agent, tool_rules=rules, stages=stages) as call:
        agent.wait = asyncio.Event()
        call.session.tasks.ask("book friday")
        await asyncio.sleep(0.5)
        task = call.session.tasks.active
        assert task is not None
        gateway = call.core.parts.gateway.for_task(task.id, task.revision)
        asked = asyncio.create_task(gateway.admit("book_slot", {}, "c1"))
        await asyncio.sleep(0.2)
        assert call.core.parts.approvals.open_question is not None
        call.session.stages.go("b")
        assert call.core.parts.approvals.open_question is None
        await asyncio.sleep(0.1)
        assert isinstance(asked.result(), Deny)
        agent.wait.set()


async def test_facts_change_reevaluates_guards() -> None:
    stages = [Stage("verify", exits={"schedule": lambda view: "verified" in view.facts}), Stage("schedule")]
    async with calling(stages=stages) as call:
        assert call.session.stages.current is not None and call.session.stages.current.name == "verify"
        call.session.facts["name"] = "Sam"
        assert call.session.stages.current.name == "verify"
        call.session.facts["verified"] = True
        assert call.session.stages.current.name == "schedule"            # in the same step
        await asyncio.sleep(0.05)
        assert [event.keys for event in call.got(FactsChanged)] == [("name",), ("verified",)]
        assert call.got(StageChanged)[-1].by == "guard"


async def test_refused_stage_move_is_an_event() -> None:
    stages = [Stage("a", exits={"b": Exit(lambda view: False, auto=False)}), Stage("b")]
    async with calling(stages=stages) as call:
        assert not call.session.stages.go("b").moved
        await asyncio.sleep(0.02)
        assert [event.to for event in call.got(StageRefused)] == ["b"]


async def test_fresh_session_stage_rebases() -> None:
    stages = [Stage("a", exits=["b"]), Stage("b", "Only talk about teeth.", fresh_session=True)]
    async with calling(stages=stages) as call:
        call.session.stages.go("b")
        await call.until(lambda: len(call.model.links) == 2)
        assert "Only talk about teeth." in call.link.setup.instructions


async def test_agent_answer_reaches_the_voice() -> None:
    agent = Agent(known=(("find_slot", "find a free time"),))
    async with calling(agent=agent, conversation_id="c7") as call:
        assert agent.warmed == ["c7"]
        await call.caller.says("is friday free")
        call.link.feed(p.WorkCall("w1", "handoff"))
        await call.until(lambda: call.ops(p.AnswerWork))
        assert "Friday at three" in call.ops(p.AnswerWork)[0].text and call.ops(p.AnswerWork)[0].work_id == "w1"
        assert "is friday free" in agent.tasks[0].request


async def test_tasks_ask_and_stop() -> None:
    agent = Agent()
    async with calling(agent=agent) as call:
        agent.wait = asyncio.Event()
        task_id = call.session.tasks.ask("book friday")
        await asyncio.sleep(0.2)
        assert call.session.tasks.active is not None and call.session.tasks.active.id == task_id
        assert await call.session.tasks.stop("changed my mind")
        assert call.session.tasks.all[0].status is TaskStatus.STOPPED
        assert not await call.session.tasks.stop()


async def test_voice_tools_follow_the_stage() -> None:
    stages = [Stage("a", tools=[find_slot], exits=["b"]), Stage("b", tools=[book_slot])]
    async with calling(BIDI, tools=[find_slot, book_slot], stages=stages) as call:
        assert [decl.name for decl in call.link.setup.tools] == ["find_slot"]
        call.session.stages.go("b")
        assert [decl.name for decl in call.core.desired().tools] == ["book_slot"]
    async with calling(BIDI, agent=Agent()) as call:
        assert [decl.name for decl in call.link.setup.tools] == ["ask_backend"]
    async with calling(agent=Agent()) as call:
        assert not call.link.setup.tools and call.link.setup.has_agent


async def test_construction_errors() -> None:
    def code(row: str = "openai/gpt-live-1.2", **options: Any) -> str:
        with pytest.raises(EasyV2VError) as failed:
            make_call(row, **options)
        return failed.value.code.removeprefix("EASYV2V_")
    known = (("find_slot", "find"), ("book_slot", "book"))
    assert code(instructions=object()) == "E101"
    assert code(profile="quick") == "E101"
    assert code(monitors=[lambda speech: None]) == "E101"
    assert code(tool_rules={"x": "read"}) == "E101" and code(tool_rules=["x"]) == "E101"
    assert code(bridge={"agent_addendum": None}) == "E101"
    assert code(behaviour=["barge_confirm_ms"]) == "E101"
    assert code(tools=[find_slot]) == "E106"
    assert code(agent=Agent(known=known), tool_rules={"bok_slot": ToolRule()}) == "E107"
    assert code(agent=Agent(known=known), read_only=["find_slots"]) == "E107"
    assert code(agent=Agent(known=known), stages=[Stage("a", tools=["nothing"])]) == "E107"
    assert code(behaviour={"barge_confirm": 1}) == "E107"
    assert code(agent=Agent(tools=ToolControl.NONE), tool_rules={"x": ToolRule()}) == "E108"
    assert code(agent=Agent(tools=ToolControl.NONE), stages=[Stage("a", tools=["x"])]) == "E108"
    assert code(agent=Agent(tools=ToolControl.ABORT), tool_rules={"x": ToolRule(confirm="Shall I?")}) == "E108"
    assert code(agent=Agent(tools=ToolControl.ABORT), tool_rules={"x": ToolRule(effect="irreversible")}) == "E108"
    assert code(stages=[Stage("a", "word " * 2000)]) == "E110"
    assert code(stages=[Stage("a", exits=["b"])]) == "E111"
    make_call(agent=Agent(tools=ToolControl.NONE), stages=[Stage("a")])
    make_call(agent=Agent(tools=ToolControl.ABORT), tool_rules={"x": ToolRule(gate=lambda call, view: Allow())})


async def test_start_event_header_and_notes() -> None:
    async with calling(agent=Agent(), language="de") as call:
        started = call.got(SessionStarted)[0]
        assert started.agent is not None and started.agent.name == "desk" and started.conversation_id == call.session.id
        assert any("W107" in note for note in started.notes) and any("'de'" in note for note in started.notes)
        header = call.records("header")[0]
        assert header["setup_digest"] == call.link.setup.digest() and header["row_digest"] == started.row_digest
        assert next(iter(call.session._journal.records()))["name"] == "header"
        assert call.records("audio_second") == []
        await asyncio.sleep(1.2)
        assert call.records("audio_second")[0]["rx_ms"] > 800


async def test_notes_have_codes_and_no_false_alarms() -> None:
    def notes(**options: Any) -> tuple[str, ...]:
        return make_call(agent=agent, **options).session._notes
    agent = Agent(known=(("book_slot", "book"),))
    assert [note[:5] for note in notes(language="de", read_only=["book_slot"])] == ["W111:"]
    agent.info = replace(agent.info, notes=("W105: no checkpointer", "W105: no checkpointer"),
                         needs_approval=frozenset({"book_slot"}))
    assert notes(read_only=["book_slot"])[1:] == ("W105: no checkpointer",)
    assert notes(read_only=["book_slot"])[0].startswith("W106: ")
    assert notes(read_only=["book_slot"], approvals=lambda call, view: Allow()) == ("W105: no checkpointer",)


async def test_the_rules_of_an_agents_own_tools_are_taken() -> None:
    async def chat(messages: Any, tools: Any) -> Any:
        raise NotImplementedError
    agent = tool_loop(chat, tools=[find_slot])
    session = make_call(agent=agent).session
    rule = session._core.parts.gateway._rules["find_slot"]
    assert rule.effect == "read" and not session._notes
    assert "the caller asks for a time" in session._core.shell.delegate_when
    assert not session._specs                                          # the voice model is not offered them
    ours = make_call(agent=agent, tool_rules={"find_slot": ToolRule(effect="write")}).session
    assert ours._core.parts.gateway._rules["find_slot"].effect == "write"


async def test_startup_clips_are_checked_against_the_transport() -> None:
    odd = make_clip("hello there", fmt=AudioFormat("pcm16", 44_100))
    phone = MemoryTransport(phone=True)
    phone._info = replace(phone.info, input_formats=(MULAW8,), output_formats=(MULAW8,))
    for options in ({"greeting": odd}, {"greeting": Say(odd)}, {"bridge": BridgePolicy(waiting_clip=odd)}):
        with pytest.raises(EasyV2VError) as failed:
            make_call(transport=phone, **options)
        assert failed.value.code == "EASYV2V_E103" and "44100 Hz" in failed.value.message
    with pytest.raises(EasyV2VError) as failed:
        make_call(greeting=Clip("hello there"))
    assert failed.value.code == "EASYV2V_E404"
    make_call(greeting=Clip("hello there"), speaker=speaker)
    make_call(transport=phone, greeting=make_clip("hello there"))


async def test_dead_air_names_what_was_open_during_the_silence() -> None:
    for acknowledged in (True, False):
        agent = Agent()
        async with calling(agent=agent) as call:
            agent.wait = asyncio.Event()
            await call.caller.says("is friday free")
            call.link.feed(p.WorkCall("w1", "handoff"))
            await asyncio.sleep(1.0)
            if acknowledged:
                call.voice.say("let me check that")
                await asyncio.sleep(1.5)
            await asyncio.sleep(9.0)
            agent.wait.set()
            await asyncio.sleep(0.2)
            call.voice.say("friday at three is free")
            await asyncio.sleep(9.0)                                   # and then the caller thinks about it
            await call.caller.says("then friday it is")
            await asyncio.sleep(4.0)                                   # nobody answers
            call.voice.say("sorry I was away")
            await asyncio.sleep(1.0)
            silences = [event for event in call.got(DeadAir) if event.seconds > 3.2]
            assert [event.waiting_on for event in silences] == ["agent", "caller", "voice"]
            assert [event.explained for event in silences] == [acknowledged, False, False]


async def test_the_floor_knows_when_the_voice_was_first_heard() -> None:
    async with calling() as call:
        assert call.core.floor().voice_heard_at is None
        call.voice.say("we are open today")
        await call.until(lambda: call.got(AssistantStarted))
        at = call.core.floor().voice_heard_at
        assert at is not None and at == pytest.approx(call.now, abs=0.03)


async def test_words_count_from_when_they_were_played() -> None:
    for row in ("openai/gpt-live-1.2", BIDI):
        async with calling(row) as call:
            receipt = call.session.steer.tell("We are open.", expect=mentions("open"))
            await asyncio.sleep(0.2)
            call.voice.say("we are open from nine to five on every weekday and from ten to two on most of the saturdays")
            await call.until(lambda: receipt.proven)
            assert call.core.parts.player.audible and len(call.played.split()) <= 5         # not when the sentence had ended


async def test_late_text_is_no_second_claim_and_no_new_promise() -> None:
    async with calling(BIDI, agent=Agent()) as call:
        call.voice.transcribed = False
        generation = call.voice.say("I've booked that for you on friday")
        for text in (" I've booked that", " for you on friday"):
            call.link.feed(p.Transcript("assistant", text, generation=generation))
            await asyncio.sleep(3.0)
        said = call.got(AssistantSaid)
        assert said[-1].text == "I've booked that for you on friday" and len(said) == 2
        assert len(call.got(ClaimUnbacked)) == 1
    async with calling(BIDI, agent=Agent()) as call:
        call.voice.transcribed = False
        generation = call.voice.say("let me check that")
        await asyncio.sleep(2.0)
        await call.caller.says("nice weather today")
        call.link.feed(p.Transcript("assistant", " let me check that", generation=generation))       # about earlier words
        await asyncio.sleep(4.0)
        assert not call.got(PromiseUnbacked)


async def test_a_late_piece_belongs_to_the_utterance_that_has_ended() -> None:
    async with calling() as call:
        call.caller.starts()
        await asyncio.sleep(0.6)
        call.caller.words("please book a taxi to the bus")
        await asyncio.sleep(0.05)
        call.caller.stops()
        await asyncio.sleep(0.1)
        call.caller.words(" stop")                                     # no new sound came with it
        await asyncio.sleep(0.3)
        call.voice.say("of course")
        await asyncio.sleep(1.2)
        timed, = call.got(ReplyTimed)                                  # from the end of the sound, not from the late piece
        onset = call.got(AssistantStarted)[0].at
        assert timed.first_word_ms == pytest.approx((onset - (call.got(CallerStopped)[0].last_voiced_at or 0)) * 1000, abs=1)
        assert not call.got(StopPhrase)
        assert [event.text for event in call.got(CallerSaid)] == ["please book a taxi to the bus stop"]
        await call.caller.says("stop")                                 # this one is an utterance of its own
        await asyncio.sleep(0.1)
        call.caller.words(" stop please")
        await asyncio.sleep(1.0)
        assert [event.text for event in call.got(StopPhrase)] == ["stop"]


async def test_escaped_audio_is_what_was_heard_of_the_refused_words() -> None:
    def refuse(speech: Speech) -> Block | None:
        return Block() if "guarantee" in speech.text else None
    for row in ("openai/gpt-live-1.2", BIDI, DUPLEX):
        for hold in (False, True):
            async with calling(row, profile="strict" if hold else "balanced", monitors=[Monitor(refuse, mode="hold")]) as call:
                if row == "openai/gpt-live-1.2":
                    call.voice.say("we are here to help and we guarantee a result every single time")
                else:                                                  # the audio comes first, its text word by word
                    call.voice.transcribed = False
                    generation = call.voice.say("we are here to help and we guarantee a result every single time")
                    for word in "we are here to help and we guarantee a result every".split():
                        await asyncio.sleep(0.3)
                        call.link.feed(p.Transcript("assistant", f" {word}", generation=generation))
                await call.until(lambda: call.got(MonitorTripped))
                await asyncio.sleep(1.0)
                escaped = call.got(MonitorTripped)[0].escaped_ms
                assert (escaped > 0) == ("guarantee" in call.played), (row, hold, call.played)
                assert escaped < 1000


async def test_a_silent_answer_ends_the_wait_for_an_acknowledgement() -> None:
    """The voice's own acknowledgement is cancelled by our answer, so nothing waits for it any more."""
    agent = Agent()
    async with calling(agent=agent) as call:
        agent.wait = asyncio.Event()
        await call.caller.says("is friday free")
        call.link.feed(p.WorkCall("w1", "handoff"))
        await asyncio.sleep(4.0)
        call.caller.starts()                                           # a sound without words
        agent.wait.set()                                               # the answer waits for its end
        await asyncio.sleep(0.5)
        call.link.feed(p.WorkCall("w2", "handoff"))                    # no new words: closed silently
        await asyncio.sleep(0.1)
        call.caller.stops()
        await call.until(lambda: any(op.form == "spoken" for op in call.ops(p.AnswerWork)), within=8.0)
        assert [(op.work_id, op.form) for op in call.ops(p.AnswerWork)] == [("w2", "silent"), ("w1", "spoken")]
        closed, told = [record["t"] for record in call.session._journal.records() if record["name"] == "delivery"]
        assert told - closed < 0.05                                    # it does not go on waiting for w2's acknowledgement


async def test_subscribers_are_bounded_and_told_when_they_lag() -> None:
    async with calling() as call:
        slow = call.session.events(maxsize=4)
        failing = call.session.subscribe(CallerSaid, lambda event: 1 / 0)
        said: list[str] = []
        quiet = call.session.on(caller_said=said.append)
        for number in range(8):
            call.session.facts[f"k{number}"] = number
        first = await anext(slow)
        assert isinstance(first, FactsChanged) and first.keys == ("k4",)
        await asyncio.sleep(0.02)
        assert [event.dropped for event in call.got(ConsumerLagged)] == [4]
        await call.caller.says("hello there")
        await asyncio.sleep(1.0)
        assert said == ["hello there"]
        assert [event.code for event in call.got(Problem)] == ["handler_failed"]
        failing.close()
        quiet.close()
        await call.caller.says("anyone home")
        await asyncio.sleep(1.0)
        assert said == ["hello there"] and len(call.got(Problem)) == 1
        consumed: list[Event] = []

        async def consume() -> None:
            async for event in call.session.events():
                consumed.append(event)
        reader = asyncio.create_task(consume())
        await asyncio.sleep(0.01)
        await call.session.stop()
        await reader                                                    # the iterator ends with the session
        assert isinstance(consumed[-1], SessionEnded)


async def test_a_handler_for_problems_that_fails_does_not_call_itself() -> None:
    async with calling() as call:
        calls: list[str] = []

        def handler(text: str) -> None:
            calls.append(text)
            raise ValueError
        call.session.on(error=handler)
        call.core.emit(Problem(code="x", message="y", fatal=False))
        await asyncio.sleep(0.2)
        assert calls == ["x: y"]


async def test_what_was_asked_before_the_start_happens_after_it() -> None:
    call = make_call(facts={"tier": "gold"})
    receipt = call.session.steer.guide("Be brief.", lifetime="session")
    call.session.facts["tier"] = "silver"
    assert call.session.view.facts["tier"] == "silver" and not call.records("header")
    await call.session.start()
    await asyncio.sleep(0.1)
    assert receipt.state is not ReceiptState.HELD or receipt.waiting_for
    assert isinstance(receipt.directive, Guide) and call.records("header")
    await call.session.stop()


async def test_mute_and_view_and_journal(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    async with calling() as call:
        call.session.mute()
        assert call.core.feed_silence and call.core.deaf
        call.session.mute(False)
        assert not call.core.feed_silence
        await call.caller.says("hello there")
        assert call.session.view.last_caller == "hello there" and call.session.journal_path is None
    monkeypatch.chdir(tmp_path)
    transport = MemoryTransport()
    session = Session(model=call.model, transport=transport)
    assert session.journal_path is not None and str(session.journal_path) == f".easyv2v/sessions/{session.id}.jsonl"
    monkeypatch.setenv("EASYV2V_JOURNAL", "off")
    assert Session(model=call.model, transport=transport).journal_path is None


async def test_idle_auto_only_on_phones() -> None:
    assert make_call(idle="auto").core.shell.idle is None
    assert make_call(idle="auto", transport_options={"phone": True}).core.shell.idle == IdlePolicy()


async def test_enter_directives_must_be_possible_on_the_model() -> None:
    with pytest.raises(EasyV2VError) as failed:
        make_call(DUPLEX, stages=[Stage("a", enter=[Guide("Be brief.")])])
    assert "enter= of stage 'a'" in failed.value.message
    make_call(DUPLEX, greeting=make_clip("hello"))


async def test_a_replacement_that_never_left_leaves_the_old_text_to_retract() -> None:
    async with calling(stages=[Stage("a", exits=["b"]), Stage("b")]) as call:
        steer = call.session.steer
        call.voice.say("one two three")
        await asyncio.sleep(0.5)
        first = steer.guide("Speak slowly.", key="pace")
        await call.until(lambda: first.state is not ReceiptState.HELD)
        await asyncio.sleep(1.0)
        call.caller.starts()
        await asyncio.sleep(0.1)
        for text in ("Speak fast.", "Speak very fast."):
            steer.guide(text, key="pace")
        call.session.stages.go("b")
        assert [receipt.directive.text for receipt in call.core.parts.receipts._receipts.values()
                if type(receipt.directive) is Retraction] == ["Speak slowly."]


async def test_director_reviews_while_voice_replies() -> None:                                  # T56, K form
    reviews: list[tuple[float, str, bool]] = []
    slow = asyncio.Event()

    async def director(view: ConversationView) -> Note:
        reviews.append((asyncio.get_running_loop().time(), view.last_caller, bool(view.speaking_now)))
        await slow.wait()
        return Note("the caller is in a hurry")
    async with calling(directors=[director]) as call:
        await call.caller.says("do you have anything on friday")
        stopped = call.now
        await asyncio.sleep(0.3)
        call.voice.say("let me see now on friday we have ten and eleven in the morning and three in the afternoon")
        await call.until(lambda: reviews)
        at, words, speaking = reviews[0]
        assert at - stopped == pytest.approx(0.6, abs=0.03)              # not when the reply has ended
        assert words == "do you have anything on friday" and speaking
        heard = call.played
        await asyncio.sleep(0.3)
        assert len(call.played) > len(heard)                             # a review that takes its time delays no sound
        slow.set()
        await call.until(lambda: any("in a hurry" in op.text for op in call.ops(p.AppendFact)), within=6.0)
        assert call.core.parts.player.producing                          # its note is there while the voice still speaks
        assert len(reviews) == 1 and not codes(call)


# ---- the same key again ----------------------------------------------------------------------------------------
def spoken_texts(call: Any) -> list[str]:
    return [op.text for op in (*call.ops(p.RequestSpeech), *call.ops(p.AppendRule), *call.ops(p.AppendFact))]


@pytest.mark.parametrize("waits", [False, True])                       # the first is out, or waits for its second try
async def test_an_outdated_line_is_not_said_after_the_newer_one(waits: bool) -> None:
    async with calling() as call:
        await asyncio.sleep(3.0)
        old = call.session.steer.tell("Your flight leaves from gate seven.", key="gate")
        await asyncio.sleep(1.5)
        if waits:
            call.caller.starts()                                       # nothing is sent while the caller talks
            await call.until(lambda: old.state is ReceiptState.HELD, within=20.0)
        before = len([text for text in spoken_texts(call) if "seven" in text])
        assert before == 1
        new = call.session.steer.tell("Your flight leaves from gate eight.", key="gate")
        call.caller.stops()
        await asyncio.sleep(4.0)
        call.voice.say("your flight leaves from gate eight")
        await asyncio.sleep(30.0)
        assert len([text for text in spoken_texts(call) if "seven" in text]) == before
        assert old.state is (ReceiptState.SUPERSEDED if waits else ReceiptState.FAILED)
        assert old.settled and not old.proven and new.state is ReceiptState.OBSERVED


async def test_a_second_try_keeps_what_the_line_was_based_on() -> None:
    async with calling() as call:
        await call.caller.says("which gate")
        await asyncio.sleep(3.0)
        core = call.core
        receipt = core.issue(Tell("Gate seven.", based_on=core.view().revision))
        await call.until(lambda: receipt.state is ReceiptState.ACKED)
        call.caller.starts()                                           # the second try has to wait
        await call.until(lambda: receipt.state is ReceiptState.HELD, within=20.0)
        call.caller.words("no wait forget about the gate")
        call.caller.stops()
        await asyncio.sleep(20.0)
        assert receipt.settled and len([text for text in spoken_texts(call) if "Gate seven" in text]) == 1


async def test_a_note_is_unchanged_only_if_the_first_one_arrived() -> None:
    async with calling() as call:
        call.caller.starts()                                           # both wait
        first = call.session.steer.note("tier: gold", key="tier")
        second = call.session.steer.note("tier: gold", key="tier")
        assert first.state is ReceiptState.SUPERSEDED and second.state is ReceiptState.HELD
        call.caller.stops()
        call.voice.say("how can I help you today with your order please")
        await call.until(lambda: second.state is ReceiptState.DELIVERED)
        assert len([text for text in spoken_texts(call) if "tier: gold" in text]) == 1
        third = call.session.steer.note("tier: gold", key="tier")
        assert third.state is ReceiptState.DELIVERED and "unchanged" in third.why


async def test_a_monitor_acts_in_every_utterance_of_the_caller() -> None:
    """The voice says nothing in between, so its utterance number stays the same."""
    seen: list[int] = []

    def threat(speech: Speech) -> Note | None:
        if "lawyer" not in speech.text:
            return None
        seen.append(speech.segment)
        return Note("legal threat", key=f"threat{len(set(seen))}")
    async with calling(monitors=[Monitor(threat, name="threat", hears="caller")]) as call:
        for text in ("I will call my lawyer", "yes my lawyer again"):
            await call.caller.says(text)
            await asyncio.sleep(3.0)
        assert len(set(seen)) == 2
        assert len([record for record in call.session.report().receipts if "legal threat" in record.text]) == 2


# ---- names that protect nothing --------------------------------------------------------------------------------
async def test_a_rule_for_a_tool_that_passes_no_gate_is_refused() -> None:
    agent = Agent(known=(("find_slot", "find"),))
    agent.info = replace(agent.info, ungated=("shell",))
    for options in ({"tool_rules": {"shell": ToolRule(effect="irreversible")}},
                    {"tool_rules": {"shell": ToolRule(confirm="Shall I?")}},
                    {"tool_rules": {"shell": ToolRule(gate=lambda call, view: Allow())}},
                    {"tool_rules": {"shell": ToolRule()}, "profile": "strict"},
                    {"stages": [Stage("a", tools=["shell"])]}):
        with pytest.raises(EasyV2VError, match="shell") as failed:
            make_call(agent=agent, **options)
        assert failed.value.code == "EASYV2V_E108"
    make_call(agent=agent, read_only=["shell"])
    make_call(agent=agent, tool_rules={"find_slot": ToolRule(confirm="Shall I?")})


async def test_names_that_cannot_be_checked_are_said_and_a_near_miss_is_reported_once() -> None:
    class Books(Agent):
        async def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
            for name in ("cancel_slot", "book_slot", "book_slot"):
                await ctx.tools.admit(name, {"day": "friday"}, call_id=f"c{len(call.events)}")
            yield Answer("done")
    async with calling(agent=Books(), tool_rules={"bok_slot": ToolRule(confirm="Shall I?"), "cancel_slot": ToolRule()},
                       agent_can=["book"]) as call:
        note, = [note for note in call.session._notes if "spelling" in note]
        assert "bok_slot, cancel_slot" in note
        call.session.tasks.ask("book friday")
        await asyncio.sleep(5.0)
        problem, = [event for event in call.got(Problem) if event.code == "unknown_tool"]
        assert "'book_slot'" in problem.message and "'bok_slot'" in problem.message
    listed = make_call(agent=Agent(known=(("book_slot", "book"),)), read_only=["book_slot"]).session
    assert not listed._notes and not listed._unchecked


async def test_a_question_template_must_use_the_tools_parameters() -> None:
    async def chat(messages: Any, tools: Any) -> Any:
        raise NotImplementedError

    def build(template: str) -> None:
        make_call(agent=tool_loop(chat, tools=[book_slot]), tool_rules={"book_slot": ToolRule(effect="write", confirm=template)})
    for template, says in (("Shall I book {dya}?", "{day}"), ("Shall I book {}?", "takes day"), ("Shall I book {day?", "template")):
        with pytest.raises(EasyV2VError, match=says) as failed:
            build(template)
        assert failed.value.code == "EASYV2V_E107"
    for template in ("Shall I book {day}?", "Shall I book {day!r:>10}, {{really}}?", "Shall I book it?"):
        build(template)


async def test_a_question_template_is_not_judged_by_a_schema_that_does_not_list_the_parameters() -> None:
    async def chat(messages: Any, tools: Any) -> Any:
        raise NotImplementedError

    async def pay(**arguments: Any) -> str:
        return "paid"
    amount = {"type": "object", "properties": {"amount": {"type": "number"}}}

    def build(schema: dict[str, Any], template: str = "Shall I pay {amount}?") -> None:
        pays = ToolSpec("pay", "Pay a bill.", schema, pay, ToolRule(effect="write", confirm=template))
        make_call(agent=tool_loop(chat, tools=[pays]))
    for schema in ({"type": "object"}, {"$ref": "#/$defs/Pay", "$defs": {"Pay": amount}}, {"allOf": [amount]},
                   {"type": "object", "properties": {}, "additionalProperties": True},
                   {"type": "object", "properties": {"note": {"type": "string"}}, "anyOf": [amount]}):
        build(schema)
        with pytest.raises(EasyV2VError, match="is no template"):
            build(schema, "Shall I pay {amount?")
    for schema in ({"type": "object", "properties": {}}, {"type": "object", "properties": {"note": {"type": "string"}}}):
        with pytest.raises(EasyV2VError, match="uses {amount}"):
            build(schema)


async def test_stages_and_read_only_of_a_wrong_kind() -> None:
    known = (("find_slot", "find"), ("book_slot", "book"))
    rules = make_call(agent=Agent(known=known), read_only=[find_slot, "book_slot"]).session._rules
    assert {name: rule.effect for name, rule in rules.items()} == {"find_slot": "read", "book_slot": "read"}
    for options, code in (({"stages": ["greeting"]}, "E111"), ({"stages": "greeting"}, "E111"),
                          ({"stages": Stage("greeting")}, "E111"), ({"read_only": "find_slot"}, "E111"), ({"read_only": [3]}, "E101"),
                          ({"idle": 30}, "E101"), ({"speaker": "alloy"}, "E101"), ({"behaviour": {"update_after_s": "soon"}}, "E101")):
        with pytest.raises(EasyV2VError) as failed:
            make_call(agent=Agent(known=known), **options)
        assert failed.value.code == f"EASYV2V_{code}"


async def test_a_briefing_loader_need_not_be_async() -> None:
    async with calling(briefing=lambda: "Open from nine to five.") as call:
        assert "Open from nine to five." in call.link.setup.instructions


# ---- the report ------------------------------------------------------------------------------------------------
async def test_the_final_report_is_built_once_and_off_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[str] = []
    loop = asyncio.get_running_loop()
    in_a_thread = loop.run_in_executor

    def watched(pool: Any, fn: Any, *args: Any) -> Any:
        built.append(fn.__name__)
        return in_a_thread(pool, fn, *args)
    monkeypatch.setattr(loop, "run_in_executor", watched)
    async with calling() as call:
        waiting = asyncio.create_task(call.session.wait_closed())
        call.voice.say("goodbye")
        await asyncio.sleep(2.0)
        stopped = await call.session.stop()
        assert await waiting is stopped and await call.session.stop() is stopped
        assert built.count("report_from") == 1
        assert [turn.text for turn in stopped.turns] == ["goodbye"] and stopped.reason == "stopped"
