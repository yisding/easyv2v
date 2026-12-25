"""The Core over doubles: what it does with each input, in which order, and what it publishes when."""

from __future__ import annotations

from typing import Any

from easyv2v.events import (
    CallerPartial,
    CallerSaid,
    CallerStopped,
    DirectiveState,
    MonitorTripped,
    Problem,
    ReplyTimed,
    StageRefused,
    StopPhrase,
)
from easyv2v.models import protocol as p
from easyv2v.oversight import Block, GoToStage, StopHeard, StopWork
from easyv2v.playback.player import Edge, PumpReport
from easyv2v.session import ports
from easyv2v.steering.delivery import Release
from easyv2v.steering.directives import AnswerLine, Note, QuestionLine, StatusLine, Tell
from easyv2v.steering.receipts import Evidence, EvidenceKind, Plan, ReceiptBook, ReceiptState, Route
from easyv2v.steering.stages import Stage, StageDecision
from easyv2v.transports.protocol import KeyPressed, Played, Playhead, TransportClosed
from easyv2v.types import Floor, LatencyClass, LatencyCost, Strength
from tests.session.core_kit import CoreRig
from tests.support import FakePlayer, calls_to, make_floor, make_task, script

AFTER = ["Gateway.on_floor", "Results.on_floor", "FloorTracker.utterance_ended", "FloorTracker.caller_settled",
         "FloorTracker.exchange_settled", "Delivery.expired", "Delivery.due"]
PLAN = Plan(Route.SPEECH, Strength.ADVISORY, LatencyCost(LatencyClass.NEXT_UTTERANCE))
VOICED = p.AudioOut(b"\0\0" * 480, 480, 0.25)


def split(names: list[str]) -> tuple[list[str], list[str]]:
    """(what the input itself did, the steps after it), without the reads of the floor and what was published."""
    done = [name for name in names if name not in ("FloorTracker.state", "publish")]
    at = done.index(AFTER[0])
    return done[:at], done[at:]


async def test_core_step_order_per_input() -> None:
    rig = CoreRig()
    rig.parts.player.edge, rig.parts.player.segment_now = Edge.ONSET, 1  # type: ignore[attr-defined]

    def model(event: p.ModelEvent) -> ports.Input:
        return ports.FromModel(at=rig.now, event=event, conn=1)

    def caller(event: Any) -> ports.Input:
        return ports.FromTransport(at=rig.now, event=event)
    link = "Link.on_event"
    table: list[tuple[ports.Input, list[str]]] = [
        (model(VOICED), ["player.on_audio", "FloorTracker.voice_onset", "Verifier.utterance", link]),
        (model(p.Transcript("assistant", "hi")),
         ["player.on_transcript", "FloorTracker.voice_text", "Oversight.on_voice_text", link]),
        (model(p.Transcript("caller", "I want a table")),
         ["player.on_transcript", "FloorTracker.caller_text", "Oversight.on_caller_partial", "Approvals.on_caller_words",
          "Bridge.on_caller_words", link]),
        (model(p.ModelIdle(True)), ["FloorTracker.model_idle", link]),
        (model(p.WorkCall("w1", "handoff")), ["FloorTracker.handoff", "Recovery.covers", "Bridge.on_work_call", link]),
        (model(p.WorkCall("w2", "tool", tool="book")),
         ["FloorTracker.handoff", "Verifier.tool_call", "Bridge.on_work_call", link]),
        (model(p.WorkWithdrawn(("w1",))), ["Bridge.on_work_withdrawn", link]),
        (model(p.OpAcked("op")), ["ReceiptBook.by_op", link]),
        (model(p.OpRejected("op", "c", "m")), ["ReceiptBook.by_op", link]),
        (model(p.Usage({"seconds": 1.0})), [link]),
        (caller(Played(Playhead(1, rig.now, "device", 0, True))), ["player.on_played"]),
        (caller(KeyPressed("5")), ["Approvals.on_key"]),
        (ports.CallerVoice(at=rig.now, speaking=True), ["FloorTracker.caller_voice"]),
        (ports.Tick(at=rig.now), ["player.tick", "Verifier.tick", "Link.on_tick"]),
        (ports.BrainUpdate(at=rig.now, task_id="t1", revision=1, update=None), ["Bridge.on_brain_update"]),
        (ports.ToolDone(at=rig.now, task_id="t1", call_id="c1", ok=True), ["Bridge.on_tool_done"]),
        (ports.ReviewDone(at=rig.now, director="d", based_on=1, stage_rev=0, result=None), ["Oversight.on_review"]),
        (ports.MonitorVerdict(at=rig.now, monitor="m", segment=1, result=None), ["Oversight.on_verdict"]),
        (ports.LinkChanged(at=rig.now, conn=1, up=True), ["Link.on_link_changed"]),
        (ports.AppCommand(at=rig.now, name="stop_task"), ["Bridge.stop"]),
    ]
    for item, expected in table:
        own, after = split(rig.post(item))
        assert own == expected, item
        assert after == AFTER, item
    own, _ = split(rig.post(model(p.GenerationEnded("g1", "interrupted"))))
    assert own[0] == "player.on_generation_ended" and own[-1] == link
    own, _ = split(rig.post(caller(KeyPressed("interrupt"))))
    assert own[0] == "player.close"                                  # the sound stops before anything else happens
    rig.post(caller(TransportClosed("caller_left")))
    assert rig.left == ["caller_left"]
    assert not [event for event in rig.published if isinstance(event, Problem)]


async def test_timers_are_routed_by_prefix_and_stale_tokens_ignored() -> None:
    rig = CoreRig()
    for name, expected in (("bridge:x", "Bridge.on_timer"), ("approvals:x", "Approvals.on_timer"), ("link:x", "Link.on_timer"),
                           ("oversight:x", "Oversight.on_timer")):
        rig.core.arm(name, 1.0)
        rig.log.clear()
        rig.timers[-1][1]()
        assert rig.calls()[0] == expected or expected in rig.calls()
    rig.core.arm("bridge:x", 1.0)
    old = rig.timers[-1][1]
    rig.core.arm("bridge:x", 1.0)
    rig.log.clear()
    old()
    assert "Bridge.on_timer" not in rig.calls()


async def test_caller_words_kept_from_the_agent_while_a_question_is_open() -> None:
    rig = CoreRig()
    script(rig.parts.approvals, on_caller_words=True)
    rig.post(ports.FromModel(at=rig.now, event=p.Transcript("caller", "yes"), conn=1))
    assert not calls_to(rig.parts.bridge, "on_caller_words")


async def test_after_input_step_routes_three_settle_instants() -> None:
    rig = CoreRig(stages=[Stage("verify")])
    rig.post(ports.FromModel(at=rig.now, event=p.Transcript("caller", "a table for two"), conn=1))
    script(rig.parts.floor, utterance_ended=True)
    names = rig.tick()
    assert names.index("Approvals.on_utterance_end") < names.index("Bridge.on_utterance_end")
    assert names.index("Bridge.on_utterance_end") < names.index("Oversight.on_trigger")
    assert calls_to(rig.parts.oversight, "on_trigger")[0][0] == "caller_turn"
    assert isinstance(rig.published[-1], CallerStopped)

    script(rig.parts.floor, utterance_ended=False, caller_settled=True)
    names = rig.tick()
    assert names.index("Recovery.on_caller_settled") < names.index("Results.on_caller_turn") < names.index("StageMachine.evaluate")
    said = [event for event in rig.published if isinstance(event, CallerSaid)]
    assert [event.text for event in said] == ["a table for two"] and said[0].settled

    script(rig.parts.floor, caller_settled=False, exchange_settled=True)
    names = rig.tick()
    assert names.index("Recovery.on_exchange_settled") < names.index("StageMachine.evaluate")
    assert "Oversight.hold_wanted" in names

    # an open question takes the utterance: the agent does not see it
    rig.post(ports.FromModel(at=rig.now, event=p.Transcript("caller", "yes please do"), conn=1))
    script(rig.parts.floor, utterance_ended=True, exchange_settled=False)
    script(rig.parts.approvals, on_utterance_end=True)
    assert "Bridge.on_utterance_end" not in rig.tick()


def keep_offers(rig: CoreRig) -> list[Any]:
    """A delivery that holds what it is given and releases nothing by itself."""
    offered: list[Any] = []

    def offer(item: Any) -> tuple[str, ...]:
        offered.append(item)
        return ()
    script(rig.parts.delivery, offer=offer)
    return offered


def real_receipts(rig: CoreRig) -> ReceiptBook:
    book = ReceiptBook(rig.core)
    rig.parts.receipts = book
    rig.core.attach(rig.parts, rig.link)
    return book


async def test_receipt_changes_routed_to_owner_including_sent() -> None:
    rig = CoreRig()
    book = real_receipts(rig)
    owners = {AnswerLine: "results", StatusLine: "results", QuestionLine: "approvals"}
    for directive in (AnswerLine("done", task_id="t1"), StatusLine("still on it"), QuestionLine("Shall I?")):
        receipt = book.open(directive, PLAN, rig.now)
        owner = getattr(rig.parts, owners[type(directive)])
        for kind, state in ((EvidenceKind.WRITTEN, ReceiptState.SENT), (EvidenceKind.ACKED, ReceiptState.ACKED)):
            book.record(receipt.id, Evidence(kind, rig.now))
            rig.tick()
            told = calls_to(owner, "on_receipt")
            assert [call[0] for call in told] == [receipt]
            assert receipt.state is state
        changes = [event.record.state for event in rig.published if isinstance(event, DirectiveState)
                   and event.record.id == receipt.id]
        assert changes == ["sent", "acked"]
    other = book.open(Note("a fact"), PLAN, rig.now)
    book.record(other.id, Evidence(EvidenceKind.WRITTEN, rig.now))
    rig.tick()
    assert not calls_to(rig.parts.results, "on_receipt")


async def test_post_is_fifo_and_reentrant() -> None:
    rig = CoreRig()
    seen: list[str] = []

    def on_words(text: str, started_at: float, now: float) -> bool:
        seen.append(f"begin {text}")
        if text == "one":
            for more in ("two", "three"):
                rig.core.post(ports.FromModel(at=rig.now, event=p.Transcript("caller", more), conn=1))
        seen.append(f"end {text}")
        return False
    script(rig.parts.approvals, on_caller_words=on_words)
    rig.post(ports.FromModel(at=rig.now, event=p.Transcript("caller", "one"), conn=1))
    assert [text.replace(" ", "") for text in seen] == ["beginone", "endone", "begintwo", "endtwo", "beginthree", "endthree"]


async def test_stale_conn_input_dropped() -> None:
    rig = CoreRig()
    for event in (VOICED, p.Transcript("caller", "hello there"), p.WorkCall("w1", "handoff"), p.OpAcked("op1")):
        own, _ = split(rig.post(ports.FromModel(at=rig.now, event=event, conn=0)))
        assert own == []
        assert rig.records[-1] == ("stale_conn", {"conn": 0, "event": type(event).__name__})


async def test_events_published_after_step() -> None:
    """Playback, then wire, then events; and an event knows its journal line."""
    rig = CoreRig()
    book = real_receipts(rig)
    receipt = book.open(Tell("the slot is open"), PLAN, rig.now)
    offered = keep_offers(rig)
    rig.post(ports.Issued(at=rig.now, receipt_id=receipt.id))
    script(rig.parts.delivery, due=lambda floor, now: [Release(tuple(offered), False, "")] if offered else [])
    script(rig.parts.oversight, on_voice_text=(Block(""),))
    rig.runtime.set_floor(Floor.QUIET)
    names = rig.post(ports.FromModel(at=rig.now, event=p.Transcript("assistant", "bad words"), conn=1))
    offered.clear()
    assert names.index("player.close") < names.index("wire") < names.index("publish")
    assert "wire" not in names[names.index("publish"):] and "player.close" not in names[names.index("publish"):]
    tripped = next(event for event in rig.published if isinstance(event, MonitorTripped))
    assert rig.records[tripped.seq - 1][0] == "monitor_tripped" and tripped.session_id == "s1"


async def test_forced_release_marks_the_receipt_and_is_journaled() -> None:
    rig = CoreRig()
    book = real_receipts(rig)
    receipt = book.open(Tell("the slot is open"), PLAN, rig.now)
    offered = keep_offers(rig)
    rig.post(ports.Issued(at=rig.now, receipt_id=receipt.id))
    script(rig.parts.delivery, due=lambda floor, now: [Release((offered.pop(),), True, "caller talking")] if offered else [])
    rig.now += 4
    rig.tick()
    record = next(data for name, data in rig.records if name == "delivery")
    assert receipt.forced and record["forced"] and record["waited_ms"] == 4000 and record["waited_for"] == "caller talking"


async def test_leases_are_checked_at_the_moment_of_writing() -> None:
    """6.2: a stage that has changed, a task that was revised, a caller who has spoken."""
    cases: list[tuple[Any, dict[str, Any], ReceiptState]] = [
        (Note("x", lifetime="stage"), {}, ReceiptState.SUPERSEDED),
        (Tell("x", task_id="t1", task_rev=1), {}, ReceiptState.SUPERSEDED),
        (Tell("x", based_on=0), {}, ReceiptState.CANCELLED),
    ]
    for directive, _, expected in cases:
        rig = CoreRig()
        book = real_receipts(rig)
        receipt = book.open(directive, PLAN, rig.now)
        offered = keep_offers(rig)
        rig.post(ports.Issued(at=rig.now, receipt_id=receipt.id))
        script(rig.parts.stages, revision=2)
        script(rig.parts.ledger, is_current=False)
        script(rig.parts.delivery,
               due=lambda floor, now, offered=offered: [Release((offered.pop(),), False, "")] if offered else [])
        rig.tick()
        assert receipt.state is expected and receipt.why
        assert not rig.link.sent


async def test_a_failing_step_does_not_end_the_session() -> None:
    rig = CoreRig()

    def broken(*_: Any) -> None:
        raise ValueError("a bug")
    script(rig.parts.bridge, on_brain_update=broken)
    _, after = split(["x"] + rig.post(ports.BrainUpdate(at=rig.now, task_id="t1", revision=1, update=None)))
    assert after == AFTER
    problem = next(event for event in rig.published if isinstance(event, Problem))
    assert problem.code == "internal" and "a bug" in problem.message and not problem.fatal
    assert "Verifier.tick" in rig.tick()


async def test_a_slow_step_is_reported_as_loop_lag() -> None:
    rig = CoreRig()

    def slow(*_: Any) -> None:
        rig.now += 0.5
    script(rig.parts.bridge, on_tool_done=slow)
    rig.post(ports.ToolDone(at=rig.now, task_id="t1", call_id="c1", ok=True))
    rig.tick()
    assert [event.code for event in rig.published if isinstance(event, Problem)] == ["loop_lag"]


async def test_actions_of_directors_and_monitors_are_applied() -> None:
    rig = CoreRig()
    script(rig.parts.oversight, on_review=(GoToStage("nowhere"), StopWork("enough"), Note("a fact")))
    script(rig.parts.stages, go=StageDecision(False, "verify", 1, "not an exit"))
    rig.post(ports.ReviewDone(at=rig.now, director="d", based_on=1, stage_rev=0, result=object()))
    assert calls_to(rig.parts.stages, "go") == [("nowhere", {"reason": "", "by": "director:d"})]
    refused = next(event for event in rig.published if isinstance(event, StageRefused))
    assert (refused.stage, refused.to, refused.reason) == ("verify", "nowhere", "not an exit")
    assert calls_to(rig.parts.bridge, "stop") == [("enough", rig.now)]
    assert [receipt.directive for receipt in rig.runtime.issued] == [Note("a fact")]


async def test_block_denies_writes_before_it_silences() -> None:
    rig = CoreRig()
    script(rig.parts.oversight, on_voice_text=(Block("", block_writes=True),))
    rig.parts.oversight.blocked_by = "prices"
    names = rig.post(ports.FromModel(at=rig.now, event=p.Transcript("assistant", "it costs 5"), conn=1))
    assert names.index("Gateway.block_writes") < names.index("player.close")
    assert calls_to(rig.parts.gateway, "block_writes")[0][0] == "monitor:prices"


async def test_events_from_doubles_reach_callers_partial_text() -> None:
    rig = CoreRig()
    rig.post(ports.FromModel(at=rig.now, event=p.Transcript("caller", "a table"), conn=1))
    rig.post(ports.FromModel(at=rig.now, event=p.Transcript("caller", " for two"), conn=1))
    assert [event.text for event in rig.published if isinstance(event, CallerPartial)] == ["a table", "a table for two"]



async def test_transcripts_are_filed_where_the_player_put_them() -> None:
    class Late(FakePlayer):
        def on_transcript(self, ev: p.Transcript, now: float) -> int:
            super().on_transcript(ev, now)
            return 2
    rig = CoreRig()
    player = rig.parts.player = Late()
    player.segment_now = 3
    rig.post(ports.FromModel(at=rig.now, event=p.Transcript("assistant", "late words"), conn=1))
    assert rig.core.utterances[2].text == "late words" and 3 not in rig.core.utterances
    said = p.Transcript("caller", "a table")                           # and the caller's words reach the player too
    rig.post(ports.FromModel(at=rig.now, event=said, conn=1))
    assert player.called("on_transcript")[-1][0] is said


async def test_one_stop_is_one_event_and_every_piece_renews_the_write_block() -> None:
    rig = CoreRig()
    script(rig.parts.oversight, on_caller_partial=(StopHeard("wait"),))
    told = 0
    for text in ("wait", " one", " more thing"):
        names = rig.post(ports.FromModel(at=rig.now, event=p.Transcript("caller", text), conn=1))
        told += names.count("Bridge.on_stop_phrase")
        assert ("player.close" in names) == (text == "wait")
    assert told == 3 and len([event for event in rig.published if isinstance(event, StopPhrase)]) == 1


async def test_a_hold_is_charged_to_the_reply_it_delayed() -> None:
    for next_starts_with in ("settled", "voice"):
        rig = CoreRig()
        player = rig.parts.player
        assert isinstance(player, FakePlayer)

        def tick(player: FakePlayer = player, rig: CoreRig = rig, **report: Any) -> None:
            player.report = PumpReport(20, False, report.pop("added_hold_ms", 0), **report)
            rig.tick()
        tick(added_hold_ms=640)                                        # late in a reply that has been timed
        if next_starts_with == "settled":
            script(rig.parts.floor, exchange_settled=True)
            tick()
            script(rig.parts.floor, exchange_settled=False)
        else:
            rig.post(ports.CallerVoice(at=rig.now, speaking=True))
            rig.post(ports.CallerVoice(at=rig.now, speaking=False, last_voiced_at=rig.now))
        rig.post(ports.FromModel(at=rig.now, event=p.Transcript("caller", "and on friday"), conn=1))
        tick(added_hold_ms=40, played_onset=1)
        rig.now += 1.0
        tick()
        assert [event.added_hold_ms for event in rig.published if isinstance(event, ReplyTimed)] == [40]


async def test_the_onset_of_the_voice_does_not_resolve_fresh_caller_words() -> None:
    rig = CoreRig()
    script(rig.parts.ledger, active=make_task())
    rig.post(ports.FromModel(at=rig.now, event=p.Transcript("caller", "actually friday"), conn=1))
    script(rig.parts.floor, state=make_floor(Floor.VOICE, turn="committed", model_speaking=True))
    assert "Delivery.fresh_words" not in rig.tick()
    script(rig.parts.floor, state=make_floor(Floor.QUIET, turn="committed"))
    rig.tick()
    assert calls_to(rig.parts.delivery, "fresh_words") == [("t1", False)]


async def test_the_floor_is_told_which_hand_offs_were_answered() -> None:
    rig = CoreRig()
    rig.core.submit(p.AnswerWork("op1", "w1", "done"))
    rig.core.submit(p.AnswerWorkBatch("op2", (p.AnswerWork("op3", "w2", "a"), p.AnswerWork("op4", "w3", "b"))))
    rig.core.submit(p.AppendFact("op5", "a fact"))
    rig.link.up = False                                                # what did not leave answered nothing
    rig.core.submit(p.AnswerWork("op6", "w4", "done"))
    assert [work_id for work_id, _ in calls_to(rig.parts.floor, "work_answered")] == ["w1", "w2", "w3"]
