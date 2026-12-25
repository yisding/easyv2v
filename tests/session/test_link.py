"""The link supervisor: connecting, losing, resuming and replacing the provider session (6.9)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import MappingProxyType
from typing import Any

import pytest

from easyv2v import events as ev
from easyv2v._clock import now as loop_now
from easyv2v.errors import EasyV2VError, error
from easyv2v.models import protocol as p
from easyv2v.models.table import Resolved
from easyv2v.prompts import text as wrappers
from easyv2v.session.link import ANSWER_NOW, LINE_DROPPED, NO_GREETING, RETRY_S, SAY_AGAIN, LinkSupervisor
from easyv2v.session.ports import FromModel, Input, Parts, TimerFired
from easyv2v.steering.delivery import Pending
from easyv2v.steering.directives import (
    AnswerLine,
    Directive,
    Guide,
    HeardNote,
    IdleLine,
    Note,
    ProgressNote,
    ReofferLine,
    Say,
    StateCard,
    Tell,
    kind_of,
)
from easyv2v.steering.receipts import Evidence, EvidenceKind, Receipt, ReceiptBook, ReceiptState, Route
from easyv2v.steering.store import DesiredState, card_tag
from easyv2v.text import estimate_tokens
from easyv2v.types import Floor
from tests.session.kit import AckingModel, calling, codes
from tests.support.build import (
    BIDI,
    DUPLEX,
    LIVE,
    PCM24,
    TURN_BASED,
    assistant,
    caller,
    make_clip,
    make_floor,
    make_row,
    make_task,
)
from tests.support.double import calls_to, make_parts, script
from tests.support.model import StubLink, StubModel
from tests.support.runtime import FakeRuntime

pytestmark = [pytest.mark.usefixtures("stand_ins"), pytest.mark.virtual_time]

EMPTY = DesiredState(persona="You are a receptionist.", briefing="", language="en", stage="booking", stage_rev=1,
                     guidance="Book visits.", in_force=(), shared_facts={}, tools=(), agent_can=(), delegate_when=(),
                     dont_delegate_when=(), heard=(), open_tasks=())
VOICED = p.AudioOut(b"\1\1" * 480, 480, 0.25)


class LoopRuntime(FakeRuntime):
    """A FakeRuntime on the test's loop: `now` is the loop's time, timers fire, operations go to the link."""
    link: LinkSupervisor

    @property
    def now(self) -> float:
        return loop_now()

    @now.setter
    def now(self, value: float) -> None:
        pass

    def arm(self, name: str, delay_s: float) -> None:
        asyncio.get_running_loop().call_later(delay_s, lambda: self.post(TimerFired(at=loop_now(), name=name, token=0)))

    def submit(self, op: p.ModelOp) -> bool:
        return self.link.submit(op) and super().submit(op)


class Rig:
    """A supervisor in the place it has in a session: a small Core that routes inputs and ticks every 20 ms."""
    def __init__(self, name: str = LIVE, *, capabilities: dict[str, Any] | None = None, desired: DesiredState = EMPTY,
                 greeting: str | None = None, **behaviour: Any) -> None:
        row = make_row(name, capabilities=capabilities, **behaviour)
        self.model = StubModel(name, row=row)
        self.runtime = LoopRuntime(on_input=self.handle)
        self.book = ReceiptBook(self.runtime)
        self.parts: Parts = make_parts(self.runtime, row=row, receipts=self.book)
        self.book.in_force = lambda receipt_id: self.book.get(receipt_id)._lives
        script(self.parts.store, state_card=lambda desired: f"CARD {desired.stage} {len(desired.open_tasks)}")
        script(self.parts.ledger, active=None, unanswered=(), all=())
        script(self.parts.approvals, open_question=None)
        self.desired = desired
        self.fatal: list[EasyV2VError] = []
        self.link = LinkSupervisor(self.runtime, self.parts, Resolved(self.model, row, "normal", PCM24, PCM24, PCM24, PCM24),
                                   desired=lambda: self.desired, greeting=greeting, on_fatal=self.fatal.append)
        self.runtime.link = self.link
        self.stale: list[FromModel] = []
        self._ticking: asyncio.Task[None] | None = None

    def handle(self, item: Input) -> None:
        if isinstance(item, FromModel):
            if item.conn == self.link.conn:
                self.link.on_event(item.event, item.at)
            elif not self.link.on_standby(item.conn, item.event, item.at):
                self.stale.append(item)
        elif isinstance(item, TimerFired):
            self.link.on_timer(item.name, item.at)

    async def __aenter__(self) -> Rig:
        await self.link.start()
        self._ticking = asyncio.create_task(self._tick())
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._ticking is not None:
            self._ticking.cancel()
        await self.link.close(timeout_s=1.0)
        assert not self.runtime.failures

    async def _tick(self) -> None:
        while True:
            self.link.on_tick(loop_now())
            await asyncio.sleep(0.02)

    def hold_connects(self) -> asyncio.Event:
        """From here on a connect finishes only after the event was set."""
        release, connect = asyncio.Event(), self.model.connect

        async def held(*args: Any, **kwargs: Any) -> StubLink:
            await release.wait()
            return await connect(*args, **kwargs)
        self.model.connect = held  # type: ignore[method-assign]
        return release

    @property
    def provider(self) -> StubLink:
        return self.model.link

    def restored(self) -> list[str]:
        return [event.how for event in self.runtime.emitted(ev.LinkRestored)]

    def issue(self, directive: Directive, *evidence: EvidenceKind) -> Receipt:
        receipt = self.book.open(directive, self.runtime.plan_for(directive), loop_now())
        self.book.bind_ops(receipt.id, (f"op_{receipt.id}",))
        for kind in evidence:
            self.book.record(receipt.id, Evidence(kind, loop_now()))
        return receipt

    def busy(self) -> None:
        self.runtime.set_floor(Floor.VOICE)

    def quiet(self, **changes: Any) -> None:
        self.runtime.set_floor(Floor.QUIET, **changes)


def facts(link: StubLink) -> list[str]:
    return [op.text for op in link.ops if isinstance(op, p.AppendFact)]


# ---- connecting ------------------------------------------------------------------------------------------
async def test_link_retry_schedule_and_fatal_classes() -> None:
    refused = [error("E301", message="busy") for _ in RETRY_S]
    rig = Rig()                                            # the schedule: at once, 0.25, 0.5, 1, 2, 4 s, then E303
    rig.model.fail_connect = list(refused)
    times: list[float] = []
    connect = rig.model.connect

    async def timed(*args: Any, **kwargs: Any) -> StubLink:
        times.append(loop_now())
        return await connect(*args, **kwargs)
    rig.model.connect = timed  # type: ignore[method-assign]
    began = loop_now()
    with pytest.raises(EasyV2VError) as caught:
        await rig.link.start()
    assert caught.value.code == "EASYV2V_E303"
    assert [round(at - began, 2) for at in times] == [0, 0.25, 0.75, 1.75, 3.75, 7.75]

    for code in ("E302", "E304", "E201"):                  # these are never retried
        rig = Rig()
        rig.model.fail_connect = [error(code), error(code)]
        with pytest.raises(EasyV2VError) as caught:
            await rig.link.start()
        assert caught.value.code == f"EASYV2V_{code}" and len(rig.model.fail_connect) == 1

    async with Rig() as rig:                               # the same schedule after a loss; it ends in the session's end
        rig.model.fail_connect = list(refused)
        rig.provider.drop("network")
        await asyncio.sleep(7.5)
        assert not rig.link.up and not rig.fatal
        assert rig.link.submit(p.AppendFact("op_1", "x")) is False
        await asyncio.sleep(0.5)
        assert [exc.code for exc in rig.fatal] == ["EASYV2V_E303"]
        assert [event.fatal for event in rig.runtime.emitted(ev.Problem)] == [True]

    for kind, code in (("content", "E304"), ("refused", "E302"), ("expired", "E303")):
        async with Rig() as rig:                           # retry="never": over at once
            rig.provider.feed(p.Disconnected(kind, "no", "never"))  # type: ignore[arg-type]
            await asyncio.sleep(0.1)
            assert [exc.code for exc in rig.fatal] == [f"EASYV2V_{code}"] and len(rig.model.links) == 1

    async with Rig() as rig:                               # ten stable seconds give the budget back
        for stable, waited in ((1.0, 0.0), (1.0, 0.25), (1.0, 0.5), (11.0, 0.0)):
            await asyncio.sleep(stable)
            rig.provider.drop()
            await asyncio.sleep(waited - 0.05 if waited else 0.01)
            if waited:
                assert not rig.link.up
            await asyncio.sleep(0.1)
            assert rig.link.up, (stable, waited)
        assert rig.restored() == ["reseed"] * 4


async def test_no_audio_reaches_a_link_before_its_start_and_a_gap_is_not_replayed() -> None:
    async with Rig() as rig:
        rig.link.push_audio(b"one")
        rig.model.fail_connect = [error("E301"), error("E301")]
        rig.provider.drop()
        await asyncio.sleep(0.1)
        rig.link.push_audio(b"lost")
        await asyncio.sleep(1.0)
        rig.link.push_audio(b"two")
        assert [link.audio for link in rig.model.links] == [[b"one"], [b"two"]]
        assert LINE_DROPPED in rig.provider.setup.seed[-1].text
        [lost], [restored] = rig.runtime.emitted(ev.LinkLost), rig.runtime.emitted(ev.LinkRestored)
        assert lost.reason == "lost" and restored.gap_ms == pytest.approx(750, abs=1)


# ---- planned replacement -----------------------------------------------------------------------------------
async def test_planned_rollover_starts_at_switch_point_and_fences_standby() -> None:
    async with Rig() as rig:
        first = rig.provider
        first.feed(p.GoingAway(100.0, "expires"))
        rig.busy()
        await asyncio.sleep(20)                            # the window opened 10 s ago, but the voice is talking
        assert len(rig.model.links) == 1
        # started at the switch point; before it is ready the caller begins to speak
        release = rig.hold_connects()
        rig.quiet()
        await asyncio.sleep(0.05)
        rig.runtime.set_floor(Floor.CALLER)
        release.set()
        await asyncio.sleep(0.1)
        second = rig.provider
        assert second is not first and rig.link.conn == first.conn
        assert LINE_DROPPED not in second.setup.seed[-1].text and second.setup.seed[-1].text.endswith(NO_GREETING)
        # while it waits it is not the session
        second.feed(VOICED, p.WorkCall("w9", "handoff", None, {}, None))
        rig.link.push_audio(b"caller")
        await asyncio.sleep(0.1)
        assert rig.link.fenced_ms == 20 and rig.stale == []
        assert [(op.work_id, op.form, op.text) for op in second.ops if isinstance(op, p.AnswerWork)] == [
            ("w9", "silent", wrappers.NOTHING_ASKED)]
        assert first.audio == [b"caller"] and second.audio == [bytes(960)]
        # after 10 s without a switch point it is closed, and a fresh one is started at the next
        await asyncio.sleep(10)
        assert second.close_calls == 1 and rig.link.conn == first.conn
        rig.quiet()
        await asyncio.sleep(0.2)
        third = rig.provider
        assert third is not second and rig.link.conn == third.conn and first.close_calls == 1
        assert rig.restored() == ["rollover"] and rig.runtime.emitted(ev.LinkLost) == []
        assert rig.runtime.emitted(ev.LinkRestored)[0].gap_ms == 0


async def test_rollover_is_forced_before_the_session_expires() -> None:
    async with Rig() as rig:
        rig.busy()
        rig.provider.feed(p.GoingAway(100.0, "expires"))
        await asyncio.sleep(84.5)
        assert len(rig.model.links) == 1
        await asyncio.sleep(1.0)
        assert len(rig.model.links) == 2 and rig.link.conn == 2


@pytest.mark.parametrize("what", ["question", "write", "owed", "gate", "undecided", "model busy"])
async def test_not_a_switch_point(what: str) -> None:
    async with Rig() as rig:
        if what == "question":
            script(rig.parts.approvals, open_question=object())
        elif what == "write":
            script(rig.parts.ledger, active=make_task(), write_in_flight=True)
        else:
            changes: dict[str, dict[str, Any]] = {
                "owed": {"speech_owed": True}, "gate": {"gate": "exclusive"}, "undecided": {"turn": "undecided"},
                "model busy": {"model_idle": False}}
            rig.quiet(**changes[what])
        rig.provider.feed(p.GoingAway(60.0, "expires"))
        await asyncio.sleep(5)
        assert len(rig.model.links) == 1


async def test_standby_takes_over_when_the_live_link_dies() -> None:
    for ready in (True, False):                            # it is waiting, or still connecting
        async with Rig() as rig:
            release = rig.hold_connects()
            rig.quiet()
            rig.provider.feed(p.GoingAway(80.0, "expires"))
            await asyncio.sleep(0.05)
            rig.busy()
            if ready:
                release.set()
                await asyncio.sleep(0.05)
                assert len(rig.model.links) == 2
            assert rig.link.conn == 1
            rig.model.links[0].drop()
            await asyncio.sleep(0.05)
            release.set()
            await asyncio.sleep(0.05)
            assert rig.link.up and rig.link.conn == 2 and len(rig.model.links) == 2


async def test_speech_begun_before_the_installation_is_not_heard_half() -> None:
    async with Rig() as rig:
        release = rig.hold_connects()
        rig.quiet()
        rig.provider.feed(p.GoingAway(80.0, "expires"))
        await asyncio.sleep(0.05)
        rig.busy()
        release.set()
        await asyncio.sleep(0.05)
        rig.provider.feed(VOICED)                          # the standby link begins to talk
        await asyncio.sleep(0.01)
        rig.model.links[0].drop()                          # and has to be installed in the middle of it
        await asyncio.sleep(0.01)
        assert rig.link.conn == 2
        before = len(rig.runtime.posted)

        def heard() -> list[p.ModelEvent]:
            return [item.event for item in rig.runtime.posted[before:] if isinstance(item, FromModel) and item.conn == 2]
        rig.provider.feed(VOICED, p.Transcript("assistant", "half a sentence"))
        await asyncio.sleep(0.01)
        assert heard() == [] and rig.link.fenced_ms == 40
        await asyncio.sleep(2.0)                           # a pause: what comes now is a new utterance
        rig.provider.feed(VOICED)
        await asyncio.sleep(0.01)
        assert heard() == [VOICED]


async def test_failed_standby_leaves_the_call_alone() -> None:
    async with Rig() as rig:
        rig.quiet()
        rig.model.fail_connect = [error("E301"), error("E301")]
        rig.provider.feed(p.GoingAway(80.0, "expires"))
        await asyncio.sleep(3.0)
        assert rig.link.conn == 4 and not rig.fatal        # two attempts failed, the third was installed
        assert [event.code for event in rig.runtime.emitted(ev.Problem)] == ["rollover_failed"] * 2


async def test_rebase_returns_when_the_new_session_is_installed() -> None:
    async with Rig() as rig:
        rig.busy()
        done = asyncio.create_task(rig.link.rebase("app"))
        await asyncio.sleep(1.0)
        assert not done.done()
        rig.quiet()
        await asyncio.wait_for(done, 1.0)
        assert rig.link.conn == 2 and rig.restored() == ["rebase"]
    with pytest.raises(EasyV2VError):
        await rig.link.rebase("too late")


async def test_a_rebase_asked_for_while_the_link_is_down_is_not_satisfied_by_a_resume() -> None:
    async with Rig(BIDI) as rig:
        rig.quiet()
        rig.provider.feed(p.ResumeToken("h1"))
        await asyncio.sleep(0.05)
        release = rig.hold_connects()
        rig.provider.drop()
        await asyncio.sleep(0.05)
        done = asyncio.create_task(rig.link.rebase("app"))
        await asyncio.sleep(0.05)
        release.set()
        await asyncio.wait_for(done, 1.0)
        assert rig.restored() == ["resume", "rebase"] and rig.provider.setup.resume_token is None


async def test_a_failed_rebase_leaves_the_rollover_in_place() -> None:
    async with Rig() as rig:
        rig.quiet()
        rig.provider.feed(p.GoingAway(200.0, "expires"))
        await asyncio.sleep(0.05)
        rig.model.fail_connect = [error("E302")]
        with pytest.raises(EasyV2VError):
            await rig.link.rebase("app")
        assert rig.link.conn == 1 and not rig.fatal
        await asyncio.sleep(115)
        assert rig.restored() == ["rollover"]


# ---- what the new session knows -------------------------------------------------------------------------------
async def test_catch_up_fact_after_switch_and_resume() -> None:
    before = (caller("I need a visit", 1.0), assistant("Which day?", 3.0))
    # the turns heard between the snapshot and the switch are one note. On a quiet line this voice would read it out, so
    # the delivery engine finds its moment; and it fits one append with its wrapper
    rig = Rig(desired=replace(EMPTY, heard=before))
    connect = rig.model.connect

    async def while_connecting(*args: Any, **kwargs: Any) -> StubLink:
        link = await connect(*args, **kwargs)
        if kwargs["conn"] == 2:
            rig.desired = replace(rig.desired, heard=(*before, caller("word " * 180, 4.0), caller("On Thursday", 5.0),
                                                      assistant("Fine.", 6.0)))
        return link
    rig.model.connect = while_connecting  # type: ignore[method-assign]
    async with rig:
        rig.quiet()
        rig.provider.feed(p.GoingAway(80.0, "expires"))
        await asyncio.sleep(0.2)
        assert rig.link.conn == 2
        assert [turn.text for turn in rig.provider.setup.seed[:-1]] == ["I need a visit", "Which day?"]
        assert not facts(rig.provider), "nothing goes onto a quiet line"
        [note] = rig.runtime.issued                        # nothing but the conversation moved: no state card
        assert isinstance(note.directive, HeardNote) and note.directive.lifetime == "once"
        text = note.directive.text
        assert "On Thursday" in text and "Fine." in text and "Which day?" not in text
        assert estimate_tokens(text) <= 400
    # after a resume: everything since the handle was given
    rig = Rig(BIDI, desired=replace(EMPTY, heard=before))
    async with rig:
        rig.provider.feed(p.ResumeToken("h1"))
        await asyncio.sleep(0.05)
        rig.desired = replace(rig.desired, heard=(*before, caller("On Thursday", 5.0)))
        rig.provider.drop()
        await asyncio.sleep(0.1)
        assert rig.provider.setup.resume_token == "h1" and rig.restored() == ["resume"]
        [fact] = facts(rig.provider)
        assert "On Thursday" in fact and "I need a visit" not in fact


async def test_what_is_held_forgets_the_old_session() -> None:
    """A new session knows no hand-off of the old one, and its history has the turns of an earlier catch-up note."""
    async with Rig() as rig:
        rig.runtime.set_floor(Floor.CALLER)
        lines = (Tell("a slot opened"), ProgressNote("asking the clinic", work_id="w1", task_id="t1"),
                 HeardNote("Caller: On Thursday", key="catch_up", lifetime="once"))
        receipts = [rig.issue(line) for line in lines]
        script(rig.parts.delivery, pending=tuple(
            Pending(receipt.id, receipt.directive, receipt.plan, kind_of(receipt.directive), 0.0, 1) for receipt in receipts))
        await asyncio.sleep(3.0)
        rig.provider.drop()
        await asyncio.sleep(0.1)
        assert rig.restored() == ["reseed"]
        [(item,)] = calls_to(rig.parts.delivery, "offer")
        assert item.receipt_id == receipts[1].id and item.directive.work_id is None is receipts[1].directive.work_id
        assert item.issued_at == 0.0, "its longest wait began when it was issued"
        assert [receipt.state for receipt in receipts] == [ReceiptState.HELD, ReceiptState.HELD, ReceiptState.CANCELLED]


async def test_an_answer_that_only_its_call_could_carry_is_refused_after_a_loss() -> None:
    """The voice takes no text without an open call. What the planner refuses must not wait, or count as delivered: its
    owner is told, with the id, and may have speaker= say it."""
    async with Rig(DUPLEX) as rig:
        await asyncio.sleep(10)
        rig.runtime.set_floor(replace(make_floor(Floor.QUIET), voice_quiet_s=1000.0))
        answer = rig.issue(AnswerLine("Nine thirty.", work_id="w1", task_id="t1"), EvidenceKind.WRITTEN)
        script(rig.parts.ledger, all=(make_task("t1", offers=1),))
        rig.runtime.plan_for = lambda directive: replace(answer.plan, route=Route.REFUSED)
        rig.provider.drop()
        await asyncio.sleep(0.1)
        assert answer.state is ReceiptState.REFUSED and answer.directive.work_id == "w1"
        assert calls_to(rig.parts.delivery, "offer") == []


async def test_state_that_moved_while_the_link_was_prepared_is_sent() -> None:
    rig = Rig()
    connect = rig.model.connect

    async def while_connecting(*args: Any, **kwargs: Any) -> StubLink:
        link = await connect(*args, **kwargs)
        if kwargs["conn"] == 2:
            rig.desired = replace(rig.desired, stage="closing", stage_rev=2)
        return link
    rig.model.connect = while_connecting  # type: ignore[method-assign]
    async with rig:
        rig.quiet()
        rig.provider.feed(p.GoingAway(80.0, "expires"))
        await asyncio.sleep(0.2)
        [card] = rig.runtime.issued
        assert isinstance(card.directive, StateCard) and "closing" in card.directive.text


async def test_resume_token_none_keeps_last() -> None:
    async with Rig(BIDI) as rig:
        rig.provider.feed(p.ResumeToken("h1"), p.ResumeToken("h2"), p.ResumeToken(None))
        await asyncio.sleep(0.05)
        rig.provider.drop()
        await asyncio.sleep(11)
        assert rig.provider.setup.resume_token == "h2"
        # a handle that is refused is not tried again: a new session, at once
        rig.model.fail_connect = [error("E302", message="handle expired")]
        rig.provider.drop()
        await asyncio.sleep(0.05)
        assert rig.link.up and not rig.fatal
        assert rig.provider.setup.resume_token is None and rig.restored() == ["resume", "reseed"]


async def test_a_session_that_cannot_be_resumed_is_replaced_by_a_new_one() -> None:
    for resumable in (True, False):
        async with Rig(DUPLEX) as rig:
            rig.provider.feed(p.ResumeToken("r1"))
            await asyncio.sleep(0.05)
            rig.desired = replace(rig.desired, heard=(caller("On Thursday", 1.0),))
            rig.provider.feed(p.Disconnected("transient", "1007", "now", resumable=resumable))
            await asyncio.sleep(0.1)
            setup = rig.provider.setup
            assert setup.resume_token == ("r1" if resumable else None)
            assert [turn.text for turn in setup.seed] == ["On Thursday"]
            assert rig.restored() == ["resume" if resumable else "reseed"]


async def test_same_id_is_joined_again_for_a_minute_and_not_after_two_failures() -> None:
    async with Rig(DUPLEX) as rig:
        rig.provider.feed(p.ResumeToken("i1"))
        await asyncio.sleep(0.05)
        rig.provider.feed(p.GoingAway(0.0, "requires_reconnection"))
        await asyncio.sleep(1.0)
        assert len(rig.model.links) == 1                   # the old socket closes first
        rig.provider.drop("asked to reconnect")
        await asyncio.sleep(0.05)
        assert rig.provider.setup.resume_token == "i1" and rig.restored() == ["resume"]
        assert rig.runtime.emitted(ev.LinkLost) == []      # it was announced
        rig.model.fail_connect = [error("E301"), error("E301")]
        rig.provider.drop()
        await asyncio.sleep(2.0)
        assert rig.provider.setup.resume_token is None and rig.restored() == ["resume", "reseed"]


async def test_bidi_resume_resends_instructions() -> None:
    async with Rig(BIDI) as rig:
        rig.quiet()
        rig.provider.feed(p.ResumeToken("h1"))
        await asyncio.sleep(0.05)
        first = rig.provider
        rig.desired = replace(rig.desired, stage="closing", stage_rev=2, guidance="Say goodbye.",
                              tools=(p.ToolDecl("end", "Ends the call.", {}),))
        script(rig.parts.ledger, unanswered=("w1",))
        first.feed(p.GoingAway(20.0, "goAway"))
        await asyncio.sleep(5)
        assert first.close_calls == 0                      # an open call: not a moment to leave
        script(rig.parts.ledger, unanswered=())
        await asyncio.sleep(0.2)
        assert first.close_calls == 1 and rig.provider is not first
        assert rig.provider.setup.resume_token == "h1"
        sent = rig.provider.ops[0]
        assert isinstance(sent, p.ReplaceInstructions) and sent.tools == rig.desired.tools
        assert "Say goodbye." in sent.text or "closing" in sent.text
        assert calls_to(rig.parts.delivery, "replaced")
        # with an open call to the end it leaves a second before the provider does
        script(rig.parts.ledger, unanswered=("w1",))
        second = rig.provider
        second.feed(p.GoingAway(10.0, "goAway"))
        await asyncio.sleep(8.9)
        assert second.close_calls == 0
        await asyncio.sleep(0.3)
        assert second.close_calls == 1


async def test_seed_form_note_and_turn_limits_from_row() -> None:
    said = (caller("one", 1), assistant("two", 2, interrupted=True, unheard="and more"), caller("three", 3),
            replace(assistant("four", 4), who="app"), caller("five", 5))
    script_ = replace(EMPTY, heard=said)
    async with Rig(desired=script_) as rig:                # turns, as heard, with their roles
        seed = rig.provider.setup.seed
        assert [(turn.role, turn.text) for turn in seed] == [
            ("caller", "one"), ("assistant", "two [interrupted]"), ("caller", "three"), ("app", "four"), ("caller", "five")]
    async with Rig(desired=script_, capabilities={"seed_max_messages": 2, "seed_roles": frozenset({"caller", "assistant"})}
                   ) as rig:
        assert [(turn.role, turn.text) for turn in rig.provider.setup.seed] == [("assistant", "four"), ("caller", "five")]
    long = tuple(caller(f"{index} " + "word " * 40, index) for index in range(40))
    async with Rig(desired=replace(EMPTY, heard=long), capabilities={"seed_max_tokens": 300}) as rig:
        seed = rig.provider.setup.seed
        assert 0 < len(seed) < 40 and seed[-1].text == long[-1].text       # the newest that fit
        assert sum(estimate_tokens(turn.text) for turn in seed) <= 300
    # a row that accepts no model turns: the history is in the instructions, and one labelled caller turn points at it
    async with Rig(BIDI, desired=script_) as rig:
        [turn] = rig.provider.setup.seed
        assert turn.role == "caller" and rig.runtime.tag in turn.text
        assert "three" in rig.provider.setup.instructions and "two" in rig.provider.setup.instructions
    async with Rig(BIDI) as rig:
        assert rig.provider.setup.seed == ()


async def test_a_later_seed_ends_in_the_state_where_the_row_has_an_app_role() -> None:
    heard = tuple(caller(f"turn {index}", index) for index in range(200))
    async with Rig(desired=replace(EMPTY, heard=heard)) as rig:
        first = rig.provider.setup
        assert len(first.seed) == 128 and first.seed[-1].text == "turn 199"           # nothing is added yet
        rig.provider.drop()
        await asyncio.sleep(0.1)
        setup = rig.provider.setup
        assert setup.seed[-1] == p.SeedTurn(
            "app", f"{card_tag(rig.runtime.tag)}CARD booking 0 {LINE_DROPPED} {NO_GREETING}")
        assert len(setup.seed) == 128 and setup.seed[-2].text == "turn 199"
        assert setup.instructions == first.instructions and NO_GREETING not in setup.instructions
    # the message counts towards the token limit: an oversize seed would be refused
    async with Rig(desired=replace(EMPTY, heard=heard), capabilities={"seed_max_tokens": 300}) as rig:
        rig.provider.drop()
        await asyncio.sleep(0.1)
        seed = rig.provider.setup.seed
        assert len(seed) > 1 and seed[-1].role == "app" and sum(estimate_tokens(turn.text) for turn in seed) <= 300
    for name in (BIDI, DUPLEX):                            # no app role: the instructions carry it
        async with Rig(name, desired=replace(EMPTY, heard=heard)) as rig:
            rig.provider.drop()
            await asyncio.sleep(0.1)
            setup = rig.provider.setup
            assert setup.instructions.endswith(f"\n\nCARD booking 0\n\n{LINE_DROPPED}\n\n{NO_GREETING}")
            assert all(turn.role != "app" and "CARD" not in turn.text for turn in setup.seed)


async def test_every_session_is_set_up_in_the_language_of_the_call() -> None:
    digests: dict[str | None, list[str]] = {}
    for language in ("en", "de", None):
        async with Rig(desired=replace(EMPTY, language=language)) as rig:
            rig.provider.drop()
            await asyncio.sleep(0.1)
            assert [link.setup.language for link in rig.model.links] == [language, language]
            digests[language] = [data["digest"] for data in rig.runtime.journaled("setup")]
    assert digests["en"][0] != digests["de"][0] and digests["en"][1] != digests["de"][1]


async def test_only_the_first_session_may_greet() -> None:
    async with Rig(DUPLEX, greeting="Bright Dental, hello.") as rig:
        rig.model.links[0].drop()
        await asyncio.sleep(0.1)
        first, second = (link.setup.instructions for link in rig.model.links)
        assert "Bright Dental" in first and NO_GREETING not in first
        assert "Bright Dental" not in second and NO_GREETING in second and "CARD booking" in second


# ---- what was in flight ------------------------------------------------------------------------------------------
async def test_last_op_id_marked_refused_not_resent() -> None:
    async with Rig(BIDI) as rig:
        rig.quiet()
        receipt = rig.issue(Tell("a slot opened"), EvidenceKind.WRITTEN)
        rig.provider.drop("1007 invalid argument", last_op_id=f"op_{receipt.id}")
        await asyncio.sleep(0.1)
        assert receipt.state is ReceiptState.REFUSED and "1007" in receipt.why
        assert calls_to(rig.parts.delivery, "offer") == []
        assert len(rig.model.links) == 2 and rig.link.up


async def test_in_flight_outcomes_on_link_loss() -> None:
    written, acked = EvidenceKind.WRITTEN, EvidenceKind.ACKED
    async with Rig() as rig:
        rig.quiet(voice_quiet_s=5.0)
        await asyncio.sleep(10)
        held = rig.issue(Tell("held"))
        note, guide = rig.issue(Note("tier=gold"), written, acked), rig.issue(Guide("be brief"), written)
        once, once_acked = rig.issue(Note("x", lifetime="once"), written), rig.issue(Note("y", lifetime="once"), written, acked)
        tell = rig.issue(Tell("a slot opened"), written, acked)
        say = rig.issue(Say("Thank you.", exact="checked"), written)
        answer = rig.issue(AnswerLine("Nine thirty.", work_id="w1", work_name="ask", task_id="t1"), written)
        reoffered = rig.issue(ReofferLine("Nine thirty.", task_id="t2"), written)
        clip = rig.issue(Say(make_clip()))
        rig.book.record(clip.id, Evidence(written, loop_now()))
        script(rig.parts.ledger, all=(make_task("t1", offers=1), make_task("t2", offers=2)))
        rig.runtime.set_floor(replace(make_floor(Floor.QUIET), voice_quiet_s=1000.0))
        assert clip.state is ReceiptState.PLAYING
        rig.provider.drop()
        await asyncio.sleep(0.1)
        assert held.state is ReceiptState.HELD and held.attempts == 1
        for receipt in (note, guide):                      # the new session's prompt carries it
            assert receipt.state is ReceiptState.DELIVERED and "reseeded" in receipt.why
        assert once.state is ReceiptState.LOST and once_acked.state is ReceiptState.DELIVERED
        for receipt in (tell, say, answer):                # nobody began to say it: once more, on the same receipt
            assert receipt.state is ReceiptState.HELD and receipt.attempts == 2
        assert reoffered.state is ReceiptState.LOST        # that was the second try already
        assert clip.state is ReceiptState.PLAYING
        offered = [args[0] for args in calls_to(rig.parts.delivery, "offer")]
        assert [item.receipt_id for item in offered] == [tell.id, say.id, answer.id]
        assert offered[2].directive.work_id is None        # the provider's ids died with the link
        assert {args[0] for args in calls_to(rig.parts.verifier, "cancel")} >= {tell.id, say.id, answer.id}
        assert calls_to(rig.parts.verifier, "gap")[0][0] == "reconnect"
        assert calls_to(rig.parts.bridge, "on_link_replaced")
        # a second loss: the retry is used up
        for receipt in (tell, answer):
            rig.book.bind_ops(receipt.id, (f"op2_{receipt.id}",))
            rig.book.record(receipt.id, Evidence(written, loop_now()))
        rig.provider.drop()
        await asyncio.sleep(0.5)
        assert tell.state is ReceiptState.LOST and answer.state is ReceiptState.LOST

    async with Rig() as rig:                               # the voice began to talk after it was written: we cannot know
        await asyncio.sleep(10)
        tell = rig.issue(Tell("a slot opened"), written, acked)
        rig.busy()
        rig.provider.drop()
        await asyncio.sleep(0.1)
        assert tell.state is ReceiptState.LOST and calls_to(rig.parts.delivery, "offer") == []


async def test_an_answer_offered_twice_is_not_sent_a_third_time() -> None:
    async with Rig() as rig:
        await asyncio.sleep(10)
        rig.runtime.set_floor(replace(make_floor(Floor.QUIET), voice_quiet_s=1000.0))
        script(rig.parts.ledger, all=(make_task("t1", offers=2),))
        answer = rig.issue(AnswerLine("Nine thirty.", task_id="t1"), EvidenceKind.WRITTEN)
        rig.provider.drop()
        await asyncio.sleep(0.1)
        assert answer.state is ReceiptState.LOST


# ---- health --------------------------------------------------------------------------------------------------------
async def test_compaction_reasserts_state_card() -> None:
    async with Rig() as rig:
        rig.provider.feed(p.ContextUsage(0.5), p.ContextUsage(0.8), p.ContextUsage(0.65))
        await asyncio.sleep(0.05)
        assert rig.runtime.issued == []                    # a small dip is not a compaction
        rig.provider.feed(p.ContextUsage(0.45))
        await asyncio.sleep(0.05)
        [card] = rig.runtime.issued
        assert isinstance(card.directive, StateCard) and card.directive.text.startswith("CARD booking")
        assert rig.runtime.emitted(ev.ContextReasserted) == []             # it waits for the note slot
        card.move(ReceiptState.SENT)
        await asyncio.sleep(0.05)
        assert len(rig.runtime.emitted(ev.ContextReasserted)) == 1


async def test_no_reply_nudge_then_rebase() -> None:
    async with Rig(BIDI) as rig:
        rig.quiet(caller_rev=1)
        await asyncio.sleep(30)
        assert rig.runtime.issued == []                    # the caller has said nothing that needs a reply
        rig.quiet(caller_rev=2)
        await asyncio.sleep(9.9)
        assert rig.runtime.issued == []
        await asyncio.sleep(0.2)
        [nudge] = rig.runtime.issued
        assert isinstance(nudge.directive, IdleLine)
        assert nudge.directive.text == wrappers.nudge(rig.runtime.tag)
        await asyncio.sleep(10.1)
        assert [event.code for event in rig.runtime.emitted(ev.Problem)] == ["no_reply"]
        assert rig.link.conn == 2 and rig.restored() == ["rebase"]
        assert rig.provider.setup.resume_token is None

    async with Rig(BIDI) as rig:                           # an answer ends the wait
        rig.quiet(caller_rev=1)
        await asyncio.sleep(0.1)
        rig.quiet(caller_rev=2)
        await asyncio.sleep(5)
        rig.provider.feed(VOICED)
        await asyncio.sleep(20)
        assert rig.runtime.issued == []

    for changes in ({"work_open": True}, {"gate": "exclusive"}):           # a task or a clip explains the silence
        async with Rig(BIDI) as rig:
            rig.quiet(caller_rev=1)
            await asyncio.sleep(0.1)
            rig.quiet(caller_rev=2, **changes)
            await asyncio.sleep(30)
            assert rig.runtime.issued == []

    async with Rig(DUPLEX) as rig:                         # no text channel: no nudge
        rig.quiet(caller_rev=1)
        await asyncio.sleep(0.1)
        rig.quiet(caller_rev=2)
        await asyncio.sleep(10.3)
        assert rig.runtime.issued == [] and rig.restored() == ["rebase"]

    async with Rig(LIVE) as rig:                           # a row without the setting
        rig.quiet(caller_rev=1)
        await asyncio.sleep(0.1)
        rig.quiet(caller_rev=2)
        await asyncio.sleep(60)
        assert rig.runtime.issued == [] and len(rig.model.links) == 1


# ---- the end ----------------------------------------------------------------------------------------------------------
async def test_usage_is_the_last_total_of_every_session_and_confirmed_only_if_all_are() -> None:
    rig = Rig()
    async with rig:
        rig.provider.feed(p.Usage(MappingProxyType({"seconds": 10})), p.Usage(MappingProxyType({"seconds": 20})))
        await asyncio.sleep(0.05)
        rig.provider.drop()                                # nobody confirmed this one
        await asyncio.sleep(0.1)
        rig.provider.feed(p.Usage(MappingProxyType({"seconds": 5})))
        await asyncio.sleep(0.05)
        assert rig.link.usage == {"seconds": 25.0}
        assert await rig.link.close(timeout_s=5.0) is False
    last = {data["conn"]: (data["totals"], data["confirmed"]) for data in rig.runtime.journaled("usage")}
    assert last == {1: ({"seconds": 20}, False), 2: ({"seconds": 5}, True)}
    rig = Rig()
    await rig.link.start()
    assert await rig.link.close(timeout_s=5.0) is True


async def test_close_during_a_reconnect_leaves_no_session_open() -> None:
    rig = Rig()
    async with rig:
        release = rig.hold_connects()
        rig.provider.drop()
        await asyncio.sleep(0.1)
        await rig.link.close(timeout_s=1.0)
        release.set()
        await asyncio.sleep(2.0)
    assert all(link.close_calls or link._ended for link in rig.model.links) and not rig.link.up


async def test_wire_records_carry_the_providers_message_name() -> None:
    async with Rig() as rig:
        rig.provider.tap("out", {"type": "session.start", "x": 1})
        rig.provider.tap("in", {"serverContent": {"turnComplete": True}})
        rig.provider.tap("in", {"event_type": "output.audio.start", "type": "other"})
        assert [data["type"] for data in rig.runtime.journaled("wire_out")] == ["session.start"]
        assert [data["type"] for data in rig.runtime.journaled("wire_in")] == ["serverContent", "output.audio.start"]


async def test_an_unsupported_operation_is_reported_and_does_not_end_the_step() -> None:
    async with Rig(TURN_BASED) as rig:
        rig.provider.refuses = (p.AppendRule,)
        assert rig.link.submit(p.AppendRule("op_1", "x")) is False
        assert [event.code for event in rig.runtime.emitted(ev.Problem)] == ["EASYV2V_E402"]


# ---- a reply that is owed --------------------------------------------------------------------------------------
LONG = "we are open from nine to five every weekday and from ten to four on a saturday " * 5


async def test_an_answer_that_comes_before_the_transcript_is_an_answer() -> None:
    """The whole reply arrives at once; the words it answers, and the end of their sound, arrive after it."""
    async with calling(BIDI) as call:
        for reply, voice_first in ((LONG, False), ("we are open", False), ("we are open", True)):
            call.caller.starts()
            await asyncio.sleep(0.8)
            if not voice_first:
                call.caller.stops()
                await asyncio.sleep(0.3)
            call.voice.say(reply)
            await asyncio.sleep(0.3)
            call.caller.words("when are you open")
            if voice_first:
                call.caller.stops()
            await asyncio.sleep(40.0)
            assert len(call.model.links) == 1 and not call.ops(p.RequestSpeech) and not codes(call)


async def test_words_after_an_answer_are_owed_one_of_their_own() -> None:
    async with calling(BIDI) as call:
        await call.caller.says("when are you open")
        call.voice.say("from nine to five")
        await asyncio.sleep(4.0)
        await call.caller.says("and on sunday")
        await asyncio.sleep(9.0)
        assert not call.ops(p.RequestSpeech)
        await asyncio.sleep(2.0)
        assert len(call.ops(p.RequestSpeech)) == 1 and len(call.model.links) == 1
        await asyncio.sleep(11.0)
        assert len(call.model.links) == 2


@pytest.mark.parametrize("row", [LIVE, BIDI, DUPLEX])
async def test_words_that_a_lost_link_took_along_get_their_reply(row: str) -> None:
    async with calling(row) as call:
        await call.caller.says("please cancel order forty two")
        await asyncio.sleep(0.2)
        call.link.feed(p.Disconnected("transient", "x", "now"))
        await call.until(lambda: len(call.model.links) == 2)
        await asyncio.sleep(3.0)
        asked = [op.text for op in (*call.ops(p.RequestSpeech), *call.ops(p.AppendRule)) if "waiting for your reply" in op.text]
        if row == DUPLEX:                                      # takes no request to speak: its prompt says it
            assert not asked and ANSWER_NOW in str(call.link.setup)
        else:
            assert len(asked) == 1


async def test_a_lost_link_owes_nothing_after_an_answer_or_to_a_caller_who_talks() -> None:
    async with calling(BIDI) as call:
        await call.caller.says("when are you open")
        call.voice.say("from nine to five")
        await asyncio.sleep(3.0)
        call.link.feed(p.Disconnected("transient", "x", "now"))
        await call.until(lambda: len(call.model.links) == 2)
        call.caller.starts()
        await asyncio.sleep(0.5)
        call.caller.words("and on")
        call.link.feed(p.Disconnected("transient", "x", "now"))
        await call.until(lambda: len(call.model.links) == 3)
        await asyncio.sleep(4.0)
        assert not call.ops(p.RequestSpeech)
        assert not any(ANSWER_NOW in str(link.setup) for link in call.model.links)


async def test_words_after_a_resume_token_are_told_to_the_resumed_session() -> None:
    async with calling(BIDI) as call:
        await call.caller.says("hello there")
        call.voice.say("what can I do")
        await asyncio.sleep(3.0)
        call.caller.starts()
        await asyncio.sleep(0.4)
        call.caller.words("I want to")
        call.link.feed(p.ResumeToken("tok"))                   # in the middle of the caller's turn
        await asyncio.sleep(0.4)
        call.caller.words(" cancel order forty two")
        call.caller.stops()
        call.link.feed(p.Disconnected("transient", "x", "now"))
        await call.until(lambda: len(call.model.links) == 2)
        await asyncio.sleep(2.0)
        assert call.link.setup.resume_token == "tok"
        told = " ".join(op.text for op in call.link.ops if isinstance(op, p.AppendFact))
        assert "forty two" in told and "hello there" not in told


def asks(call: Any) -> list[str]:
    """The requests to answer the caller that reached a model."""
    return [op.text for op in (*call.ops(p.RequestSpeech), *call.ops(p.AppendRule)) if "waiting for your reply" in op.text]


@pytest.mark.parametrize("row", [LIVE, BIDI])
async def test_a_reply_that_comes_first_leaves_nothing_to_ask_for(row: str) -> None:
    """From the new session by itself, to the caller's second try, or as a line of the app that was waiting."""
    for how in ("by itself", "asked again", "a tell"):
        async with calling(row) as call:
            call.link.feed(p.ResumeToken("tok"))
            await call.caller.says("please cancel order forty two")
            if how == "a tell":
                call.session.steer.tell("Order forty two is cancelled.")
            await asyncio.sleep(0.2)
            call.link.feed(p.Disconnected("transient", "x", "now"))
            await call.until(lambda: len(call.model.links) == 2)
            await asyncio.sleep(0.6)
            if how == "asked again":
                await call.caller.says("hello please cancel order forty two")
                await asyncio.sleep(0.5)
            elif how == "a tell":
                await call.until(lambda: any("is cancelled" in getattr(op, "text", "") for op in call.link.ops))
                await asyncio.sleep(1.0)
            call.voice.say("sure order forty two is cancelled")
            await asyncio.sleep(8.0)
            assert not asks(call) and len(call.model.links) == 2, how


@pytest.mark.parametrize("row", [LIVE, BIDI])
async def test_nobody_is_asked_to_repeat_what_the_agent_works_on(row: str) -> None:
    requests: list[str] = []

    async def agent(request: str) -> str:
        requests.append(request)
        if len(requests) == 1:
            return "Which day would you like?"
        await asyncio.sleep(4.0)
        return "Friday at nine is free."
    async with calling(row, agent=agent, agent_can=["book visits"]) as call:
        await call.caller.says("i want to book a visit")
        call.link.feed(p.WorkCall("w1", "handoff"))
        await call.until(lambda: any("Which day" in str(op) for op in call.link.ops))
        await asyncio.sleep(0.5)
        call.voice.say("which day would you like")
        await asyncio.sleep(4.0)
        await call.caller.says("friday morning")
        await asyncio.sleep(0.2)
        call.link.feed(p.Disconnected("transient", "x", "now"))
        await call.until(lambda: any("Friday at nine" in str(op) for op in call.link.ops))
        assert len(requests) == 2
        await asyncio.sleep(0.5)
        call.voice.say("friday at nine is free")
        await asyncio.sleep(8.0)
        assert not asks(call)


class SlowModel(AckingModel):
    """Every connection after the first takes 0.8 s."""
    async def connect(self, setup: p.SessionSetup, *, tap: p.WireTap, conn: int) -> StubLink:
        await asyncio.sleep(0.8 if conn > 1 else 0.0)
        return await super().connect(setup, tap=tap, conn=conn)


@pytest.mark.parametrize("ready", [True, False])
async def test_a_loss_during_a_planned_rollover_keeps_the_owed_reply(ready: bool) -> None:
    async with calling(LIVE, model=SlowModel(row=make_row(LIVE))) as call:
        old = call.link
        old.feed(p.GoingAway(80.0, "expires"))
        await asyncio.sleep(0.4)
        call.caller.starts()                                   # no switch point any more
        await asyncio.sleep(1.0 if ready else 0.2)
        old.caller_says("please cancel order forty two")
        call.caller.stops()
        old.feed(p.Disconnected("transient", "x", "now"))
        await asyncio.sleep(5.0)
        assert len(call.model.links) == 2 and [event.how for event in call.got(ev.LinkRestored)] == ["rollover"]
        assert len(asks(call)) == 1


async def test_a_session_that_owes_a_reply_is_not_replaced() -> None:
    async with calling(LIVE) as call:
        call.caller.starts()
        await asyncio.sleep(0.5)
        call.link.feed(p.GoingAway(80.0, "expires"))
        call.caller.words("please cancel order forty two")
        await asyncio.sleep(0.1)
        call.caller.stops()
        await asyncio.sleep(6.0)                               # a slow model
        assert len(call.model.links) == 1
        call.voice.say("order forty two is cancelled")
        await asyncio.sleep(4.0)
        assert len(call.model.links) == 2 and not asks(call)
    async with calling(LIVE) as call:                          # words that need no reply hold it up for ten seconds only
        call.link.feed(p.GoingAway(80.0, "expires"))
        await call.caller.says("okay that is all")
        await asyncio.sleep(9.0)
        assert len(call.model.links) == 1
        await asyncio.sleep(2.0)
        assert len(call.model.links) == 2 and not asks(call)


@pytest.mark.parametrize("row", [LIVE, BIDI, DUPLEX])
@pytest.mark.parametrize("in_the_gap", [True, False])
async def test_words_without_a_transcript_are_owed_a_reply(row: str, in_the_gap: bool) -> None:
    async with calling(row, model=SlowModel(row=make_row(row))) as call:
        await call.caller.says("hello there how are you")
        await asyncio.sleep(0.5)
        call.voice.say("fine thanks")
        await asyncio.sleep(4.0)
        call.caller.starts()
        await asyncio.sleep(1.5)
        if not in_the_gap:
            call.caller.stops()
            await asyncio.sleep(0.2)                           # its transcript is still on the way
        call.link.feed(p.Disconnected("transient", "x", "now"))
        await asyncio.sleep(0.4)
        if in_the_gap:
            call.caller.stops()
        await asyncio.sleep(4.0)
        assert len(call.model.links) == 2
        if row == DUPLEX:
            assert ANSWER_NOW in str(call.link.setup)
        else:
            assert [text.endswith(SAY_AGAIN) for text in asks(call)] == [True]


async def test_a_reply_that_the_loss_cut_off_is_still_owed() -> None:
    async with calling(LIVE) as call:
        await call.caller.says("please cancel order forty two")
        await asyncio.sleep(0.5)
        call.voice.say("sure i can do that for you let me see")
        await asyncio.sleep(1.0)
        call.voice.shut_up(at_once=True)
        call.link.feed(p.Disconnected("transient", "x", "now"))
        await call.until(lambda: len(call.model.links) == 2)
        assert call.link.setup.seed[-2].text.startswith("sure") and call.link.setup.seed[-2].text.endswith("[interrupted]")
        await asyncio.sleep(3.0)
        assert len(asks(call)) == 1 and call.got(ev.AssistantSaid)[-1].interrupted
        call.voice.say("order forty two is cancelled")
        await asyncio.sleep(4.0)
        assert not call.got(ev.AssistantSaid)[-1].interrupted
        call.link.feed(p.Disconnected("transient", "x", "now"))       # after a whole reply nothing is owed
        await asyncio.sleep(4.0)
        assert len(asks(call)) == 1


async def test_a_greeting_that_the_loss_cut_off_is_not_a_reply() -> None:
    async with calling(LIVE) as call:
        call.voice.say("welcome to bright dental how can i help you today")
        await asyncio.sleep(1.0)
        call.voice.shut_up(at_once=True)
        call.link.feed(p.Disconnected("transient", "x", "now"))
        await asyncio.sleep(12.0)
        assert not asks(call)
