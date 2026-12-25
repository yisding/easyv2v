"""A bridge wired as a session wires it: real ledger, results, requests and recovery over a FakeRuntime, and an agent whose
runs the test finishes by hand. The gateway and the approvals are doubles, unless a test passes real ones."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import replace
from typing import Any, ClassVar

from easyv2v.brains.protocol import (
    Answer,
    BrainContext,
    BrainEvent,
    BrainInfo,
    BrainTask,
    Progress,
    ToolControl,
)
from easyv2v.bridge.approvals import Approvals
from easyv2v.bridge.bridge import Bridge
from easyv2v.bridge.gateway import Gateway
from easyv2v.bridge.ledger import TaskLedger
from easyv2v.bridge.recovery import Recovery
from easyv2v.bridge.request import RequestBuilder
from easyv2v.bridge.results import Results
from easyv2v.models.capabilities import ModelRow
from easyv2v.models.protocol import AnswerWork, AnswerWorkBatch, WorkCall, WorkWithdrawn
from easyv2v.profiles import BALANCED, BridgePolicy, Profile
from easyv2v.session.ports import BrainUpdate, Input, TimerFired, ToolDone
from easyv2v.steering.directives import AnswerLine, Directive, ProgressNote, StatusLine
from easyv2v.steering.receipts import ReceiptState
from easyv2v.steering.stages import StageMachine
from easyv2v.tools import ToolSpec
from easyv2v.types import Floor, TaskRecord
from easyv2v.view import ConversationView
from tests.support import (
    FakeReceipt,
    FakeRuntime,
    FakeToolGateway,
    assistant,
    caller,
    double,
    make_action,
    make_row,
)

BIDI, DUPLEX = "gemini/gemini-live-1", "gemini/gemini-live-duplex-1"


class ManualRun:
    """One run of the agent. It ends when the test says so."""
    def __init__(self, task: BrainTask, ctx: BrainContext) -> None:
        self.task = task
        self.ctx = ctx
        self.cancelled = False
        self.closed = False
        self._queue: asyncio.Queue[BrainEvent | Exception] = asyncio.Queue()

    def progress(self, text: str) -> None:
        self._queue.put_nowait(Progress(text))

    def answer(self, answer: str | Answer) -> None:
        self._queue.put_nowait(Answer(answer) if isinstance(answer, str) else answer)

    def fail(self, failure: Exception) -> None:
        self._queue.put_nowait(failure)

    async def events(self) -> AsyncIterator[BrainEvent]:
        try:
            while True:
                item = await self._queue.get()
                if isinstance(item, Exception):
                    raise item
                yield item
                if isinstance(item, Answer):
                    return
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            self.closed = True


class ManualAgent:
    """A Brain and its one BrainThread."""
    def __init__(self, *, steer: bool | None = None) -> None:
        self.info = BrainInfo(name="manual", tools=ToolControl.INTERCEPT, memory="thread", steer=steer is not None)
        self.takes_steer = bool(steer)
        self.runs: list[ManualRun] = []
        self.steered: list[BrainTask] = []
        self.overlapped = False
        self.closed = False

    async def open(self, conversation_id: str) -> ManualAgent:
        return self

    def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
        self.overlapped = self.overlapped or any(not run.closed for run in self.runs)
        self.runs.append(ManualRun(task, ctx))
        return self.runs[-1].events()

    async def steer(self, task: BrainTask) -> bool:
        self.steered.append(task)
        return self.takes_steer

    async def aclose(self) -> None:
        self.closed = True


class Rig:
    made: ClassVar[list[Rig]] = []                         # conftest.py ends what a test leaves running
    def __init__(self, row: ModelRow | str = "openai/gpt-live-1.2", *, agent: ManualAgent | None = None, no_agent: bool = False,
                 profile: Profile = BALANCED, policy: BridgePolicy | None = None, real_gateway: bool = False,
                 tools: Sequence[ToolSpec] = (), stage_allows: Callable[..., str | None] | None = None,
                 triage: Callable[[ConversationView], bool | Awaitable[bool]] | None = None,
                 speaker: Any = None) -> None:
        self.row = make_row(row) if isinstance(row, str) else row
        self.runtime = FakeRuntime(on_input=self._dispatch, speaker=speaker)
        self.agent = agent or ManualAgent()
        self.policy = policy or BridgePolicy()
        self.ledger = TaskLedger("c1")
        self.gateways: list[Any] = []                      # what for_task() returned, in order
        self.approvals: Approvals
        self.gateway: Gateway
        if real_gateway:
            stages = double(StageMachine, allows=stage_allows or (lambda *_: None), current=None, revision=0)
            self.approvals = Approvals(self.ledger, self.row, self.policy, "en", self.runtime)
            self.gateway = Gateway(self.ledger, stages, {}, {spec.name: spec for spec in tools}, self.row, profile, self.policy,
                                   self.approvals, None, self.runtime)
        else:
            self.approvals = double(Approvals, open_question=None)
            self.gateway = double(Gateway, for_task=self._for_task)
        self._tools = tools
        self.results = Results(self.ledger, self.row, profile, self.policy, self.runtime)
        self.requests = RequestBuilder(self.policy)
        self.bridge = Bridge(self.ledger, self.gateway, self.results, self.approvals, self.requests,
                             None if no_agent else self.agent, self.row, self.policy, self.runtime)
        self.recovery = Recovery(self.ledger, self.bridge, self.row, profile, "en", triage, self.runtime)
        self._calls = 0
        self.made.append(self)

    def _for_task(self, task_id: str, revision: int, origin: str = "agent") -> FakeToolGateway:
        made = FakeToolGateway(tools=self._tools)
        made.task_id, made.revision = task_id, revision    # type: ignore[attr-defined]
        self.gateways.append(made)
        return made

    def _dispatch(self, item: Input) -> None:
        """What the Core does with the inputs this package owns."""
        now = self.runtime.now
        if isinstance(item, BrainUpdate):
            self.bridge.on_brain_update(item.task_id, item.revision, item.update, now)
        elif isinstance(item, ToolDone):
            self.bridge.on_tool_done(item.task_id, item.call_id, now)
        elif isinstance(item, TimerFired):
            (self.approvals if item.name.startswith("approvals:") else self.bridge).on_timer(item.name, now)

    # ---- time ----
    @property
    def now(self) -> float:
        return self.runtime.now

    async def turn(self) -> None:
        """Let every task that can move do so."""
        for _ in range(25):
            await asyncio.sleep(0)
        assert not self.runtime.failures

    async def advance(self, seconds: float) -> None:
        self.runtime.advance(seconds)
        await self.turn()

    async def silence(self, seconds: float, *, step: float = 0.5, **floor: Any) -> None:
        """Time passes and nobody is audible. on_floor() is called after every step, as the Core does on a tick."""
        end = self.now + seconds
        while self.now < end - 1e-6:
            self.runtime.advance(min(step, end - self.now))
            old = self.runtime.floor()
            quiet = {"caller_quiet_s": old.caller_quiet_s + step, "voice_quiet_s": old.voice_quiet_s + step, **floor}
            self.floor(Floor.WORKING, **quiet)
            await self.turn()

    def floor(self, floor: Floor = Floor.WORKING, **changes: Any) -> None:
        self.gateway.on_floor(self.runtime.set_floor(floor, **changes), self.now)
        self.results.on_floor(self.runtime.floor(), self.now)

    # ---- the call ----
    def say(self, text: str, *, voiced: bool = True, started_at: float | None = None, end: bool = True,
            grow: bool = False) -> None:
        """Caller words arrive. `grow`: a later fragment of the turn that is already there."""
        self.runtime.set_floor(self.runtime.floor(), caller_quiet_s=0.0)
        view, at = self.runtime.view(), self.now if started_at is None else started_at
        turns = view.turns
        if grow:
            index = max(i for i, turn in enumerate(turns) if turn.who == "caller")
            grown = replace(turns[index], text=turns[index].text + text)
            turns = (*turns[:index], grown, *turns[index + 1:])
        else:
            turns = (*turns, caller(text, at))
        self.runtime.set_view(turns=turns, revision=view.revision + 1)
        if not self.approvals.on_caller_words(text, at, self.now):
            self.bridge.on_caller_words(text, at, voiced, self.now)
        if end:
            self.end_utterance(text, at)

    def end_utterance(self, text: str, started_at: float) -> None:
        if not self.approvals.on_utterance_end(text, started_at, self.now):
            self.bridge.on_utterance_end(text, started_at, self.now)

    def voice(self, text: str, *, heard: bool = True, **fields: Any) -> None:
        view = self.runtime.view()
        self.runtime.set_view(turns=(*view.turns, assistant(text, self.now, **fields)))
        self.recovery.on_voice_utterance(text, heard, self.now)

    def call(self, work_id: str = "", **fields: Any) -> str:
        """The voice model hands over."""
        self._calls += 1
        ev = WorkCall(**{"work_id": work_id or f"w{self._calls}", "kind": "handoff", **fields})
        self.recovery.covers(ev, self.now)
        self.bridge.on_work_call(ev, self.now)
        return ev.work_id

    def withdraw(self, *ids: str) -> None:
        self.bridge.on_work_withdrawn(WorkWithdrawn(ids), self.now)

    def caller_settled(self) -> None:
        self.recovery.on_caller_settled(self.runtime.view(), self.now)
        self.results.on_caller_turn(self.now)

    def exchange_settled(self) -> None:
        self.recovery.on_exchange_settled(self.runtime.view(), self.now)

    async def running(self, text: str = "Book me in on Thursday.") -> ManualRun:
        """The caller asks, the voice hands over, the agent runs."""
        self.say(text)
        self.call()
        await self.advance(0.4)
        return self.agent.runs[-1]

    def write(self, task_id: str = "t1", status: str = "ok", tool: str = "book_slot", **fields: Any) -> None:
        """The gateway records a write."""
        self.ledger.upsert_action(task_id, make_action(tool, status=status, **{
            "label": "booking the slot", "revision": self.ledger.get(task_id).revision, **fields}))

    # ---- what came out ----
    def task(self, id: str = "t1") -> TaskRecord:
        return self.ledger.get(id)

    def issued(self, kind: type[Directive]) -> list[Any]:
        """FakeReceipts whose `directive` is of this kind."""
        return [receipt for receipt in self.runtime.issued if type(receipt.directive) is kind]

    @property
    def answers(self) -> list[Any]:
        return self.issued(AnswerLine)

    @property
    def updates(self) -> list[Any]:
        return self.issued(StatusLine)

    @property
    def notes(self) -> list[Any]:
        return self.issued(ProgressNote)

    @property
    def works(self) -> list[AnswerWork]:
        """Every answer written directly, batches unpacked."""
        found: list[AnswerWork] = []
        for op in self.runtime.ops:
            found += op.answers if isinstance(op, AnswerWorkBatch) else [op] if isinstance(op, AnswerWork) else []
        return found

    def move(self, receipt: FakeReceipt, *states: ReceiptState, **timing: Any) -> None:
        """Move a receipt as the Core would: every change is reported to its owner."""
        for state in states:
            receipt.move(state, **timing)
            self.results.on_receipt(receipt, self.now)
