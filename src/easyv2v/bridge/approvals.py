"""Questions to the caller."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from easyv2v import text as words
from easyv2v.audio.formats import Clip
from easyv2v.brains.protocol import Question, Reply
from easyv2v.events import QuestionAnswered, QuestionAsked, TaskChanged
from easyv2v.prompts import text as wrap
from easyv2v.steering.directives import QuestionLine, Say, carries, conveys
from easyv2v.steering.receipts import ReceiptState
from easyv2v.types import TaskStatus

if TYPE_CHECKING:
    from easyv2v.bridge.ledger import TaskLedger
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.profiles import BridgePolicy
    from easyv2v.session.ports import Runtime
    from easyv2v.steering.receipts import Receipt
    from easyv2v.types import TaskRecord

_REPLY = "approvals:reply"
_YES_WORDS = 8                                             # a longer utterance is never a plain yes
_FINISH_SPEAKING_S = 5.0                                   # a reply that began inside the window may still end after it
_DEFAULT_WINDOW_S = Question("").timeout_s                 # left at its default, BridgePolicy.question_timeout_s applies
_CAN_ASK = frozenset({TaskStatus.SETTLING, TaskStatus.RUNNING, TaskStatus.ASKING})


@dataclass(slots=True, eq=False)
class _Asked:
    task_id: str
    revision: int
    question: Question
    values: tuple[str, ...]
    reply: asyncio.Future[Reply]
    clarify: int                                           # how many unclear replies may still be asked about
    reask: bool = True                                     # the one repeat of a question that was not heard
    receipt: Receipt | None = None
    heard_at: float | None = None
    speaking_since: float | None = None                    # start of a caller utterance that has not ended
    extended: bool = False
    said: list[tuple[str, float, float]] = field(default_factory=list)     # text, started at, last voiced at

    @property
    def text(self) -> str:
        return self.question.text.text if isinstance(self.question.text, Clip) else self.question.text


class Approvals:
    """Questions to the caller. One open at a time; others queue."""
    def __init__(self, ledger: TaskLedger, row: ModelRow, policy: BridgePolicy, language: str,
                 runtime: Runtime) -> None:
        self._ledger = ledger
        self._row = row
        self._policy = policy
        self._language = language
        self._runtime = runtime
        self._open: _Asked | None = None
        self._queue: deque[_Asked] = deque()
        self._replied = ""                                 # how the caller's words answered the question that closed last
        # Called with the task and the time after a question opened (status ASKING) and after it closed. The bridge
        # sets it, to pause the deadline and to answer an open provider call with a receipt.
        self.on_asking: Callable[[TaskRecord, float], object] | None = None

    async def ask(self, task_id: str, question: Question, *, values: Sequence[str] = ()) -> Reply:
        """`values`: the argument values in the question; ALL must be heard for the question to count as asked."""
        asked = _Asked(task_id, self._ledger.get(task_id).revision, question, tuple(values),
                       asyncio.get_running_loop().create_future(), question.clarify)
        self._queue.append(asked)
        self._open_next()
        try:
            return await asked.reply
        finally:
            if not asked.reply.done() or asked.reply.cancelled():      # the run was cancelled while it waited
                self._close(asked, Reply("superseded"))

    def on_caller_words(self, text: str, started_at: float, now: float) -> bool:
        """True while a question is open: the words are buffered, not forwarded."""
        if self._open is None:
            return False
        if self._open.speaking_since is None:
            self._open.speaking_since = started_at
        return True

    def on_utterance_end(self, text: str, started_at: float, now: float) -> bool:
        """True: consumed as a reply, or discarded because it began before the question was heard."""
        asked = self._open
        if asked is None:
            return False
        floor = self._runtime.floor()
        asked.speaking_since = None
        asked.said.append((text, started_at, now if floor.caller_talking else now - floor.caller_quiet_s))
        self._judge(asked, now)
        return True

    def on_key(self, key: str, now: float) -> None:
        """A key press is never an answer: approval by keypad is deferred (section 10, item 10)."""

    def on_receipt(self, receipt: Receipt, heard_at: float | None, now: float) -> None:
        """`heard_at`: when the transcript piece that completed the check was played."""
        asked = self._open
        if asked is None or receipt is not asked.receipt or asked.heard_at is not None or not receipt.settled:
            return
        if receipt.proven:
            effect = receipt.timing.effect if receipt.state is ReceiptState.ENFORCED else None      # a clip's end
            asked.heard_at = next((at for at in (heard_at, effect) if at is not None), now)
            self._runtime.arm(_REPLY, max(0.0, asked.heard_at + self._window(asked) - now))
            self._judge(asked, now)
        elif receipt.state is ReceiptState.SUPERSEDED or not self._ledger.is_current(asked.task_id, asked.revision):
            self._close(asked, Reply("superseded"))
        elif receipt.state is ReceiptState.LOST:           # asked again on the new link; this is not the one repeat
            self._put(asked)
        elif asked.reask and not (receipt.state is ReceiptState.REFUSED and receipt.directive.work_id is None):
            asked.reask = False
            self._put(asked, bound=receipt.state is not ReceiptState.REFUSED)
        else:
            self._close(asked, Reply("timeout"))

    def on_timer(self, name: str, now: float) -> None:
        asked = self._open
        if name != _REPLY or asked is None or asked.heard_at is None:
            return
        since = asked.speaking_since
        if since is not None and since >= asked.heard_at and not asked.extended:
            asked.extended = True
            self._runtime.arm(_REPLY, _FINISH_SPEAKING_S)
        else:
            self._close(asked, Reply("timeout"))

    def close_all(self, kind: Literal["superseded", "closed"], now: float) -> None:
        waiting, self._queue = list(self._queue), deque()
        for asked in ([] if self._open is None else [self._open]) + waiting:
            self._close(asked, Reply(kind))

    @property
    def open_question(self) -> str | None:
        """The text of the open question."""
        return None if self._open is None else self._open.text

    # ---- asking ----
    def _open_next(self) -> None:
        while self._open is None and self._queue:
            asked = self._queue.popleft()
            record = self._ledger.get(asked.task_id)
            if record.revision != asked.revision or record.status not in _CAN_ASK:
                self._close(asked, Reply("superseded"))
                continue
            self._open = asked
            self._ledger.set_status(asked.task_id, TaskStatus.ASKING, asking=asked.text)
            self._runtime.emit(QuestionAsked(task_id=asked.task_id, text=asked.text, cause=asked.task_id))
            self._changed(asked, "asking the caller")
            if self._open is asked:                        # the listener may have closed it
                self._put(asked)

    def _put(self, asked: _Asked, *, bound: bool = True) -> None:
        """Hand the question to the delivery engine, for the first time or again."""
        self._runtime.disarm(_REPLY)
        asked.heard_at, asked.extended = None, False
        asked.said.clear()
        line = asked.question.text
        if isinstance(line, Clip):
            receipt = self._runtime.issue(Say(line, task_id=asked.task_id, task_rev=asked.revision, source="runtime"))
        else:
            expect = (carries(asked.values, language=self._language) if asked.values
                      else conveys(line, language=self._language))
            receipt = self._runtime.issue(QuestionLine(
                wrap.question(asked.task_id, line), expect=expect, source="runtime", task_id=asked.task_id,
                task_rev=asked.revision, work_id=self._open_id(asked.task_id) if bound else None))
        asked.receipt = receipt
        receipt.on_settled(self._on_settled)

    def _on_settled(self, receipt: Receipt) -> None:
        """What the Core does not route here: a clip's receipt belongs to no owner, and a refusal is known at once."""
        if receipt.state is ReceiptState.REFUSED or isinstance(receipt.directive, Say):
            self.on_receipt(receipt, None, self._runtime.now)

    def _open_id(self, task_id: str) -> str | None:
        """The hand-off id a question may ride on. An open function call is answered with a receipt first (6.8)."""
        if self._row.capabilities.work != "delegation":
            return None
        owed = self._ledger.unanswered()
        return next((id for id in reversed(self._ledger.get(task_id).provider_ids) if id in owed), None)

    def _window(self, asked: _Asked) -> float:
        given = asked.question.timeout_s
        return self._policy.question_timeout_s if given == _DEFAULT_WINDOW_S else given

    # ---- the reply ----
    def _judge(self, asked: _Asked, now: float) -> None:
        while asked is self._open and asked.heard_at is not None and asked.said:
            text, started_at, voiced_at = asked.said.pop(0)
            if min(started_at, voiced_at) < asked.heard_at or not words.normalise(text):
                continue                                   # began too early, or the caller's own audio was silent
            kind = self._read(asked.question, text)
            if kind == "unclear" and asked.clarify > 0:
                asked.clarify -= 1
                self._put(asked)
            else:
                self._close(asked, Reply(kind, text))

    def _read(self, question: Question, text: str) -> Literal["yes", "no", "text", "unclear"]:
        if question.kind == "open":
            return "text"
        stop = words.stop_phrase(text, self._language, self._policy.stop_phrases)
        verdict = words.yes_no(text, self._language)
        if stop == "only":
            return "no"
        if verdict == "yes" and (stop != "none" or len(words.normalise(text).split()) > _YES_WORDS
                                 or words.trailing_question(text, self._language) is not None):
            return "unclear"
        return verdict

    def _close(self, asked: _Asked, reply: Reply) -> None:
        if asked in self._queue:
            self._queue.remove(asked)
        was_open = asked is self._open
        if was_open:
            self._open, self._replied = None, reply.kind if reply.kind in ("yes", "no", "text") else ""
            self._runtime.disarm(_REPLY)
            if asked.receipt is not None and asked.receipt.state is ReceiptState.HELD:
                asked.receipt.withdraw("the question was closed")
            if self._ledger.get(asked.task_id).status is TaskStatus.ASKING:
                self._ledger.set_status(asked.task_id, TaskStatus.RUNNING)
            self._runtime.emit(QuestionAnswered(task_id=asked.task_id, kind=reply.kind, words=reply.text,
                                                cause=asked.task_id))
        if not asked.reply.done():
            asked.reply.set_result(reply)
        if was_open:
            self._changed(asked, f"the question was closed: {reply.kind}")
            self._open_next()

    def _changed(self, asked: _Asked, why: str) -> None:
        record = self._ledger.get(asked.task_id)
        self._runtime.emit(TaskChanged(task=record, why=why, cause=asked.task_id))
        if self.on_asking is not None:
            self.on_asking(record, self._runtime.now)
