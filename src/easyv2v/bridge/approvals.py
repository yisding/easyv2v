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

_REPLY = "approvals:reply"                                 # the window for a reply
_READ = "approvals:read"                                   # the reply may be complete by then
_FINISH_SPEAKING_S = 5.0                                   # a reply that began inside the window may still end after it
_TICK_S = 0.001                                            # less than this is a rounding error, not a wait
_DEFAULT_WINDOW_S = Question("").timeout_s                 # left at its default, BridgePolicy.question_timeout_s applies
_CAN_ASK = frozenset({TaskStatus.SETTLING, TaskStatus.RUNNING, TaskStatus.ASKING})


@dataclass(slots=True, eq=False)
class _Said:
    """A caller utterance that has ended. Its last words may still be on their way."""
    text: str
    voiced_at: float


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
    said: dict[float, _Said] = field(default_factory=dict)     # by the time it started
    words_at: float = float("-inf")                        # when the newest words came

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
        asked = self._open
        if asked is None:
            return False
        asked.words_at = now
        said = asked.said.get(started_at)
        if said is not None:                               # the end of an utterance whose sound ended before
            said.text += text
            self._judge(asked, now)
        elif asked.speaking_since is None:
            asked.speaking_since = started_at
        return True

    def on_utterance_end(self, text: str, started_at: float, now: float) -> bool:
        """True: consumed as a reply, or discarded because it began before the question was heard. Comes again for the same
        utterance when some of its words arrived after its sound had ended, with all of its text."""
        asked = self._open
        if asked is None:
            return False
        floor = self._runtime.floor()
        asked.speaking_since = None
        if started_at in asked.said:
            asked.said[started_at].text = text
        else:
            asked.said[started_at] = _Said(text, now if floor.caller_talking else now - floor.caller_quiet_s)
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
        if asked is None or asked.heard_at is None:
            return
        if name == _READ:
            self._judge(asked, now)
            return
        since = asked.speaking_since
        replying = (since is not None and since >= asked.heard_at) or self._reply_so_far(asked)
        if replying and not asked.extended:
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
        self._stop_waiting()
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
        """A no counts at once. Anything else is read when the caller has finished: the transcript lags the sound, and the
        words still missing may turn "yes" into "yes, cancel"."""
        text = self._reply_so_far(asked)
        if asked is not self._open or not text:
            return
        kind = self._read(asked, text)
        if kind != "no":
            if asked.speaking_since is not None:           # read again when that utterance ends
                return
            wait = self._until_complete(asked, now)
            if wait > _TICK_S:
                self._runtime.arm(_READ, wait)
                return
        if kind == "unclear" and asked.clarify > 0:
            asked.clarify -= 1
            self._put(asked)
        else:
            self._close(asked, Reply(kind, text))

    def _reply_so_far(self, asked: _Asked) -> str:
        """What the caller has said since the question was heard. Not what began too early, and not what the transcript puts
        where the caller's own audio was silent."""
        heard_at = asked.heard_at
        if heard_at is None:
            return ""
        said = [item.text.strip() for began, item in asked.said.items() if min(began, item.voiced_at) >= heard_at]
        return " ".join(text for text in said if words.normalise(text))

    def _until_complete(self, asked: _Asked, now: float) -> float:
        """How long until the caller has been quiet, and their transcript too, for as long as a write waits for."""
        floor = self._runtime.floor()
        quiet = 0.0 if floor.caller_talking else floor.caller_quiet_s
        return max(self._policy.write_quiet_ms / 1000 - quiet,
                   asked.words_at + self._row.behaviour.settle_quiet_ms.value / 1000 - now)

    def _read(self, asked: _Asked, text: str) -> Literal["yes", "no", "text", "unclear"]:
        if asked.question.kind == "open":
            return "text"
        verdict = words.reply_to(asked.text, text, self._language, self._policy.stop_phrases)
        return "unclear" if verdict == "yes" and self._says_more(asked, text) else verdict

    def _says_more(self, asked: _Asked, text: str) -> bool:
        """Does a yes ask something, or name what the question did not? "Yes, Thursday" is no yes to "Shall I book Friday?"."""
        rest = words.normalise(words.number_words_to_digits(text, self._language)).split()
        while rest and self._agrees(rest[:1]):
            rest = rest[1:]
        if words.trailing_question(" ".join(rest), self._language) is not None:
            return True
        asked_about = words.number_words_to_digits(" ".join((asked.text, *asked.values)), self._language)
        known = {word.removesuffix("'s") for word in words.normalise(asked_about).split()}
        return any(word.removesuffix("'s") not in known and words.has_content_word(word, self._language)
                   and not self._agrees([word]) and not self._part_of_a_yes(word, rest)
                   for word in words.key_words(text, self._language))

    def _agrees(self, some: Sequence[str]) -> bool:
        return words.yes_no(" ".join(some), self._language) == "yes"

    def _part_of_a_yes(self, word: str, said: list[str]) -> bool:
        """Is it in a short phrase that is a yes only with it ("of course", "that works")?"""
        for start in range(len(said)):
            for phrase in (said[start:start + 2], said[start:start + 3]):
                if word in phrase and self._agrees(phrase) and not self._agrees([other for other in phrase if other != word]):
                    return True
        return False

    def _close(self, asked: _Asked, reply: Reply) -> None:
        if asked in self._queue:
            self._queue.remove(asked)
        was_open = asked is self._open
        if was_open:
            self._open, self._replied = None, reply.kind if reply.kind in ("yes", "no", "text") else ""
            self._stop_waiting()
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

    def _stop_waiting(self) -> None:
        self._runtime.disarm(_REPLY)
        self._runtime.disarm(_READ)

    def _changed(self, asked: _Asked, why: str) -> None:
        record = self._ledger.get(asked.task_id)
        self._runtime.emit(TaskChanged(task=record, why=why, cause=asked.task_id))
        if self.on_asking is not None:
            self.on_asking(record, self._runtime.now)
