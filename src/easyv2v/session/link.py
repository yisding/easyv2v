"""Keeps one provider connection up, and replaces it when needed (6.9)."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from easyv2v._clock import now as loop_now
from easyv2v.audio.pcm import silence
from easyv2v.errors import EasyV2VError, error
from easyv2v.events import ContextReasserted, LinkLost, LinkRestored, Problem, ProviderNotice
from easyv2v.models.protocol import (
    AnswerWork,
    AppendFact,
    AudioOut,
    ContextUsage,
    Disconnected,
    GenerationEnded,
    GoingAway,
    Notice,
    ReplaceInstructions,
    ReplaceTools,
    ResumeToken,
    SeedTurn,
    Transcript,
    Usage,
    WorkCall,
)
from easyv2v.models.socket import SocketClosed
from easyv2v.prompts import text as wrappers
from easyv2v.prompts.voice import compose
from easyv2v.session.ports import FromModel, LinkChanged
from easyv2v.steering.delivery import Pending
from easyv2v.steering.directives import HeardNote, IdleLine, Kind, ReofferLine, StateCard, kind_of
from easyv2v.steering.receipts import Evidence, EvidenceKind, ReceiptState, Route
from easyv2v.steering.store import card_tag
from easyv2v.text import estimate_tokens
from easyv2v.types import Floor, Strength

if TYPE_CHECKING:
    from easyv2v.models.capabilities import Channel
    from easyv2v.models.protocol import ModelEvent, ModelLink, ModelOp, SessionSetup, WireTap
    from easyv2v.models.table import Resolved
    from easyv2v.session.ports import Parts, Runtime
    from easyv2v.steering.receipts import Receipt
    from easyv2v.steering.store import DesiredState
    from easyv2v.types import FloorState, Turn

RETRY_S = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)        # the wait before each attempt; then E303
STABLE_S = 10.0                                  # a link that lived this long gives the retry budget back
WINDOW_S, FORCE_S = 90.0, 15.0                   # a planned rollover starts and is forced this long before expiry
CUTOVER_S = 1.0                                  # the same where two sessions may not overlap: forced this long before
STANDBY_S = 10.0                                 # a standby link waits this long for a switch point, then is replaced
REBASE_WAIT_S = 10.0                             # rebase() waits this long for a switch point, then does without
SAME_ID_S = 60.0                                 # an interaction can be joined again for this long
QUIET_S = 0.3                                    # a switch point needs both sides quiet this long
COMPACTED = 0.2                                  # usage_ratio fell by this much: the provider compacted its context
LATE_WORDS_S = 5.0                               # words this long after the caller's last sound are not the words of that sound
OWED_S = 10.0                                    # words that a model left unanswered this long needed no reply
_CATCH_UP, _CATCH_UP_TOKENS = "catch_up", 400        # the key of the note, and its size with its wrapper
_NO_REPLY = "no_reply"                               # the reason of the rebase that a silent model gets

NO_GREETING = "Do not greet. Say nothing until the caller speaks or a result arrives."
LINE_DROPPED = "The line dropped for a moment; the caller's last words may be missing."
SAY_AGAIN = "The line dropped for a moment: if you did not get their last words, ask the caller to repeat them."
ANSWER_NOW = "Do not greet. The caller is waiting for your reply: answer their last words now, or ask them to repeat them."
_SPOKEN = (Kind.TELL, Kind.SAY, Kind.ANSWER, Kind.QUESTION, Kind.STATUS)
_TRANSIENT = ("EASYV2V_E301", "EASYV2V_E303")    # connect() errors that are worth another attempt


@dataclass(slots=True, eq=False)
class _Slot:
    """One provider session: the live one, the standby one, or one that is being closed."""
    conn: int
    link: ModelLink
    setup: SessionSetup
    resumed: bool
    heard: tuple[Turn, ...]                      # DesiredState.heard as this session already knows it
    shape: object                                # what else its prompt was built from
    silence: bytes
    ready_at: float = 0.0
    voiced_at: float | None = None               # its last voiced audio before it was installed
    muted: bool = False                          # installed while finishing speech of its own: drop that
    early: list[tuple[ModelEvent, float]] = field(default_factory=list)      # health events for after the installation
    usage: Mapping[str, float] = field(default_factory=dict)
    confirmed: bool = False
    accounted: bool = False
    reading: bool = False
    finished: bool = False                       # its Disconnected was read
    ended: asyncio.Event = field(default_factory=asyncio.Event)              # its reader has stopped, for whatever reason


@dataclass(frozen=True, slots=True)
class _Planned:
    """A replacement that waits for a switch point."""
    how: Literal["rollover", "rebase"]
    reason: str
    opens_at: float
    force_at: float


class LinkSupervisor:
    """Connects, retries and replaces the provider session.

    runtime, parts: the session's. resolved: what resolve() returned; its setup() builds every SessionSetup. desired: the
    current DesiredState. greeting: put into the first prompt (compose() uses it only where nothing can be said later).
    on_fatal: called once, inside a step, when the call cannot go on (E302, E303, E304); the session then stops.

    It spawns its tasks under names that begin with "link:" and arms the timer "link:ready"; the Core routes that to
    on_timer. When a new link is installed it settles what was in flight, tells the bridge (on_link_replaced), sends the
    catch-up and posts LinkChanged(up=True). After a loss it posts LinkChanged(up=False). Both are for information."""

    def __init__(self, runtime: Runtime, parts: Parts, resolved: Resolved, *, desired: Callable[[], DesiredState],
                 has_agent: bool = False, greeting: str | None = None, voice: str | None = None,
                 extra: Mapping[str, Any] | None = None, on_fatal: Callable[[EasyV2VError], object] | None = None) -> None:
        self._runtime, self._parts, self._resolved, self._desired = runtime, parts, resolved, desired
        self._has_agent, self._greeting, self._voice, self._extra = has_agent, greeting, voice, extra
        self._on_fatal = on_fatal
        self._caps, self._behaviour = resolved.row.capabilities, resolved.row.behaviour
        self.conn = 0                                    # the installed link's number, and the last one's while none is up
        self._live: _Slot | None = None
        self._standby: _Slot | None = None
        self._slots: list[_Slot] = []                    # every session so far, for the usage
        self._last_conn = 0
        self._arrived: _Slot | EasyV2VError | None = None
        self._connecting: Literal["", "live", "standby"] = ""    # what the connect under way is for
        self._closing = False
        self._fatal_error: EasyV2VError | None = None
        # retry
        self._attempt = 0
        self._installed_at = 0.0
        self._lost_at: float | None = None
        # resume
        self._token: str | None = None                   # the newest one that was not None
        self._token_heard: tuple[Turn, ...] = ()
        self._token_failures = 0
        # planned replacement
        self._planned: _Planned | None = None
        self._postponed: _Planned | None = None          # the rollover that a rebase will make unnecessary, if it works
        self._not_before = 0.0                           # after a failed standby
        self._standby_failures = 0
        self._close_expected = False                     # same_id rows: the provider will close, then we join again
        self._waiting: list[asyncio.Future[None]] = []   # callers of rebase()
        # health
        self._ratio: float | None = None
        self._card: Receipt | None = None                # the state card sent after a compaction
        self._caller_rev: int | None = None
        self._caller_on = False
        self._words_from = 0.0                           # when the caller's newest utterance began
        self._owed_since: float | None = None            # the caller said something and nothing came back
        self._nudged = False
        self._nudge: Receipt | None = None
        self._ask = False                                # this session took over an owed reply: ask for it once
        self._last_try = False                           # ... and leave it at that
        self.fenced_ms = 0                               # audio of links that were not (yet) the session; never played

    # ---- what the session uses ----
    @property
    def up(self) -> bool:
        return self._live is not None and not self._closing

    @property
    def usage(self) -> Mapping[str, float]:
        """The provider's own totals, summed over the sessions of this call."""
        total: dict[str, float] = {}
        for slot in self._slots:
            for name, value in slot.usage.items():
                total[name] = total.get(name, 0.0) + value
        return total

    def prepare(self) -> SessionSetup:
        """The setup of the first session, checked. Its digest belongs in the journal header."""
        return self._setup(self._desired(), None, first=True, dropped=False)

    async def start(self) -> None:
        """Connect. Returns after the provider's start ack; raises a coded error when there will be no session."""
        slot = await self._attempts(first=True)
        self._install(slot, loop_now(), first=True)

    def submit(self, op: ModelOp) -> bool:
        if self._live is None:
            return False
        try:
            self._live.link.submit(op)
        except EasyV2VError as exc:                      # E402: a bug above this layer; never silent, never fatal
            self._runtime.emit(Problem(code=exc.code, message=exc.message, fatal=False))
            return False
        return True

    def push_audio(self, frame: bytes) -> None:
        """One uplink frame. With no link it is dropped, never kept: the gap is not replayed in a burst."""
        if self._live is not None:
            self._live.link.push_audio(frame)
        if self._standby is not None:
            self._standby.link.push_audio(self._standby.silence)

    async def rebase(self, reason: str) -> None:
        """A new provider session built from the desired state, at the next switch point. Returns once it is installed."""
        if self._closing or self._fatal_error is not None:
            raise self._fatal_error or error("E408", message="the session has closed")
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiting.append(done)
        self.begin_rebase(reason)
        await done

    def begin_rebase(self, reason: str, *, at_once: bool = False) -> None:
        """The same from synchronous code. at_once: do not wait for a switch point (a model that will not stop)."""
        now = self._runtime.now
        if self._planned is not None and self._planned.how == "rollover":
            self._postponed = self._planned
        self._planned = _Planned("rebase", reason, now, now if at_once else now + REBASE_WAIT_S)
        self._not_before = now
        self._advance(now)

    async def close(self, *, timeout_s: float) -> bool:
        """End every session. True if the provider confirmed the usage of all of them."""
        self._closing = True
        self._planned = None
        self._runtime.cancel("link:connect")
        late = self._arrived if isinstance(self._arrived, _Slot) else None
        self._arrived = None
        if late is not None:                             # connected, but its step never came: nobody reads its events
            self._start_reader(late)
        open_slots = [slot for slot in self._slots if not slot.finished]
        if open_slots:
            await asyncio.gather(*(self._end(slot, timeout_s) for slot in open_slots), return_exceptions=True)
        self._live = self._standby = None
        for slot in self._slots:
            self._account(slot)
        self._release_waiting(self._fatal_error)
        return bool(self._slots) and all(slot.confirmed for slot in self._slots)

    # ---- inputs from the Core ----
    def on_event(self, ev: ModelEvent, now: float) -> None:
        """An event of the live link, after the Core handled it."""
        slot = self._live
        if slot is None:
            return
        if isinstance(ev, AudioOut):
            if ev.rms > self._caps.silence_floor:
                self._answered()
        elif isinstance(ev, Transcript) and ev.who == "assistant" or isinstance(ev, WorkCall):
            self._answered()
        elif isinstance(ev, GenerationEnded):
            if ev.reason == "interrupted" and self._runtime.floor().caller_talking:
                self._words_from = now                   # the caller went on: what they heard so far is no reply to that
        elif isinstance(ev, Usage):
            self._journal_usage(slot)
        elif isinstance(ev, Notice):
            self._runtime.emit(ProviderNotice(code=ev.code, message=ev.message))
        elif isinstance(ev, ResumeToken):
            if ev.token is not None:                     # None only means "not a safe moment": keep the last one
                self._token, self._token_heard, self._token_failures = ev.token, self._desired().heard, 0
        elif isinstance(ev, ContextUsage):
            self._on_context(ev.ratio)
        elif isinstance(ev, GoingAway):
            self._on_going_away(ev, now)
        elif isinstance(ev, Disconnected):
            self._on_lost(slot, ev, now)

    def on_standby(self, conn: int, ev: ModelEvent, now: float) -> bool:
        """An event of a link that is not the session. True: it is accounted for. False: it is only stale."""
        slot = self._standby
        if slot is None or slot.conn != conn:
            old = next((known for known in self._slots if known.conn == conn), None)
            if old is None or not isinstance(ev, Usage | Disconnected):
                return False
            self._account(old) if isinstance(ev, Disconnected) else self._journal_usage(old)
            return True
        if isinstance(ev, AudioOut):
            self._fence(slot, ev, now)
        elif isinstance(ev, WorkCall):                   # nothing was asked of a link nobody has talked to
            slot.link.submit(AnswerWork(self._runtime.new_id("op_"), ev.work_id, wrappers.NOTHING_ASKED, "silent", name=ev.tool))
        elif isinstance(ev, Usage):
            self._journal_usage(slot)
        elif isinstance(ev, ResumeToken | ContextUsage | GoingAway | Notice):
            slot.early.append((ev, now))
        elif isinstance(ev, Disconnected):
            self._standby = None
            self._account(slot)
            self._standby_failed(ev.reason, now, for_good=ev.retry == "never")
        return True

    def on_timer(self, name: str, now: float) -> None:
        """Names that begin with "link:"."""
        if name != "link:ready" or self._closing:
            return
        arrived, self._arrived = self._arrived, None
        if arrived is None:
            return
        purpose, self._connecting = self._connecting, ""
        if isinstance(arrived, _Slot):
            arrived.ready_at = now
            if self._live is None:
                self._install(arrived, now)
            else:
                self._standby = arrived
                self._start_reader(arrived)
                self._advance(now)
        elif purpose == "live":
            self._give_up(arrived)
        elif self._live is None:                         # the live link died while the standby one was failing
            self._planned = None
            self._reconnect()
        else:
            self._standby_failed(arrived.message, now, for_good=arrived.code not in _TRANSIENT)

    def on_tick(self, now: float) -> None:
        if self._closing or self._fatal_error is not None:
            return
        if self._live is not None and self._attempt and now - self._installed_at >= STABLE_S:
            self._attempt = 0
        if self._card is not None and self._card.state is not ReceiptState.HELD:
            if self._card.state not in (ReceiptState.CANCELLED, ReceiptState.SUPERSEDED, ReceiptState.REFUSED,
                                        ReceiptState.EXPIRED):
                self._runtime.emit(ContextReasserted(reason="the provider compacted its context", cause=self._card.id))
            self._card = None
        self._listen(now)
        self._advance(now)
        if self._live is not None:
            self._watch_reply(now)

    # ---- connecting ----
    async def _connect(self, *, first: bool, resume: bool) -> _Slot:
        self._last_conn += 1
        conn, desired = self._last_conn, self._desired()
        dropped = not first and self._live is None and self._planned is None
        # a model that takes no request to speak during the session is asked in its prompt
        ask = not first and self._behaviour.unprompted_via.value == "none" and (
            self._reply_owed() or (self._planned is not None and self._planned.reason == _NO_REPLY))
        setup = self._setup(desired, self._token if resume else None, first=first, dropped=dropped, ask=ask)
        self._runtime.journal("setup", {"conn": conn, "digest": setup.digest(), "resumed": resume, "model": setup.model,
                                        "instructions": setup.instructions, "seed": setup.seed, "extra": setup.extra})
        link = await self._resolved.model.connect(setup, tap=self._tap(conn), conn=conn)
        slot = _Slot(conn, link, setup, resume, self._token_heard if resume else desired.heard, _shape(desired),
                     silence(setup.input_format, 20))
        if self._closing:                                # stop() came first: a link that arrives late is closed
            await link.close(timeout_s=1.0)
            raise error("E408", message="the session has closed")
        self._slots.append(slot)
        return slot

    async def _attempts(self, *, first: bool = False) -> _Slot:
        """Connect with the retry schedule. Raises the error that ends the call."""
        why = "no attempt succeeded"
        while self._attempt < len(RETRY_S):
            delay = RETRY_S[self._attempt]
            self._attempt += 1
            if delay:
                await asyncio.sleep(delay)
            if self._closing:
                raise error("E408", message="the session has closed")
            resume = not first and self._can_resume()
            try:
                return await self._connect(first=first, resume=resume)
            except (EasyV2VError, SocketClosed, OSError) as exc:      # TimeoutError is an OSError
                why = str(exc) or type(exc).__name__
                refused = isinstance(exc, EasyV2VError) and exc.code not in _TRANSIENT
                if resume:
                    self._token_failures += 1
                    if refused or (self._caps.resume == "same_id" and self._token_failures >= 2):
                        self._token = None               # it cannot be resumed: a fresh session, without a further wait
                        self._attempt -= 1 if refused else 0
                elif refused:
                    raise
        raise error("E303", message=f"no connection after {len(RETRY_S)} attempts: {why}")

    def _can_resume(self) -> bool:
        if self._token is None or self._caps.resume == "none":
            return False
        return (self._caps.resume != "same_id" or self._lost_at is None or loop_now() - self._lost_at <= SAME_ID_S)

    def _reconnect(self) -> None:
        self._connecting = "live"
        self._runtime.spawn("link:connect", self._deliver(self._attempts()))

    async def _deliver(self, connecting: Coroutine[Any, Any, _Slot]) -> None:
        """Hand the result of a connect to a step of the Core, where the link can be installed."""
        try:
            self._arrived = await connecting
        except EasyV2VError as exc:
            self._arrived = exc
        except Exception as exc:                         # only the single attempt of a standby link ends here
            self._arrived = error("E303", message=str(exc) or type(exc).__name__)
        self._runtime.arm("link:ready", 0.0)

    def _start_reader(self, slot: _Slot) -> None:
        if not slot.reading:
            slot.reading = True
            self._runtime.spawn(f"link:reader:{slot.conn}", self._read(slot))

    async def _read(self, slot: _Slot) -> None:
        final = Disconnected("transient", "the connection ended without a reason", "now")
        try:
            async for ev in slot.link.events():
                if isinstance(ev, Usage):
                    slot.usage = dict(ev.totals)         # cumulative: the latest is the total
                elif isinstance(ev, Disconnected):
                    slot.confirmed, slot.finished, final = ev.usage_confirmed, True, ev
                    break
                elif self._swallowed(slot, ev):
                    continue
                self._runtime.post(FromModel(at=loop_now(), event=ev, conn=slot.conn))
        except Exception as exc:
            final = Disconnected("transient", f"the reader failed: {exc}", "now")
        finally:
            slot.ended.set()
        self._runtime.post(FromModel(at=loop_now(), event=final, conn=slot.conn))

    def _swallowed(self, slot: _Slot, ev: ModelEvent) -> bool:
        """Speech that began before its link was installed stays unheard to its end."""
        if not slot.muted or slot is not self._live:
            return False
        if isinstance(ev, AudioOut) and ev.rms > self._caps.silence_floor:
            at = loop_now()
            if slot.voiced_at is not None and at - slot.voiced_at >= self._behaviour.segment_gap_ms.value / 1000:
                slot.muted = False
                return False
            self._fence(slot, ev, at)
            return True
        return isinstance(ev, Transcript) and ev.who == "assistant"

    def _fence(self, slot: _Slot, ev: AudioOut, now: float) -> None:
        self.fenced_ms += ev.samples * 1000 // slot.setup.output_format.rate
        if ev.rms > self._caps.silence_floor:
            slot.voiced_at = now

    async def _end(self, slot: _Slot, timeout_s: float) -> None:
        """Close a link and wait until its reader has seen the end."""
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(timeout_s):
                await slot.link.close(timeout_s=timeout_s)
                await slot.ended.wait()

    def _retire(self, slot: _Slot) -> None:
        self._runtime.spawn(f"link:close:{slot.conn}", self._end(slot, 15.0))

    # ---- installing ----
    def _install(self, slot: _Slot, now: float, *, first: bool = False) -> None:
        """Make this link the session. One synchronous step: nothing can happen between the parts of it."""
        old, planned = self._live, self._planned
        self.conn = slot.conn
        gap_ms = (now - self._lost_at) * 1000 if self._lost_at is not None else 0.0
        self._live, self._standby, self._planned, self._postponed = slot, None, None, None
        if slot.resumed and planned is not None and planned.how == "rebase":
            self._planned = planned                      # asked for while the link was down: this is still the old session
        self._lost_at, self._installed_at, self._ratio = None, now, None
        self._standby_failures, self._close_expected = 0, False
        slot.muted = slot.voiced_at is not None
        self._start_reader(slot)
        if first or planned is not None:                 # the retry budget is for sessions that break
            self._attempt = 0
        if first:
            return
        if old is not None:
            self._settle_in_flight(now)
            self._retire(old)
        if self._caps.reports_idle:                      # what the old session was busy with is over
            self._parts.floor.model_idle(True, now)
        self._parts.bridge.on_link_replaced(now)
        self._settle_held(now)
        self._catch_up(slot, now)
        self._take_over_the_reply(planned, now)
        how: Literal["resume", "reseed", "rollover", "rebase"] = (
            "resume" if slot.resumed else planned.how if planned is not None else "reseed")
        self._runtime.emit(LinkRestored(how=how, gap_ms=gap_ms))
        self._runtime.post(LinkChanged(at=now, conn=slot.conn, up=True, reason=how, resumed=slot.resumed))
        if self._planned is None:
            self._release_waiting(None)
        early, slot.early = slot.early, []
        for ev, at in early:
            self.on_event(replace(ev, in_s=max(0.0, ev.in_s - (now - at))) if isinstance(ev, GoingAway) else ev, now)

    def _catch_up(self, slot: _Slot, now: float) -> None:
        """What happened after this session's knowledge was taken: the turns heard since, and the state if it moved."""
        desired = self._desired()
        if slot.resumed:                                 # a handle restores the configuration the session was made with
            if self._sends(self._caps.replace_instructions):
                self._runtime.submit(ReplaceInstructions(self._runtime.new_id("op_"), self._instructions(desired), desired.tools))
                self._parts.delivery.replaced(now)
            elif self._sends(self._caps.replace_tools):
                self._runtime.submit(ReplaceTools(self._runtime.new_id("op_"), desired.tools))
        if not self._sends(self._caps.append_fact):
            return
        head = wrappers.note(self._runtime.tag, ["Said since your history was taken:"])
        known = {(turn.who, turn.started_at, turn.text) for turn in slot.heard}      # a turn that went on since is told whole
        news = [turn for turn in desired.heard if (turn.who, turn.started_at, turn.text) not in known]
        since = _newest(news, None, _CATCH_UP_TOKENS - estimate_tokens(head))
        if since:
            text, notes = " ".join([head, *map(_line, since)]), self._behaviour.note_slot.value
            if notes is not None and Floor.QUIET in notes.hold_in:       # on a quiet line it would be read out (6.4)
                self._runtime.issue(HeardNote(text, key=_CATCH_UP, lifetime="once", source="runtime"))
            else:
                self._runtime.submit(AppendFact(self._runtime.new_id("op_"), text))
        if not slot.resumed and slot.shape != _shape(desired):
            self._runtime.issue(self._state_card(desired))

    def _take_over_the_reply(self, planned: _Planned | None, now: float) -> None:
        """The session that owed the caller a reply is gone. The new one was told to wait for the caller, so without a
        request both sides would wait. _watch_reply() makes it, if nothing else has answered them by then."""
        self._listen(now)                                # words of this very moment were said to the old session
        last_try = planned is not None and planned.reason == _NO_REPLY
        can_ask = self._behaviour.unprompted_via.value != "none"             # else its prompt has asked already
        owed = last_try or self._reply_owed()
        self._forget_the_nudge("a new session took over")
        if owed:
            self._ask, self._last_try, self._nudged = can_ask, last_try, False
            self._owed_since = now if can_ask or not last_try else None
            self._words_from = now                       # nothing that was heard so far is a reply

    def _reply_owed(self) -> bool:
        """The caller said something, nothing came back, and nobody is working on it or asking them something."""
        floor = self._runtime.floor()
        return ((self._owed_since is not None or self._sound_unanswered(floor)) and not floor.work_open
                and self._parts.approvals.open_question is None)

    def _sound_unanswered(self, floor: FloorState) -> bool:
        """The caller spoke and nothing came back, whether or not there is a transcript: the session may have taken it along."""
        return floor.turn == "undecided" and (floor.voice_heard_at is None or floor.voice_heard_at < self._words_from)

    def _settle_in_flight(self, now: float) -> None:
        """What was written to the old link and has not ended (the table in 6.9). The receipt book decides which spoken
        lines are worth one more try and puts them back to HELD; here they get back into the delivery queue."""
        receipts, floor = self._parts.receipts, self._runtime.floor()
        if floor.model_speaking and floor.turn == "committed":       # its reply breaks off in mid-sentence
            self._owed_since = self._words_from = now
        in_flight = [receipt for receipt in receipts.open_receipts()
                     if receipt.state in (ReceiptState.SENT, ReceiptState.ACKED)]
        for receipt in in_flight:
            self._parts.verifier.cancel(receipt.id)
            if receipt.state is ReceiptState.ACKED and not receipt.in_force and receipt.directive.expect is None and (
                    kind_of(receipt.directive) in (Kind.NOTE, Kind.GUIDE, Kind.STAGE)):
                receipts.close(receipt.id, ReceiptState.DELIVERED, "accepted before the connection was lost", now)
        receipts.on_link_lost(now)
        for receipt in in_flight:
            if receipt.state is ReceiptState.HELD:
                if self._second_try(receipt):
                    self._offer_again(receipt, now)
                else:
                    receipts.close(receipt.id, ReceiptState.LOST, "the connection was lost and this had its second try", now)
        self._parts.verifier.gap("reconnect", now)

    def _settle_held(self, now: float) -> None:
        """What still waits when a new session is installed: it must not name a hand-off of the old one, and the new
        session's history holds what an earlier catch-up note was to say."""
        for item in self._parts.delivery.pending:
            receipt = self._parts.receipts.get(item.receipt_id)
            if item.directive.key == _CATCH_UP:
                receipt.withdraw("a newer session has these turns in its history")
            elif item.directive.work_id is not None:
                self._offer_again(receipt, now, item)

    def _second_try(self, receipt: Receipt) -> bool:
        """For an answer the requeue is its second offer, so one that was offered twice is not sent again."""
        directive = receipt.directive
        if isinstance(directive, ReofferLine | IdleLine):
            return False
        if kind_of(directive) is Kind.ANSWER and directive.task_id is not None:
            task = next((task for task in self._parts.ledger.all if task.id == directive.task_id), None)
            return task is None or task.offers < 2
        return True

    def _offer_again(self, receipt: Receipt, now: float, held: Pending | None = None) -> None:
        """The same receipt. Its provider id died with the link, so it is planned again without one."""
        directive = replace(receipt.directive, work_id=None, work_name=None)
        plan = self._parts.steering.plan(directive)
        if plan.route in (Route.REFUSED, Route.CLIP):        # its owner decides: through speaker=, or not at all
            self._parts.delivery.withdraw(receipt.id)
            self._parts.receipts.close(receipt.id, ReceiptState.REFUSED, "the call it answers died with the connection, and "
                                       "this voice model takes no text without one", now)
            return
        receipt.directive, receipt.plan = directive, plan
        item = held or Pending(receipt.id, directive, plan, kind_of(directive), now, self._desired().stage_rev)
        for older in self._parts.delivery.offer(replace(item, directive=directive, plan=plan)):
            self._parts.receipts.close(older, ReceiptState.SUPERSEDED,
                                       f"replaced by {receipt.id}, which has the same key", now)

    # ---- losing ----
    def _on_lost(self, slot: _Slot, ev: Disconnected, now: float) -> None:
        self._account(slot)
        self._live = None
        if self._closing:
            return
        self._lost_at = now
        if not ev.resumable:                             # the old session is broken: the next one is new
            self._token = None
        if ev.last_op_id is not None:                    # our own message broke the connection: never send it again
            receipt_id = self._parts.receipts.by_op(ev.last_op_id)
            if receipt_id is not None:
                self._parts.receipts.record(receipt_id, Evidence(EvidenceKind.REJECTED, now, ev.reason))
        if not self._close_expected:
            self._runtime.emit(LinkLost(reason=ev.reason, attempt=self._attempt + 1))
        self._settle_in_flight(now)
        self._runtime.post(LinkChanged(at=now, conn=slot.conn, up=False, reason=ev.reason))
        if ev.retry == "never":
            code = {"content": "E304", "refused": "E302"}.get(ev.kind, "E303")
            self._give_up(error(code, message=ev.reason or None or f"the provider ended the session ({ev.kind})"))
        elif self._standby is not None:
            self._install(self._standby, now)
        elif not self._connecting:                       # else a standby link is on its way and will be installed
            if self._planned is not None and self._planned.how == "rebase":
                self._token = None                       # a new session was asked for, not the old one again
            self._planned = None                         # it was about the link that is gone
            self._reconnect()

    def _give_up(self, exc: EasyV2VError) -> None:
        if self._fatal_error is not None:
            return
        self._fatal_error, self._planned = exc, None
        self._runtime.emit(Problem(code=exc.code, message=exc.message, fatal=True))
        self._release_waiting(exc)
        if self._on_fatal is not None:
            self._on_fatal(exc)

    def _release_waiting(self, exc: EasyV2VError | None) -> None:
        waiting, self._waiting = self._waiting, []
        for done in waiting:
            if not done.done():
                done.set_result(None) if exc is None else done.set_exception(exc)

    # ---- planned replacement ----
    def _on_going_away(self, ev: GoingAway, now: float) -> None:
        if self._caps.resume == "same_id":
            self._close_expected = True                  # the old socket closes first; _on_lost then joins again
            return
        lead, last = (WINDOW_S, FORCE_S) if self._caps.make_before_break else (ev.in_s, CUTOVER_S)
        planned = _Planned("rollover", ev.reason or "the provider is going away", now + max(0.0, ev.in_s - lead),
                           now + max(0.0, ev.in_s - last))
        if self._planned is None or self._planned.how == "rollover" or planned.force_at < self._planned.force_at:
            self._planned = planned

    def _advance(self, now: float) -> None:
        """Take the next step of a planned replacement, if this is the moment."""
        planned, standby = self._planned, self._standby
        if planned is None or self._live is None:
            return
        forced = now >= planned.force_at
        if standby is not None:
            silent = standby.voiced_at is None or now - standby.voiced_at >= self._behaviour.segment_gap_ms.value / 1000
            if forced or silent and self._switch_point():
                self._install(standby, now)
            elif now - standby.ready_at >= STANDBY_S:
                self._standby = None                     # its seed is getting old: start again at the next switch point
                self._retire(standby)
        elif not self._connecting and now >= max(planned.opens_at, self._not_before) and (forced or self._switch_point()):
            if self._caps.make_before_break:
                self._connecting = "standby"
                self._runtime.spawn("link:connect", self._deliver(self._connect(first=False, resume=False)))
                return
            old, self._live, self._lost_at = self._live, None, now
            if planned.how == "rebase":                  # a resumed session would bring the old state back
                self._token = None
            self._attempt = 0
            self._settle_in_flight(now)
            self._retire(old)
            self._runtime.post(LinkChanged(at=now, conn=old.conn, up=False, reason=planned.reason))
            self._reconnect()

    def _switch_point(self) -> bool:
        """Nobody talks, and nobody is owed anything."""
        floor, parts = self._runtime.floor(), self._parts
        if (floor.caller_talking or floor.voice_audible or floor.caller_quiet_s < QUIET_S or floor.voice_quiet_s < QUIET_S
                or floor.model_idle is False or floor.gate != "open" or floor.turn == "undecided" or floor.ack_owed
                or floor.speech_owed or parts.approvals.open_question is not None or self._reply_owed()):
            return False
        task = parts.ledger.active
        if task is not None and parts.ledger.write_in_flight(task.id):
            return False
        return self._caps.make_before_break or not parts.ledger.unanswered()

    def _standby_failed(self, reason: str, now: float, *, for_good: bool) -> None:
        """The live link still works, so this is not fatal: try again later, or leave it to the unplanned path."""
        self._standby_failures += 1
        self._not_before = now + RETRY_S[min(self._standby_failures, len(RETRY_S) - 1)]
        for_good = for_good or self._standby_failures >= len(RETRY_S)
        self._runtime.emit(Problem(code="rollover_failed", message=reason, fatal=False))
        if for_good:
            self._planned, self._postponed = self._postponed, None
            self._release_waiting(error("E303", message=f"the new session could not be opened: {reason}"))

    # ---- health ----
    def _on_context(self, ratio: float) -> None:
        before, self._ratio = self._ratio, ratio
        if before is not None and before - ratio >= COMPACTED - 1e-9:
            self._card = self._runtime.issue(self._state_card(self._desired()))

    def _state_card(self, desired: DesiredState) -> StateCard:
        return StateCard(self._parts.store.state_card(desired), key="state", source="runtime")

    def _answered(self) -> None:
        if not self._runtime.floor().caller_talking:
            self._nothing_owed()

    def _nothing_owed(self) -> None:
        self._owed_since, self._nudged = None, False
        self._forget_the_nudge("the caller has had a reply")

    def _forget_the_nudge(self, why: str) -> None:
        self._ask = self._last_try = False
        nudge, self._nudge = self._nudge, None
        if nudge is not None and nudge.state is ReceiptState.HELD:
            nudge.withdraw(why)

    def _listen(self, now: float) -> None:
        """Is the caller owed a reply? It counts from the moment the caller's utterance began, because the transcript of the
        utterance and the end of its sound may both arrive after the reply has."""
        floor = self._runtime.floor()
        if floor.caller_talking and not self._caller_on:
            self._words_from = now
        self._caller_on = floor.caller_talking
        if floor.caller_rev != self._caller_rev:
            first, self._caller_rev = self._caller_rev is None, floor.caller_rev
            if not floor.caller_talking and floor.caller_quiet_s > LATE_WORDS_S:
                self._words_from = now                   # our voice detector missed them
            if not first:
                self._owed_since, self._nudged = now, False
                self._forget_the_nudge("the caller has said something new")
        if self._live is None:                           # what was said into the gap reaches nobody
            if self._sound_unanswered(floor):
                self._owed_since = now
        elif floor.voice_heard_at is not None and floor.voice_heard_at >= self._words_from:
            self._nothing_owed()

    def _watch_reply(self, now: float) -> None:
        """No reply: a session that took over is asked for it as soon as the line is quiet. Where the row sets a limit, no
        output for that long means: one nudge, then a new session."""
        floor, limit = self._runtime.floor(), self._behaviour.no_reply_s.value
        if self._owed_since is None:
            return
        if floor.work_open or self._parts.approvals.open_question is not None:       # their reply comes from there
            self._forget_the_nudge("the caller's words are being dealt with")
            self._owed_since = now
        elif floor.caller_talking or floor.voice_audible or floor.gate != "open":
            self._owed_since = now                       # somebody else's turn, or our own audio: the wait starts again
        elif self._ask and floor.floor is Floor.QUIET and not floor.speech_owed and not self._line_waits():
            self._send_nudge(f" {SAY_AGAIN}", now)
        elif now - self._owed_since >= (OWED_S if limit is None else limit):
            if limit is None or self._last_try:          # this model is trusted to know when there is nothing to say
                self._nothing_owed()
            elif not self._nudged and self._behaviour.unprompted_via.value != "none":
                self._send_nudge("", now)
            else:
                self._nothing_owed()
                self._runtime.emit(Problem(code="no_reply", message=f"no output for {limit:g} s after the caller spoke",
                                           fatal=False))
                self.begin_rebase(_NO_REPLY, at_once=True)

    def _send_nudge(self, more: str, now: float) -> None:
        self._ask, self._nudged, self._owed_since = False, True, now
        self._nudge = self._runtime.issue(IdleLine(wrappers.nudge(self._runtime.tag) + more, key="nudge", source="runtime"))

    def _line_waits(self) -> bool:
        """Something is about to be said to the caller anyway."""
        return any(item.kind in _SPOKEN for item in self._parts.delivery.pending)

    # ---- the setup ----
    def _setup(self, desired: DesiredState, token: str | None, *, first: bool, dropped: bool,
               ask: bool = False) -> SessionSetup:
        """Every session, the first and each later one, is built here from the desired state."""
        caps = self._caps
        heard = tuple(turn for turn in desired.heard if turn.text)
        state = [] if first else [part for part in (
            self._parts.store.state_card(desired), LINE_DROPPED if dropped else "", ANSWER_NOW if ask else NO_GREETING) if part]
        most, max_tokens = None if caps.seed_form == "note" else caps.seed_max_messages, caps.seed_max_tokens
        last: tuple[SeedTurn, ...] = ()
        if state and caps.seed_form == "turns" and "app" in caps.seed_roles:     # the state ends the seed, within its limits
            last = (SeedTurn("app", card_tag(self._runtime.tag) + " ".join(state)),)
            most = None if most is None else most - 1
            max_tokens = None if max_tokens is None else max_tokens - estimate_tokens(last[0].text)
        kept = _newest(heard, most, max_tokens)
        history = kept if caps.seed_form == "note" else ()
        instructions = self._instructions(desired, greeting=self._greeting if first else None, history=history)
        if state and not last:
            instructions = "\n\n".join([instructions, *state])
        seed: tuple[SeedTurn, ...]
        if caps.seed_form == "note":                     # the history is in the instructions; one labelled turn points at it
            seed = (SeedTurn("caller", wrappers.note(self._runtime.tag, [
                "The conversation so far is in your instructions.", ANSWER_NOW if ask else NO_GREETING])),) if history else ()
        else:
            seed = tuple(SeedTurn(turn.who if turn.who in caps.seed_roles else "assistant",
                                  turn.text + (" [interrupted]" if turn.interrupted and turn.who != "caller" else ""))
                         for turn in kept) + last
        return self._resolved.setup(instructions=instructions, seed=seed, tools=desired.tools, has_agent=self._has_agent,
                                    voice=self._voice, resume_token=token, extra=self._extra, language=desired.language)

    def _instructions(self, desired: DesiredState, *, greeting: str | None = None, history: tuple[Turn, ...] = ()) -> str:
        return compose(desired, self._resolved.row, tag=self._runtime.tag, has_agent=self._has_agent, greeting=greeting,
                       history=history)

    @staticmethod
    def _sends(channel: Channel) -> bool:
        return channel.strength is not Strength.UNSUPPORTED

    # ---- journal ----
    def _tap(self, conn: int) -> WireTap:
        def tap(direction: Literal["out", "in"], frame: Mapping[str, Any]) -> None:
            data = {**frame, "type": _message_name(frame)}
            if conn != self.conn:
                data["conn"] = conn                      # the record's own `conn` is the live link's
            self._runtime.journal(f"wire_{direction}", data)
        return tap

    def _journal_usage(self, slot: _Slot) -> None:
        self._runtime.journal("usage", {"conn": slot.conn, "totals": slot.usage, "confirmed": slot.confirmed})

    def _account(self, slot: _Slot) -> None:
        """The last word on what a session cost."""
        if not slot.accounted:
            slot.accounted = True
            self._journal_usage(slot)


def _message_name(frame: Mapping[str, Any]) -> str:
    """The provider's own name of a message: its type field, or its single top-level key."""
    for key in ("event_type", "type"):
        if isinstance(frame.get(key), str):
            return str(frame[key])
    return next((key for key in frame if key != "usageMetadata"), "")


def _shape(desired: DesiredState) -> object:
    """Everything a prompt says about the state besides the conversation. Compared, never read."""
    return (desired.stage, desired.stage_rev, desired.guidance, desired.in_force, dict(desired.shared_facts),
            [(task.id, task.revision) for task in desired.open_tasks])


def _line(turn: Turn) -> str:
    who = "Caller" if turn.who == "caller" else "You"
    return f"{who}: {turn.text.strip()}" + (" [interrupted]" if turn.interrupted and turn.who != "caller" else "")


def _newest(turns: Sequence[Turn], most: int | None, max_tokens: int | None) -> tuple[Turn, ...]:
    """The newest turns that fit, in order. A turn is kept whole or not at all."""
    kept: list[Turn] = []
    used = 0
    for turn in reversed([turn for turn in turns if turn.text]):
        used += estimate_tokens(_line(turn))
        if (most is not None and len(kept) >= most) or (max_tokens is not None and used > max_tokens):
            break
        kept.append(turn)
    return tuple(reversed(kept))
