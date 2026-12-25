"""The one path every tool call takes."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import inspect
import json
import string
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from easyv2v import text as words
from easyv2v.audio.formats import Clip
from easyv2v.brains.protocol import Question, Reply
from easyv2v.errors import error
from easyv2v.events import Problem, ToolDenied, ToolFinished, ToolRequested, ToolWaiting
from easyv2v.prompts import text as wrap
from easyv2v.session.ports import ToolDone
from easyv2v.tools import (
    Allow,
    AskCaller,
    Deny,
    Replayed,
    ToolCall,
    ToolRefused,
    ToolRule,
    ToolSpec,
    end_call,
    tool_spec,
)
from easyv2v.types import ActionRecord, TaskStatus
from easyv2v.view import bind_call, unbind_call

if TYPE_CHECKING:
    from easyv2v.brains.protocol import ToolGateway
    from easyv2v.bridge.approvals import Approvals
    from easyv2v.bridge.ledger import TaskLedger
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.profiles import BridgePolicy, Profile
    from easyv2v.session.ports import Runtime
    from easyv2v.steering.stages import StageMachine
    from easyv2v.tools import Effect, GateFn
    from easyv2v.types import FloorState

_MAX_BLOCK_S = 10.0
_WORKING = frozenset({TaskStatus.SETTLING, TaskStatus.RUNNING, TaskStatus.ASKING})
_DenyRule = Literal["closing", "stale", "model", "stage", "arguments", "gate", "confirm", "timeout"]
_NOT_CONFIRMED: Mapping[str, tuple[_DenyRule, str]] = {    # Reply.kind -> why the tool may not run
    "timeout": ("timeout", "the caller did not confirm in time."),
    "superseded": ("stale", "the request changed before the caller answered."),
    "closed": ("closing", "the call is ending."),
}
_REPLY_FOR: Mapping[str, Literal["superseded", "closed"]] = {"stale": "superseded", "closing": "closed"}    # else "no"


@dataclass(frozen=True, slots=True)
class _Denial:
    rule: _DenyRule
    reason: str


class _CannotWait(BaseException):
    """Thrown into an admission that would have to wait where it may not (tool control ABORT)."""


@dataclass(slots=True, eq=False)
class _Call:
    """One tool call on its way through the pipeline."""
    call: ToolCall
    rule: ToolRule
    label: str
    asked_at: float
    given: tuple[str, int, str]                            # _approval() of the arguments it came with
    owner: asyncio.Task[Any] | None = None                 # the task that admitted it; its end is this call's end
    started: bool = False                                  # run() was called
    final: Mapping[str, Any] = field(default_factory=dict)     # the arguments after the gate
    failed_before: bool = False                            # what is replayed is not a success
    parked: bool = False
    at_once: bool = False                                  # admission may not wait (tool control ABORT)
    replaced: bool = False                                 # by an equal call that was admitted before this one ran
    abandoned: bool = False                                # its owner ended before run() or finished()
    ended: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def writes(self) -> bool:
        return self.call.effect != "read"


@dataclass(slots=True, eq=False)
class _Waiter:
    entry: _Call
    until: float
    wake: asyncio.Future[None]


class Gateway:
    """Every tool call passes here, whether a framework, the voice model or a ToolSpec started it."""
    def __init__(self, ledger: TaskLedger, stages: StageMachine, rules: Mapping[str, ToolRule],
                 specs: Mapping[str, ToolSpec], row: ModelRow, profile: Profile, policy: BridgePolicy,
                 approvals: Approvals, approver: GateFn | None, runtime: Runtime) -> None:
        # approvals: where step 8 parks a spoken question. approver: Session(approvals=), for framework pauses
        self._ledger = ledger
        self._stages = stages
        self._rules = dict(rules)
        self._specs = dict(specs)                          # grows by the specs an agent passes to call()
        self._row = row
        self._profile = profile
        self._policy = policy
        self._approvals = approvals
        self._approver = approver
        self._runtime = runtime
        self._closed: str | None = None
        self._blocks: dict[str, float] = {}                # owner -> until
        self._waiting: list[_Waiter] = []                  # writes at the commit guard
        self._calls: dict[tuple[str, str], _Call] = {}     # (task, call id) -> the newest admitted call
        self._deciding: list[_Call] = []                   # past step 6, not yet ruled on
        self._in_flight: list[_Call] = []                  # admitted, not finished
        self._approved: dict[tuple[str, int, str], Allow] = {}     # calls already approved, and the ruling; forgotten when
                                                           # the call finishes

    def for_task(self, task_id: str, revision: int, origin: Literal["agent", "voice"] = "agent") -> ToolGateway:
        """The gateway of one run. When an agent accepts steer(), the bridge sets `.revision` of the returned object."""
        return _RunGateway(self, task_id, revision, origin)

    def block_writes(self, owner: str, until: float) -> None:
        """A monitor block or a pending stop phrase; capped at 10 s."""
        self._blocks[owner] = min(until, self._runtime.now + _MAX_BLOCK_S)

    def unblock_writes(self, owner: str) -> None:
        self._blocks.pop(owner, None)

    def on_floor(self, fs: FloorState, now: float) -> None:
        """Called by the Core after every input: wakes writes waiting at the commit guard. Each re-checks when it runs."""
        for waiter in self._waiting:
            if not waiter.wake.done() and (self._quiet(fs) or now >= waiter.until or self._standing(waiter.entry)):
                waiter.wake.set_result(None)

    def writes_in_flight(self) -> int:
        return sum(entry.writes for entry in self._in_flight)

    def close(self, reason: str) -> None:
        """Teardown: everything from here on is denied."""
        self._closed = reason
        for waiter in self._waiting:
            if not waiter.wake.done():
                waiter.wake.set_result(None)

    async def drain(self, *, budget_s: float) -> None:
        """Teardown step 4: wait for shielded writes, then mark what is left as unknown. Nothing is cancelled here."""
        try:
            async with asyncio.timeout(budget_s):
                for entry in [entry for entry in self._in_flight if entry.writes]:
                    await entry.ended.wait()
        except TimeoutError:
            pass
        for entry in [entry for entry in self._in_flight if entry.writes]:
            self._finish(entry, "unknown", "the call ended before this finished")

    def effect_of(self, name: str) -> Effect:
        return self._rule(name).effect

    async def ask(self, task_id: str, revision: int, question: Question, *, tool: str | None = None,
                  arguments: Mapping[str, Any] | None = None) -> Reply:
        """What BrainContext.ask() does. For a pause that names a tool, ToolRule.gate decides, else Session(approvals=),
        else the caller. An approval is remembered with its arguments, so admission does not ask anybody again."""
        if tool is None:
            return self._no_question(task_id, revision) or await self._approvals.ask(task_id, question)
        entry = self._entry(task_id, revision, "agent", tool, arguments or {}, "")
        denial = self._standing(entry)
        if denial is not None:
            return Reply(_REPLY_FOR.get(denial.rule, "no"), denial.reason)
        decide = entry.rule.gate or self._approver
        if decide is not None:
            ruling = await self._ruling(decide, entry)
            if isinstance(ruling, _Denial):
                return Reply("no", ruling.reason)
            if isinstance(ruling, Allow):
                self._approved[entry.given] = ruling
                return Reply("yes")
            asked, values = _question(ruling), _values_in(ruling.question, entry.call.arguments)
        else:
            own = await self._own_question(entry) if entry.rule.confirm is not None else None
            if isinstance(own, _Denial):
                return Reply("no", own.reason)
            asked, values = own or (question, _values_in(question.text, entry.call.arguments))
        denial = self._standing(entry)                     # again: your code may have taken a while
        if denial is not None:
            return Reply(_REPLY_FOR.get(denial.rule, "no"), denial.reason)
        reply = await self._approvals.ask(task_id, asked, values=values)
        if reply.approved:
            self._approved[entry.given] = Allow()
        return reply

    def _no_question(self, task_id: str, revision: int) -> Reply | None:
        """A run that lost its lease, work that has ended and a call that is ending put no question to the caller."""
        if self._closed is not None:
            return Reply("closed", f"the call is ending ({self._closed}).")
        if self._ledger.get(task_id).status not in _WORKING:
            return Reply("closed", "this work has ended.")
        if not self._ledger.is_current(task_id, revision):
            return Reply("superseded", "this request was superseded by newer words from the caller.")
        return None

    # ---- admission (5.7) ----
    async def _admit(self, run: _RunGateway, name: str, arguments: Mapping[str, Any], call_id: str, *,
                     at_once: bool = False) -> Allow | Deny | Replayed:
        entry = self._entry(run.task_id, run.revision, run.origin, name, arguments, call_id)
        entry.at_once = at_once
        self._runtime.emit(ToolRequested(call=entry.call, cause=run.task_id))
        try:
            ruling = await self._decide(entry)
        except _CannotWait:
            ruling = _Denial("timeout", f"{name} has to wait for an approval or for the caller, and this agent's tools "
                                        "cannot wait.")
        except BaseException:                              # the run was cancelled while it waited
            self._record(entry, "denied")
            entry.ended.set()
            raise
        finally:
            if entry in self._deciding:
                self._deciding.remove(entry)
        if isinstance(ruling, _Denial):
            self._forget_approval(entry, entry.final)
            self._record(entry, "denied")
            entry.ended.set()
            return self._deny(entry.call, ruling)
        if isinstance(ruling, Replayed):
            entry.ended.set()
            self._runtime.emit(ToolFinished(call_id=call_id, name=name, ok=not entry.failed_before, ms=0.0, replayed=True,
                                            cause=run.task_id))
            return ruling
        # step 10, ADMITTED. No await since the last check
        if ruling.arguments is not None:
            entry.call = replace(entry.call, arguments=dict(ruling.arguments))
        entry.owner = _current_task()
        if entry.owner is not None:
            entry.owner.add_done_callback(lambda _: self._abandon(entry))
        self._calls[run.task_id, call_id] = entry
        self._in_flight.append(entry)
        self._record(entry, "running")
        return ruling

    async def _decide(self, entry: _Call) -> Allow | _Denial | Replayed:
        spec = self._specs.get(entry.call.name)
        settled = self._standing(entry) or self._arguments(spec, entry.call.arguments) or await self._unless_done(entry)
        if settled is not None:
            return settled
        self._deciding.append(entry)
        self._record(entry, "asked")
        if entry.writes:
            waited = await self._caller_quiet(entry)       # step 7
            if waited is not None:
                return waited
        ruling = await self._gate(entry)                   # step 8
        if isinstance(ruling, _Denial):
            return self._standing(entry) or ruling         # a moved stage or a revision explains more than "no answer"
        if ruling.arguments is not None and (wrong := self._arguments(spec, ruling.arguments)) is not None:
            return wrong
        return await self._unless_done(entry) or ruling    # step 9

    def _standing(self, entry: _Call) -> _Denial | None:
        """Steps 1 to 4: what may change at any moment and is checked again before anything runs. Never waits."""
        call = entry.call
        status = self._ledger.get(call.task_id).status
        if self._closed is not None:
            return _Denial("closing", f"the call is ending ({self._closed}).")
        if status not in _WORKING:
            return _Denial("closing", "the caller asked to stop this work." if status is TaskStatus.STOPPING
                           else "this task has already ended.")
        if entry.writes and any(until > self._runtime.now for until in self._blocks.values()):
            return _Denial("closing", "changes are blocked at the moment.")
        if not self._ledger.is_current(call.task_id, call.task_revision):
            return _Denial("stale", "this request was superseded by newer words from the caller.")
        if entry.writes and not self._row.behaviour.allow_writes.value:
            return _Denial("model", f"{error('E411').message} (E411).")
        refusal = self._stages.allows(call.name, entry.rule.any_stage)
        if refusal is not None:
            return _Denial("stage", refusal)
        stage = self._stages.current
        needed = () if stage is None else stage.clip_ids()
        view = self._runtime.view("tool") if needed else None
        if view is not None and any(not view.heard(clip) for clip in needed):
            return _Denial("stage", f"{call.name} is not available until the caller has heard the recorded message to its end.")
        return None

    def _arguments(self, spec: ToolSpec | None, arguments: Mapping[str, Any]) -> _Denial | None:
        wrong = None if spec is None else next(_mismatches(dict(arguments), spec.parameters, spec.parameters, ""), None)
        return None if wrong is None else _Denial("arguments", f"the arguments are not valid: {wrong}.")

    async def _unless_done(self, entry: _Call) -> _Denial | Replayed | None:
        """Steps 1 to 4 and 6. A call with the same key that is decided on or running now is waited for, then replayed."""
        while True:
            denial = self._standing(entry)
            if denial is not None or entry.rule.repeatable:
                return denial
            key, me = entry.call.idempotency_key, _current_task()
            twin = next((other for other in (*self._deciding, *self._in_flight)
                         if other is not entry and other.call.idempotency_key == key), None)
            if twin is None:
                break
            # At once means that run() is never used, so a call under another id may be running although it was not started
            mine = twin.call.id == entry.call.id or (me is not None and twin.owner is me and not entry.at_once)
            if mine and not twin.started and twin in self._in_flight:
                self._in_flight.remove(twin)               # the same call, gated twice before it ran: only the newer may run
                self._record(twin, "denied")
                twin.replaced = True
                twin.ended.set()
            else:
                await twin.ended.wait()
        done = self._ledger.replay(entry.call.task_id, entry.call.idempotency_key)
        if done is None or (done.status != "ok" and not entry.writes):       # a lookup that failed may be tried again
            return None
        if done.status == "ok":
            return Replayed(done.result)
        entry.failed_before = True
        return Replayed(_not_again(done))

    async def _caller_quiet(self, entry: _Call) -> _Denial | None:
        """Step 7, the commit guard. Only the caller matters here; the voice never holds a write back."""
        until, announced = self._runtime.now + self._policy.write_settle_s, False
        while not self._quiet(self._runtime.floor()):
            if self._runtime.now >= until:
                if entry.call.effect == "irreversible":
                    return _Denial("timeout", "the caller was still talking. Try again when they have finished.")
                break
            if not announced:
                self._wait_for(entry, "the caller to finish")
                announced = True
            waiter = _Waiter(entry, until, asyncio.get_running_loop().create_future())
            self._waiting.append(waiter)
            try:
                await waiter.wake
            finally:
                self._waiting.remove(waiter)
            denial = self._standing(entry)
            if denial is not None:
                return denial
        return None

    def _quiet(self, fs: FloorState) -> bool:
        return not fs.caller_talking and fs.caller_quiet_s * 1000 >= self._policy.write_quiet_ms

    async def _gate(self, entry: _Call) -> Allow | _Denial:
        """Step 8: your code first, then the caller. Nobody is asked again about arguments that were approved already."""
        entry.final = entry.call.arguments
        approved = self._approved.get(entry.given)
        if approved is not None:
            if approved.arguments is not None:
                entry.final = approved.arguments
            return approved
        ruling: Allow | AskCaller = Allow()
        if entry.rule.gate is not None:
            self._record(entry, "asking")
            self._wait_for(entry, "approval")
            decided = await self._ruling(entry.rule.gate, entry)
            if isinstance(decided, _Denial):
                return decided
            ruling = decided
        if isinstance(ruling, Allow) and ruling.arguments is not None:
            entry.final = ruling.arguments
        final = replace(entry, call=replace(entry.call, arguments=entry.final))
        if _approval(final.call) in self._approved:
            return ruling if isinstance(ruling, Allow) else Allow()
        asked = ((_question(ruling), _values_in(ruling.question, entry.call.arguments)) if isinstance(ruling, AskCaller)
                 else await self._own_question(final))
        if isinstance(asked, _Denial):
            return asked
        if asked is not None:
            denial = self._standing(entry)                 # again: a gate or confirm= of yours may have taken a while
            if denial is not None:
                return denial
            self._record(entry, "asking")
            self._wait_for(entry, "the caller's answer")
            if entry.at_once:
                await asyncio.sleep(0)                     # _admit_now() ends it here: the question must not go out
            reply = await self._approvals.ask(entry.call.task_id, asked[0], values=asked[1])
            if not reply.approved:
                said = f' They said: "{reply.text}".' if reply.text else ""
                return _Denial(*_NOT_CONFIRMED.get(reply.kind, ("confirm", f"the caller did not confirm.{said}")))
            self._approved[_approval(final.call)] = Allow()
        return ruling if isinstance(ruling, Allow) else Allow()

    async def _ruling(self, gate: GateFn, entry: _Call) -> Allow | AskCaller | _Denial:
        """Ask the developer's code. An exception, a timeout and anything that is not a ruling deny."""
        name = entry.call.name
        inline = entry.at_once or _current_task() is None      # a timeout needs a task
        limit = None if inline else asyncio.timeout(entry.rule.gate_timeout_s)
        token = bind_call(self._runtime.call_handle(entry.call))
        try:
            async with limit or contextlib.nullcontext():
                ruling = await _call(gate, (entry.call, self._runtime.view("tool")), inline=inline)
        except Exception as failure:
            if limit is not None and limit.expired():
                return _Denial("timeout", f"the approval for {name} did not come in time.")
            self._runtime.emit(Problem(code="gate_failed", message=f"the gate of {name} raised {failure!r}", fatal=False,
                                       cause=entry.call.task_id))
            return _Denial("gate", f"the check for {name} failed.")
        finally:
            unbind_call(token)
        if isinstance(ruling, Deny):
            return _Denial("gate", ruling.reason)
        if isinstance(ruling, Allow | AskCaller):
            return ruling
        return _Denial("gate", f"the check for {name} gave no ruling.")

    async def _own_question(self, entry: _Call) -> tuple[Question, tuple[str, ...]] | _Denial | None:
        """The question of ToolRule.confirm, or the one Profile.confirm_writes asks for. Built from the real arguments."""
        call, rule, confirm = entry.call, entry.rule, entry.rule.confirm
        line: str | Clip
        if confirm is None:
            covered = call.effect == "irreversible" or (entry.writes and self._profile.confirm_writes == "all")
            if rule.gate is not None or not covered:
                return None
            details = ", ".join(f"{_plain(name)} {_say(value)}" for name, value in call.arguments.items())
            line = f"Shall I go ahead with {rule.status_label or _plain(call.name)}{': ' if details else ''}{details}?"
            values = tuple(text for value in call.arguments.values() for text in _leaves(value))
        else:
            spec = self._specs.get(call.name)
            call = replace(call, arguments={**_defaults(spec), **call.arguments})      # what the tool itself will use
            try:
                if isinstance(confirm, str):
                    line, values = _fill(confirm, call.arguments)
                else:
                    line = await _call(confirm, (call,), inline=entry.at_once or _current_task() is None)
                    values = _values_in(line, call.arguments)
            except Exception as failure:
                if isinstance(confirm, str) and isinstance(failure, KeyError) and (
                        spec is None or failure.args[0] in spec.parameters.get("properties", {})):
                    return _Denial("arguments", f"the question to the caller names {failure.args[0]!r}, and the call came without "
                                                f"it. Call {call.name} again with {failure.args[0]!r}.")
                self._runtime.emit(Problem(code="confirm_failed", message=f"confirm= of {call.name} raised {failure!r}",
                                           fatal=False, cause=call.task_id))
                return _Denial("gate", f"the question to the caller about {call.name} could not be built.")
        return Question(line, timeout_s=self._policy.question_timeout_s), values

    # ---- running ----
    async def _run(self, task_id: str, call_id: str, invoke: Callable[[], Awaitable[Any]]) -> Any:
        """RuntimeError for a call that was not allowed. ToolRefused for one that an equal, newer call has replaced: that one
        runs, and the agent goes on."""
        entry = self._calls.get((task_id, call_id))
        if entry is not None and entry.replaced:
            raise ToolRefused(f"The same call of {entry.call.name} was made twice. Only the other one runs.")
        if entry is None or entry.started or not self._resumed(entry):
            raise RuntimeError(f"run({call_id!r}) without an Allow from admit()")
        return await self._start(entry, invoke)

    async def _start(self, entry: _Call, invoke: Callable[[], Awaitable[Any]]) -> Any:
        call_id = entry.call.id
        entry.started, entry.asked_at = True, self._runtime.now
        if not entry.writes:
            return await self._body(entry, invoke)
        outcome: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        async def shielded() -> None:
            try:
                result = await self._body(entry, invoke)
            except asyncio.CancelledError:
                outcome.cancel()
                raise
            except Exception as failure:
                outcome.set_exception(failure)
                outcome.exception()                        # recorded; nobody may be listening any more
            else:
                outcome.set_result(result)

        same = sum(other.call.id == call_id for other in self._in_flight if other is not entry)
        self._runtime.spawn(f"write:{call_id}" + (f"#{self._runtime.new_id('write')}" if same else ""), shielded())
        return await asyncio.shield(outcome)

    async def _body(self, entry: _Call, invoke: Callable[[], Awaitable[Any]]) -> Any:
        limit = asyncio.timeout(entry.rule.run_timeout_s)
        token = bind_call(self._runtime.call_handle(entry.call))
        cut: Literal["unknown", "failed"] = "unknown" if entry.writes else "failed"
        try:
            async with limit:
                result = await invoke()
        except asyncio.CancelledError:
            self._finish(entry, cut, "it was cancelled")
            raise
        except Exception as failure:
            if limit.expired():
                late = f"{entry.call.name} took longer than {entry.rule.run_timeout_s:g} s"
                self._finish(entry, cut, late)
                raise TimeoutError(late) from None
            self._finish(entry, "failed", str(failure) or type(failure).__name__)
            raise
        finally:
            unbind_call(token)
        self._finish(entry, "ok", result)
        return result

    def _finish(self, entry: _Call, status: Literal["ok", "failed", "unknown"], result: Any) -> None:
        """Record the outcome, once. What ends after drain() gave up on it stays unknown."""
        if entry not in self._in_flight:
            return
        self._in_flight.remove(entry)
        entry.ended.set()
        if entry.parked:
            return
        call, ok = entry.call, status == "ok"
        self._forget_approval(entry, call.arguments)
        self._record(entry, status, result)
        self._runtime.emit(ToolFinished(call_id=call.id, name=call.name, ok=ok, replayed=False, cause=call.task_id,
                                        ms=(self._runtime.now - entry.asked_at) * 1000))
        if ok and entry.rule.ends_call and call.name != end_call.name:       # end_call ends the call itself
            self._runtime.call_handle(call).end_call(reason=call.name)
        if entry.writes:
            self._runtime.post(ToolDone(at=self._runtime.now, task_id=call.task_id, call_id=call.id, ok=ok))

    def _forget_approval(self, entry: _Call, final: Mapping[str, Any]) -> None:
        for key in (entry.given, _approval(replace(entry.call, arguments=final))):
            self._approved.pop(key, None)

    def _abandon(self, entry: _Call) -> None:
        """The task that admitted a call has ended and nothing reported on the call: it may or may not have run."""
        if not entry.started and entry in self._in_flight:
            entry.abandoned = True
            self._finish(entry, "unknown" if entry.writes else "failed", "its run ended")

    def _resumed(self, entry: _Call) -> bool:
        """Is the call open? A hook that ran in a task of its own ended before the tool did: then it is open again."""
        if entry.abandoned and entry not in self._in_flight:
            entry.abandoned, entry.ended = False, asyncio.Event()
            self._in_flight.append(entry)
            self._record(entry, "running")
        return entry in self._in_flight

    def _park(self, task_id: str, call_id: str) -> None:
        entry = self._calls.get((task_id, call_id))
        if entry is not None:
            entry.parked = True
            self._record(entry, "asking")
            if not entry.started and entry in self._in_flight:       # with run(), the body is about to end
                self._in_flight.remove(entry)
                entry.ended.set()

    # ---- helpers ----
    def _rule(self, name: str) -> ToolRule:
        spec = self._specs.get(name)
        return self._rules.get(name) or (spec.rule if spec is not None else ToolRule())     # undeclared: a write

    def _entry(self, task_id: str, revision: int, origin: Literal["agent", "voice"], name: str,
               arguments: Mapping[str, Any], call_id: str) -> _Call:
        rule, stage = self._rule(name), self._stages.current
        namespace = task_id if rule.effect == "read" else self._ledger.key_namespace(task_id)
        # The session, not the conversation: task ids start again in the caller's next call
        session = self._runtime.call_handle().session_id
        key = hashlib.sha256(f"{session}/{namespace}/{name}/{_canonical(arguments)}".encode())
        call = ToolCall(call_id, name, dict(arguments), rule.effect, task_id, revision, stage.name if stage else None,
                        self._stages.revision, origin, key.hexdigest()[:16])
        return _Call(call, rule, rule.status_label or f"running {name}", self._runtime.now, _approval(call))

    def _record(self, entry: _Call, status: Literal["asked", "denied", "asking", "running", "ok", "failed", "unknown"],
                result: Any = None) -> None:
        call = entry.call
        self._ledger.upsert_action(call.task_id, ActionRecord(call.idempotency_key, call.id, call.name, call.effect, status,
                                                              call.task_revision, entry.label, result, dict(call.arguments)))

    def _deny(self, call: ToolCall, denial: _Denial) -> Deny:
        self._runtime.emit(ToolDenied(call_id=call.id, name=call.name, reason=denial.reason, rule=denial.rule,
                                      cause=call.task_id))
        return Deny(wrap.denied(denial.reason))

    def _wait_for(self, entry: _Call, what: str) -> None:
        self._runtime.emit(ToolWaiting(call_id=entry.call.id, name=entry.call.name, for_=what, cause=entry.call.task_id))

    def _body_of(self, fn: Callable[..., Any] | ToolSpec | str) -> tuple[str, Callable[..., Awaitable[Any]]]:
        """The name and the body of what call() was given. A spec that is new here brings its own rule and schema."""
        if isinstance(fn, str):
            if fn not in self._specs:
                near = words.did_you_mean(fn, self._specs)
                raise error("E107", tool=fn, message=f"there is no tool {fn!r} in tools=",
                            fix=f"use {near!r}" if near else "pass the function itself to ctx.tools.call()")
            fn = self._specs[fn]
        spec = fn if isinstance(fn, ToolSpec) else tool_spec(fn) if hasattr(fn, "__easyv2v_tool__") else None
        if spec is not None:
            self._specs.setdefault(spec.name, spec)
            return spec.name, spec.run
        assert not isinstance(fn, ToolSpec)
        plain = fn
        return getattr(fn, "__name__", type(fn).__name__), lambda **arguments: _call(plain, arguments=arguments)


class _RunGateway:
    """ToolGateway, bound to one run of one task."""
    def __init__(self, gateway: Gateway, task_id: str, revision: int, origin: Literal["agent", "voice"]) -> None:
        self._gateway = gateway
        self.task_id = task_id
        self.revision = revision                           # the run's lease; it moves only when a steer was accepted
        self.origin = origin

    def allowed_now(self, name: str) -> Deny | None:
        entry = self._gateway._entry(self.task_id, self.revision, self.origin, name, {}, "")
        denial = self._gateway._standing(entry)
        return None if denial is None else self._gateway._deny(entry.call, denial)

    async def admit(self, name: str, arguments: Mapping[str, Any], call_id: str) -> Allow | Deny | Replayed:
        return await self._gateway._admit(self, name, arguments, call_id)

    def _admit_now(self, name: str, arguments: Mapping[str, Any], call_id: str) -> Allow | Deny | Replayed | None:
        """admit() for an agent whose tools cannot wait (tool control ABORT). Your synchronous code runs here, on the loop.
        What would have to wait is denied. None: your code did not let the wait be ended; nothing was admitted."""
        admission = self._gateway._admit(self, name, arguments, call_id, at_once=True)
        try:
            admission.send(None)
            admission.throw(_CannotWait())
        except StopIteration as done:
            ruling: Allow | Deny | Replayed = done.value
            return ruling
        admission.close()
        return None

    async def run(self, call_id: str, invoke: Callable[[], Awaitable[Any]]) -> Any:
        return await self._gateway._run(self.task_id, call_id, invoke)

    def parked(self, call_id: str) -> None:
        self._gateway._park(self.task_id, call_id)

    def finished(self, call_id: str, *, ok: bool, result: Any = None) -> None:
        entry = self._gateway._calls.get((self.task_id, call_id))      # none: the call was denied
        if entry is not None and self._gateway._resumed(entry):
            self._gateway._finish(entry, "ok" if ok else "failed", result)

    async def call(self, fn: Callable[..., Any] | ToolSpec | str, /, **arguments: Any) -> Any:
        name, body = self._gateway._body_of(fn)
        call_id = self._gateway._runtime.new_id("call")
        ruling = await self.admit(name, arguments, call_id)
        if isinstance(ruling, Deny):
            raise ToolRefused(ruling.reason)
        if isinstance(ruling, Replayed):
            return ruling.result
        final = arguments if ruling.arguments is None else dict(ruling.arguments)
        return await self.run(call_id, lambda: body(**final))


async def _call(fn: Callable[..., Any], args: Sequence[Any] = (), arguments: Mapping[str, Any] | None = None, *,
                inline: bool = False) -> Any:
    """Call the developer's function: async on the loop, sync in a worker thread, or inline where nobody can wait for one."""
    if inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(getattr(fn, "__call__", None)):
        return await fn(*args, **(arguments or {}))
    ready = functools.partial(fn, *args, **(arguments or {}))
    result = ready() if inline else await asyncio.to_thread(ready)
    return await result if inspect.isawaitable(result) else result


def _not_again(done: ActionRecord) -> str:
    return (f"{done.tool} was already started with these arguments. It ended {done.status}: {done.result}. "
            "It was not run again.")


def _current_task() -> asyncio.Task[Any] | None:
    try:
        return asyncio.current_task()
    except RuntimeError:                                   # a framework's synchronous hook in a worker thread
        return None


# ---- questions about arguments ---------------------------------------------------------------------------

def _canonical(arguments: Mapping[str, Any]) -> str:
    return json.dumps(dict(arguments), sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _approval(call: ToolCall) -> tuple[str, int, str]:
    return call.task_id, call.task_revision, f"{call.name}/{_canonical(call.arguments)}"


def _question(ask: AskCaller) -> Question:
    return Question(ask.question, timeout_s=ask.timeout_s, clarify=ask.clarify)


def _plain(name: str) -> str:
    return name.replace("_", " ")


def _leaves(value: Any) -> Iterator[str]:
    """The single values inside an argument, as text. Empty ones cannot be heard and are left out."""
    if isinstance(value, Mapping):
        value = list(value.values())
    if isinstance(value, list | tuple | set | frozenset):
        for item in value:
            yield from _leaves(item)
    elif value is not None and str(value).strip():
        yield _shown(value)


def _shown(value: Any) -> str:
    """As it is asked aloud: 50.0 is "50"."""
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def _say(value: Any) -> str:
    return " ".join(_leaves(value)) or "none"


def _defaults(spec: ToolSpec | None) -> dict[str, Any]:
    """The arguments that a tool fills in itself when the call leaves them out."""
    properties = {} if spec is None else spec.parameters.get("properties", {})
    return {name: schema["default"] for name, schema in properties.items() if isinstance(schema, Mapping) and "default" in schema}


def _fill(template: str, arguments: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    """The filled-in question template and the values in it, as they are written there."""
    formatter, line, values = string.Formatter(), "", list[str]()
    for literal, name, spec, conversion in formatter.parse(template):
        line += literal
        if name is not None:
            value = formatter.convert_field(formatter.get_field(name, (), arguments)[0], conversion)
            plain = not spec and (value is None or isinstance(value, Mapping | list | tuple))
            shown = _say(value) if plain else format(value, spec) if spec else _shown(value)
            line += shown
            values += [shown] if spec else _leaves(value)
    return line, tuple(values)


def _values_in(line: str | Clip, arguments: Mapping[str, Any]) -> tuple[str, ...]:
    """What must be heard of a question we did not fill in ourselves: the arguments it names, and every number in it."""
    if isinstance(line, Clip):
        return ()                                          # its words are played as they are
    said = f" {words.normalise(words.number_words_to_digits(line))} "
    named = [text for value in arguments.values() for text in _leaves(value)
             if f" {words.normalise(words.number_words_to_digits(text))} " in said]
    return tuple(dict.fromkeys([*named, *(word for word in said.split() if any(char.isdigit() for char in word))]))


# ---- JSON Schema: the part that tool parameters use --------------------------------------------------------

_TYPES: Mapping[str, Callable[[Any], bool]] = {
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: (isinstance(value, int) and not isinstance(value, bool))
    or (isinstance(value, float) and value.is_integer()),
    "number": lambda value: isinstance(value, int | float) and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "array": lambda value: isinstance(value, list | tuple),
    "object": lambda value: isinstance(value, Mapping),
    "null": lambda value: value is None,
}


def _mismatches(value: Any, schema: Any, root: Mapping[str, Any], where: str) -> Iterator[str]:
    """What is wrong with `value`. Keywords that are not known here are ignored, never guessed."""
    if not isinstance(schema, Mapping):
        return
    name = where or "the arguments"
    if isinstance(ref := schema.get("$ref"), str) and ref.startswith("#/"):
        target: Any = root
        for part in ref[2:].split("/"):
            target = target.get(part, {}) if isinstance(target, Mapping) else {}
        yield from _mismatches(value, target, root, where)
    kinds = schema.get("type", [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if kinds and not any(_TYPES.get(kind, lambda _: True)(value) for kind in kinds):
        yield f"{name} must be of type {' or '.join(kinds)}"
        return
    if "enum" in schema and value not in schema["enum"]:
        yield f"{name} must be one of {', '.join(map(str, schema['enum']))}"
    if "const" in schema and value != schema["const"]:
        yield f"{name} must be {schema['const']}"
    for low, high, size in (("minimum", "maximum", value), ("minLength", "maxLength", _size(value, str)),
                            ("minItems", "maxItems", _size(value, list | tuple))):
        if isinstance(size, int | float) and not isinstance(size, bool):
            if size < schema.get(low, size) or size > schema.get(high, size):
                yield f"{name} is out of range"
    options = schema.get("anyOf") or schema.get("oneOf") or ()
    if options and all(any(_mismatches(value, option, root, where)) for option in options):
        yield f"{name} matches none of the allowed forms"
    for part in schema.get("allOf", ()):
        yield from _mismatches(value, part, root, where)
    if isinstance(value, Mapping):
        properties = schema.get("properties", {})
        for missing in (key for key in schema.get("required", ()) if key not in value):
            yield f"{missing!r} is missing"
        for key, item in value.items():
            inside = f"{where}.{key}" if where else str(key)
            if key in properties:
                yield from _mismatches(item, properties[key], root, inside)
            elif schema.get("additionalProperties") is False:
                yield f"{inside!r} is not a known argument"
            else:
                yield from _mismatches(item, schema.get("additionalProperties"), root, inside)
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from _mismatches(item, schema.get("items"), root, f"{name}[{index}]")


def _size(value: Any, kind: Any) -> int | None:
    return len(value) if isinstance(value, kind) else None
