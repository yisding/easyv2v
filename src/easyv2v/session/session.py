"""`Session`: one conversation."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import os
import re
import secrets
import string
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, cast

from easyv2v import text as words
from easyv2v._clock import IdSource
from easyv2v.audio.formats import Clip
from easyv2v.audio.resample import can_convert
from easyv2v.brains.protocol import ToolControl, adapt_agent
from easyv2v.bridge.approvals import Approvals
from easyv2v.bridge.bridge import Bridge
from easyv2v.bridge.gateway import Gateway
from easyv2v.bridge.ledger import TaskLedger
from easyv2v.bridge.recovery import Recovery
from easyv2v.bridge.request import RequestBuilder
from easyv2v.bridge.results import Results
from easyv2v.errors import error
from easyv2v.events import (
    AssistantSaid,
    AssistantText,
    CallerPartial,
    CallerSaid,
    ConsumerLagged,
    DirectiveState,
    Event,
    Problem,
    SessionStarted,
    StageChanged,
    TaskChanged,
    ToolRequested,
)
from easyv2v.journal.metrics import report_from
from easyv2v.journal.writer import Journal
from easyv2v.models.table import resolve
from easyv2v.oversight import Monitor, Oversight
from easyv2v.playback.player import Player
from easyv2v.profiles import BridgePolicy, IdlePolicy, Limits, Profile
from easyv2v.prompts.text import tool_decls
from easyv2v.prompts.voice import PROMPT_VERSION
from easyv2v.session.core import Core, Shell
from easyv2v.session.lifecycle import Lifecycle
from easyv2v.session.link import LinkSupervisor
from easyv2v.session.options import PROFILES, check_options, tool_names
from easyv2v.session.ports import AppCommand, Parts
from easyv2v.session.uplink import Uplink
from easyv2v.steering import planner
from easyv2v.steering.api import Steering
from easyv2v.steering.delivery import Delivery
from easyv2v.steering.directives import Directive, Say, StageNote
from easyv2v.steering.floor import FloorTracker
from easyv2v.steering.receipts import ReceiptBook, Route
from easyv2v.steering.stages import Stage, StageMachine, check_guidance
from easyv2v.steering.store import DirectiveStore
from easyv2v.steering.verify import Verifier
from easyv2v.tools import ToolRule, ToolSpec, tool_spec
from easyv2v.types import TaskStatus
from easyv2v.view import Facts

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat, Speaker
    from easyv2v.brains.protocol import Brain, BrainInfo
    from easyv2v.journal.metrics import SessionReport
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import ToolDecl, VoiceModel
    from easyv2v.oversight import DirectorLike
    from easyv2v.profiles import Patience
    from easyv2v.steering.receipts import ReceiptRecord
    from easyv2v.tools import GateFn
    from easyv2v.transports.protocol import Transport
    from easyv2v.types import TaskRecord
    from easyv2v.view import ConversationView

E_ = TypeVar("E_")

_HANGUP_S = 2.0                                    # the transport's hang-up action may take this long
_HANDLER_QUEUE = 256
# for the end of a call: blocked synchronous agents, tools and checks may hold every thread of the loop's own pool
_LAST_THINGS = ThreadPoolExecutor(4, thread_name_prefix="easyv2v-end")
_DELTAS = (AssistantText, CallerPartial)           # a later event repeats what these said: the first to go from a full queue
_ENDED = frozenset({TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.STOPPED, TaskStatus.NOISE})


class Subscription(Protocol):
    def close(self) -> None: ...


class Tasks(Protocol):                            # session.tasks
    @property
    def all(self) -> tuple[TaskRecord, ...]: ...
    @property
    def active(self) -> TaskRecord | None: ...
    def ask(self, request: str) -> str: ...       # start a task from app code; returns its id
    async def stop(self, reason: str = "app") -> bool: ...     # returns once "stopped" is TRUE


class Session:
    """One conversation. Everything public is safe to call from tools, monitors, directors and handlers."""
    def __init__(
        self,
        *,
        model: VoiceModel | str = "openai/gpt-live-1.2",
        transport: Transport,
        instructions: str = "",                       # persona and style: how to talk
        briefing: str | Callable[[], Awaitable[str]] = "",   # facts to answer from at once; a loader gets 1.5 s
        agent: object | None = None,                  # any framework agent, Brain, or callable: what to do
        tools: Sequence[Callable[..., Any] | ToolSpec] = (),
        tool_rules: Mapping[str, ToolRule] | None = None,
        read_only: Sequence[str] = (),                # shorthand for ToolRule(effect="read")
        agent_can: Sequence[str] = (),                # what the backend does, for the voice prompt (5.10)
        delegate_when: Sequence[str] = (),
        dont_delegate_when: Sequence[str] = (),
        approvals: GateFn | None = None,              # answers framework approval pauses instead of the caller
        triage: Callable[[ConversationView], bool | Awaitable[bool]] | None = None,   # your recovery classifier
        stages: Sequence[Stage] = (),
        directors: Sequence[DirectorLike] = (),
        monitors: Sequence[Monitor] = (),
        greeting: str | Clip | Say | None = None,     # a str is WHAT TO SAY, paraphrased; never an instruction
        speaker: Speaker | None = None,
        voice: str | None = None,
        language: str | None = None,                  # None: no "Speak ..." line; phrase tables default to English
        profile: Profile | Literal["fast", "balanced", "strict"] = "balanced",
        patience: Patience | None = None,             # None: the profile's
        bridge: BridgePolicy = BridgePolicy(),
        behaviour: Mapping[str, Any] | None = None,   # overrides for the per-model table
        idle: IdlePolicy | Literal["auto"] | None = "auto",          # auto: on for phone transports, off elsewhere
        limits: Limits = Limits(),
        facts: Mapping[str, Any] | None = None,
        deps: Any = None,
        conversation_id: str | None = None,           # the agent's memory key; default (None or "") = session id
        provider_options: Mapping[str, Any] | None = None,   # raw provider fields, merged last into the setup (SessionSetup.extra)
        journal: Path | bool = True,
    ) -> None:
        # keeps its Journal as `self._journal`: the test kit reads records() from it while the call is live
        info = transport.info
        if not isinstance(instructions, str):
            raise error("E101", message=f"the first argument is the voice persona, not {type(instructions).__name__}",
                        fix="the first argument is the voice persona; pass your agent as `agent=`")
        check_options({
            "briefing": briefing, "tools": tools, "tool_rules": tool_rules, "read_only": read_only, "agent_can": agent_can,
            "delegate_when": delegate_when, "dont_delegate_when": dont_delegate_when, "approvals": approvals, "triage": triage,
            "stages": stages, "directors": directors, "monitors": monitors, "greeting": greeting, "speaker": speaker,
            "voice": voice, "language": language, "profile": profile, "bridge": bridge, "behaviour": behaviour, "idle": idle,
            "limits": limits, "provider_options": provider_options, "journal": journal})
        self._profile = chosen = _profile(profile)
        resolved = resolve(model, profile=chosen, patience=patience, overrides=behaviour, transport=info)
        row = resolved.row
        self._resolved, self._transport = resolved, transport
        self._brain: Brain | None = adapt_agent(agent) if agent is not None else None
        self._specs = {spec.name: spec for spec in map(tool_spec, tools)}
        known = {spec.name: spec for spec in getattr(self._brain, "tool_specs", ())} | self._specs     # with the agent's own
        self._rules = _rules(known, tool_rules or {}, tool_names(read_only))
        _check_tools(known, self._rules, self._brain, stages, row, chosen)
        check_guidance(stages, row)
        _check_greeting(greeting, stages, row, chosen, planner.PlanContext(
            has_speaker=speaker is not None, has_stages=bool(stages), precision=info.precision))
        _check_clips(greeting, bridge.waiting_clip, resolved.transport_out, speaker is not None)
        self.id = f"s_{secrets.token_hex(8)}"
        self.conversation_id = conversation_id or self.id
        self.caller_id = info.caller_id
        spoken = language or "en"
        self._journal = Journal(_journal_path(journal, self.id), session_id=self.id,
                                wire=os.environ.get("EASYV2V_WIRE") == "1")
        self._journal_open = False
        self._unchecked = _unchecked(self._brain, known, self._rules, stages)
        self._notes = _notes(self._brain, self._rules, agent_can, monitors, chosen, spoken, asks=approvals is None,
                             unchecked=self._unchecked)
        self._streams: list[_Stream] = []
        self._workers: set[asyncio.Task[None]] = set()
        self._closed = asyncio.Event()
        self._final: asyncio.Future[SessionReport] | None = None
        self._hooks: list[Callable[[Session], object]] = []          # VoiceApp.on_session appends its handlers before start()
        loader = None if isinstance(briefing, str) else briefing
        if idle == "auto":
            idle = IdlePolicy() if info.phone else None
        shell = Shell(
            session_id=self.id, conversation_id=self.conversation_id, tag=secrets.token_hex(2), info=info,
            ids=IdSource(self.id), facts=Facts(facts, on_change=lambda keys: self._core.facts_changed(keys)), policy=bridge,
            limits=limits, write=lambda name, data, cause: self._journal.write(name, data, cause=cause), publish=self._publish,
            leave=lambda reason: self._lifecycle.begin(reason), hang_up=self._hang_up, caller_id=self.caller_id,
            language=spoken, persona=instructions, briefing=briefing if isinstance(briefing, str) else "",
            prompt_language=language, has_agent=self._brain is not None, agent_can=_abilities(agent_can, self._brain),
            delegate_when=(*(rule.when for rule in self._rules.values() if rule.when), *delegate_when),
            dont_delegate_when=tuple(dont_delegate_when), tools=self._declared, stages=tuple(stages), greeting=greeting,
            idle=idle, speaker=speaker, deps=deps)
        self.facts = shell.facts
        self._core = core = Core(shell)
        core.model_rate = resolved.model_out.rate
        parts = self._parts(self._build(core, stages, directors, monitors, approvals, triage))
        self._link = LinkSupervisor(
            core, parts, resolved, desired=core.desired, has_agent=self._brain is not None,
            greeting=greeting if isinstance(greeting, str) else None, voice=voice, extra=provider_options,
            on_fatal=lambda failure: self._lifecycle.begin(failure.code))
        core.attach(parts, self._link)
        self.steer, self.stages = parts.steering, parts.stages
        self.tasks: Tasks = _Tasks(core)
        self._uplink = Uplink(
            source=resolved.transport_in, target=resolved.model_in, echo=info.echo, push=self._link.push_audio,
            post=core.post, feed_silence=lambda: core.feed_silence, deaf=lambda: core.deaf,
            voice_audible=lambda: parts.player.audible)
        core.received_ms = lambda: self._uplink.received_ms
        core.last_voiced = lambda: self._uplink.last_voiced_at
        self._journal.fences = core.fences
        self._digest = self._link.prepare().digest()                 # runs model.check(): keys and ranges, before any I/O
        self._lifecycle = Lifecycle(
            core, transport, self._uplink,
            open_transport=lambda: transport.open(resolved.transport_in, resolved.transport_out),
            briefing=self._brief(loader) if loader is not None else None, hooks=(), opened=self._open, finish=self._finish)

    id: str
    conversation_id: str
    caller_id: str | None
    steer: Steering
    stages: StageMachine
    facts: Facts
    tasks: Tasks

    # ---- construction ----
    def _build(self, core: Core, stages: Sequence[Stage], directors: Sequence[DirectorLike], monitors: Sequence[Monitor],
               approver: GateFn | None, triage: Callable[[ConversationView], bool | Awaitable[bool]] | None) -> Parts:
        """The components, in the order of 5.9: each is given the ones before it."""
        resolved, shell = self._resolved, core.shell
        row, profile, language = resolved.row, self._profile, shell.language
        player = Player(self._transport, row, model_format=resolved.model_out, transport_format=resolved.transport_out,
                        hold_ms=profile.hold_ms, hold_timeout=profile.hold_timeout)
        floor, delivery, receipts = FloorTracker(row), Delivery(row), ReceiptBook(core)
        verifier, store = Verifier(row, language), DirectiveStore()
        context = planner.PlanContext(has_speaker=core.has_speaker, has_stages=bool(stages), precision=shell.info.precision)
        steering = Steering(receipts, row, profile, core, lambda: context)
        machine = StageMachine(stages, on_commit=core.on_commit)
        ledger = TaskLedger(self.conversation_id)
        approvals = Approvals(ledger, row, shell.policy, language, core)
        gateway = Gateway(ledger, machine, self._rules, self._specs, row, profile, shell.policy, approvals, approver, core)
        results = Results(ledger, row, profile, shell.policy, core)
        results.language = language
        requests = RequestBuilder(shell.policy)
        requests.stages, requests.language = machine if stages else None, language
        bridge = Bridge(ledger, gateway, results, approvals, requests, self._brain, row, shell.policy, core)
        bridge.patience, bridge.language = resolved.patience, language
        recovery = Recovery(ledger, bridge, row, profile, language, triage, core)
        oversight = Oversight(directors, monitors, profile, shell.policy, row, language, core)
        return Parts(row, profile, player, floor, delivery, receipts, verifier, store, steering, machine, ledger, gateway,
                     bridge, results, recovery, approvals, oversight)

    def _parts(self, parts: Parts) -> Parts:
        """For tests: a subclass can replace components here, before anything is connected."""
        return parts

    def _declared(self) -> tuple[ToolDecl, ...]:
        """The functions that the voice model itself may call now."""
        caps, stages = self._resolved.row.capabilities, self._core.parts.stages
        if not caps.voice_tools:
            return ()
        exposed = [] if self._brain is not None else [
            replace(spec, rule=self._rules[spec.name]) for spec in self._specs.values() if stages.allows(spec.name) is None]
        return tool_decls(exposed, has_agent=self._brain is not None, agent_can=self._core.shell.agent_can,
                          delegate_when=self._core.shell.delegate_when, blocking=caps.blocking_tools)

    # ---- what can be read ----
    @property
    def row(self) -> ModelRow:
        return self._resolved.row

    @property
    def view(self) -> ConversationView:
        return self._core.call_handle().view

    @property
    def journal_path(self) -> Path | None:
        return self._journal.path

    def report(self) -> SessionReport:
        # live; the same code runs over a saved journal
        return report_from(self._journal.records())

    # ---- start and stop ----
    async def __aenter__(self) -> Session:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop(force=exc[0] is not None)

    async def start(self) -> None:
        self._lifecycle.hooks = [self._hook(fn) for fn in self._hooks]
        await self._lifecycle.start()

    async def stop(self, *, force: bool = False) -> SessionReport:
        # idempotent; joins a running stop; safe inside handlers
        self._open_journal()                                         # a session that never started ends like any other
        await self._lifecycle.stop(force=force)
        return await self._final_report()

    async def wait_closed(self) -> SessionReport:
        await self._closed.wait()
        return await self._final_report()

    async def _final_report(self) -> SessionReport:
        """Built once, and in a thread: after a long call it takes long enough to be heard in the other calls of this loop."""
        if self._final is None:
            self._final = asyncio.get_running_loop().run_in_executor(
                _LAST_THINGS, report_from, tuple(self._journal.records()))
        return await asyncio.shield(self._final)

    def _open_journal(self) -> None:
        """The session's clock starts, and line 1 says what is running (5.15)."""
        if self._journal_open:
            return
        self._journal_open = True
        row, stages = self._resolved.row, self._core.shell.stages
        self._journal.write("header", {
            "model": self._resolved.model.name, "row": row, "row_digest": self._row_digest, "setup_digest": self._digest,
            "prompt_version": PROMPT_VERSION.get(row.capabilities.prompt_family), "profile": self._core.parts.profile,
            "patience": self._resolved.patience, "transport": self._transport.info, "language": self._core.shell.language,
            "stages": [stage.name for stage in stages],
            "tools": {name: {"effect": rule.effect, "stages": [stage.name for stage in stages if rule.any_stage or (
                (scope := stage.tool_names()) is None or name in scope)]} for name, rule in self._rules.items()},
            "agent": self._agent_info, "conversation_id": self.conversation_id, "notes": self._notes})
        self._core.begin()
        for stream in self._streams:
            self._start_worker(stream)

    def _open(self) -> None:
        self._open_journal()
        self._core.emit(SessionStarted(
            model=self._resolved.model.name, transport=self._transport.info.name, profile=self._core.parts.profile.name,
            patience=self._resolved.patience, conversation_id=self.conversation_id, row_digest=self._row_digest,
            agent=self._agent_info, notes=self._notes))

    @property
    def _agent_info(self) -> BrainInfo | None:
        return self._brain.info if self._brain is not None else None

    @property
    def _row_digest(self) -> str:
        return hashlib.sha256(repr(self._resolved.row).encode()).hexdigest()

    def _brief(self, loader: Callable[[], Awaitable[str]]) -> Callable[[], Coroutine[Any, Any, object]]:
        async def load() -> None:
            loaded: object = loader()
            text = str(await loaded if inspect.isawaitable(loaded) else loaded)
            if self._link.up:                                        # too late for the prompt: a fact, where that is possible
                self.steer.note(text, key="briefing")
            self._core.shell.briefing = text
        return load

    def _hook(self, fn: Callable[[Session], object]) -> Callable[[], Coroutine[Any, Any, object]]:
        async def call() -> object:
            result = fn(self)
            return await result if inspect.isawaitable(result) else result
        return call

    def _hang_up(self, reason: str) -> None:
        async def hang_up() -> None:
            try:
                if "hangup" in self._transport.info.actions:
                    async with asyncio.timeout(_HANGUP_S):
                        await self._transport.perform("hangup")
            finally:
                self._lifecycle.begin(reason)
        self._core.spawn("hangup", hang_up())

    async def _finish(self, budget_s: float) -> None:
        """Step 8 of the stop."""
        try:
            truth = getattr(self._transport, "ground_truth", None)
            spoken = truth() if callable(truth) else None
            if spoken is not None:
                self._journal.write("played_words", {"words": spoken})
            for stream in self._streams:
                stream.end()
            if waiting := self._workers - self._lifecycle.callers:
                _, slow = await asyncio.wait(waiting, timeout=budget_s * 0.6)
                for task in slow:
                    task.cancel()
            self._core.flush()
            await asyncio.get_running_loop().run_in_executor(_LAST_THINGS, self._journal.close)
        finally:
            self._closed.set()

    # ---- events ----
    def _publish(self, event: Event) -> None:
        for stream in self._streams:
            stream.put(event)
        if self._unchecked and isinstance(event, ToolRequested):
            self._look_for_misspelling(event.call.name)

    def _look_for_misspelling(self, name: str) -> None:
        """The first proof of what a tool is called, where the agent does not list its tools."""
        if name in self._unchecked:
            self._unchecked.discard(name)
        elif near := words.did_you_mean(name, self._unchecked):
            self._unchecked.discard(near)
            self._core.emit(Problem(code="unknown_tool", fatal=False, message=(
                f"the agent called {name!r}, which no rule and no stage names. {near!r} is named and was never called: if it "
                "is a misspelling, what you wrote for it does not protect this tool")))

    def subscribe(self, event: type[E_], handler: Callable[[E_], object]) -> Subscription:
        return self._listen({cast("type[Event]", event): cast("Callable[[Any], object]", handler)})

    def on(self, *, caller_said: Callable[[str], object] | None = None,
           assistant_said: Callable[[str], object] | None = None,
           stage_changed: Callable[[str], object] | None = None,
           task: Callable[[TaskRecord], object] | None = None,
           steered: Callable[[ReceiptRecord], object] | None = None,
           error: Callable[[str], object] | None = None) -> Subscription:
        handlers: dict[type[Event], Callable[[Any], object]] = {}
        if caller_said is not None:
            handlers[CallerSaid] = lambda ev: caller_said(ev.text)
        if assistant_said is not None:
            handlers[AssistantSaid] = lambda ev: assistant_said(ev.text)
        if stage_changed is not None:
            handlers[StageChanged] = lambda ev: stage_changed(ev.after)
        if task is not None:
            handlers[TaskChanged] = lambda ev: task(ev.task)
        if steered is not None:
            handlers[DirectiveState] = lambda ev: steered(ev.record)
        if error is not None:
            handlers[Problem] = lambda ev: error(f"{ev.code}: {ev.message}")
        return self._listen(handlers)

    def events(self, *, maxsize: int = 256) -> AsyncIterator[Event]:
        # bounded queue per consumer, off the audio path
        stream = _Stream((Event,), maxsize, self._lagged)
        self._add_stream(stream)
        return stream

    def _listen(self, handlers: Mapping[type[Event], Callable[[Any], object]]) -> _Stream:
        stream = _Stream(tuple(handlers), _HANDLER_QUEUE, self._lagged)
        stream.handlers = handlers
        self._add_stream(stream)
        return stream

    def _add_stream(self, stream: _Stream) -> None:
        def add() -> None:
            if self._closed.is_set():
                stream.end()
            self._streams = [old for old in self._streams if not old.closed] + [stream]
            if self._core.host.loop is not None:
                self._start_worker(stream)
        if self._core.on_loop or self._core.host.loop is None:
            add()
        else:
            self._core.host.loop.call_soon_threadsafe(add)

    def _start_worker(self, stream: _Stream) -> None:
        if stream.handlers:
            task = asyncio.get_running_loop().create_task(self._handle(stream), name="events")
            self._workers.add(task)
            task.add_done_callback(self._workers.discard)

    async def _handle(self, stream: _Stream) -> None:
        """One consumer. A handler that fails is reported, and gets the next event all the same."""
        async for event in stream:
            for kind, handler in (stream.handlers or {}).items():
                if not isinstance(event, kind):
                    continue
                try:
                    result = handler(event)
                    if inspect.isawaitable(result):
                        await result
                except Exception as failure:
                    if isinstance(event, Problem):                   # reporting this would call the same handler again
                        self._core.journal("handler_failed", {"event": "problem", "error": repr(failure)})
                    else:
                        self._core.emit(Problem(code="handler_failed", message=f"{type(event).__name__}: {failure!r}",
                                                fatal=False))

    def _lagged(self, dropped: int) -> None:
        self._core.emit(ConsumerLagged(dropped=dropped))

    # ---- what can be asked ----
    def mute(self, on: bool = True) -> None:
        # sends silence, never nothing; does NOT silence the model
        self._core.post(AppCommand(at=self._core.now, name="mute", args={"on": on}))

    async def rebase(self, reason: str = "app") -> None:
        # new provider session from desired state; class RECONNECT
        await self._link.rebase(reason)

    def end_call(self, *, after: Clip | str | None = None, reason: str = "") -> None:
        self._core.end_call(after=after, reason=reason)


class _Stream:
    """The bounded queue of one consumer. When it is full the oldest delta event goes, or else the oldest event, and the
    consumer is told how many went."""
    def __init__(self, kinds: tuple[type[Event], ...], maxsize: int, lagged: Callable[[int], None]) -> None:
        self.handlers: Mapping[type[Event], Callable[[Any], object]] | None = None
        self.closed = False
        self._kinds, self._size, self._lagged = kinds, max(1, maxsize), lagged
        self._waiting: deque[Event] = deque()
        self._dropped = 0
        self._ended = False
        self._wake = asyncio.Event()

    def put(self, event: Event) -> None:
        if self._ended or not isinstance(event, self._kinds):
            return
        if len(self._waiting) >= self._size:
            delta = next((old for old in self._waiting if isinstance(old, _DELTAS)), None)
            if delta is not None:
                self._waiting.remove(delta)
            else:
                self._waiting.popleft()
            self._dropped += 1
        self._waiting.append(event)
        self._wake.set()

    def end(self) -> None:
        """No more events come; those that wait are still delivered."""
        self._ended = True
        self._wake.set()

    def close(self) -> None:
        self.closed = True
        self._waiting.clear()
        self.end()

    def __aiter__(self) -> _Stream:
        return self

    async def __anext__(self) -> Event:
        while not self._waiting:
            if self._ended:
                raise StopAsyncIteration
            self._wake.clear()
            await self._wake.wait()
        if self._dropped:
            dropped, self._dropped = self._dropped, 0
            self._lagged(dropped)
        return self._waiting.popleft()


class _Tasks:
    def __init__(self, core: Core) -> None:
        self._core = core

    @property
    def all(self) -> tuple[TaskRecord, ...]:
        return self._core.parts.ledger.all

    @property
    def active(self) -> TaskRecord | None:
        return self._core.parts.ledger.active

    def ask(self, request: str) -> str:
        started = self._core.on_the_loop(lambda: self._core.start_task(request), "")
        if not started:
            raise error("E408", message="the session did not answer: it has closed, or its loop is blocked")
        return started

    async def stop(self, reason: str = "app") -> bool:
        """False: there was nothing to stop. The writes of a stopped task may still run, so this waits for them."""
        core, record = self._core, self.active
        if record is None or not core.on_the_loop(lambda: core.parts.bridge.stop(reason, core.now), False):
            return False
        while core.parts.ledger.get(record.id).status not in _ENDED and not core.closing:
            await asyncio.sleep(0.02)
        return core.parts.ledger.get(record.id).status is TaskStatus.STOPPED


# ---- validation ----------------------------------------------------------------------------------------------
def _profile(value: Profile | str) -> Profile:
    if isinstance(value, Profile):
        return value
    if isinstance(value, str) and value in PROFILES:
        return PROFILES[value]
    near = words.did_you_mean(str(value), PROFILES)
    raise error("E101", message=f"profile={value!r} is not a profile",
                fix=f"use {near!r}" if near else "use \"fast\", \"balanced\", \"strict\" or a Profile")


def _check_clips(greeting: str | Clip | Say | None, waiting: Clip | None, out: AudioFormat, has_speaker: bool) -> None:
    """Recordings that will be needed in mid-call must be playable."""
    if isinstance(greeting, Say):
        greeting = greeting.line if greeting.exact == "guaranteed" else None
    for clip in (greeting, waiting):
        if not isinstance(clip, Clip):
            continue
        if not clip.pcm:
            if not has_speaker:
                raise error("E404", message=f"the clip {clip.id!r} has no audio, and there is no speaker=")
        elif not can_convert(clip.format, out):
            raise error("E103", message=f"the clip {clip.id!r} is {clip.format.rate} Hz {clip.format.encoding}; "
                                        "this transport cannot play it")


def _rules(specs: Mapping[str, ToolSpec], given: Mapping[str, ToolRule], read_only: Sequence[str]) -> dict[str, ToolRule]:
    """One rule per tool name: the tool's own, replaced by tool_rules=, made a read by read_only=."""
    rules = {name: spec.rule for name, spec in specs.items()} | dict(given)
    for name in read_only:
        rules[name] = replace(rules.get(name, ToolRule()), effect="read")
    return rules


def _named(stages: Sequence[Stage]) -> dict[str, None]:
    """The tools that stages name, in order."""
    return dict.fromkeys(name for stage in stages if isinstance(stage.tools, Sequence) for name in stage.tool_names() or ())


def _unchecked(brain: Brain | None, specs: Mapping[str, ToolSpec], rules: Mapping[str, ToolRule],
               stages: Sequence[Stage]) -> set[str]:
    """Names that may be misspelled: they are in a policy, and the agent does not say which tools it has."""
    return set() if brain is None or brain.info.tool_list is not None else {*rules, *_named(stages)} - set(specs)


_ELSEWHERE = frozenset({"$ref", "allOf", "anyOf", "oneOf", "patternProperties"})       # more parameters may be named there


def _check_questions(specs: Mapping[str, ToolSpec], rules: Mapping[str, ToolRule]) -> None:
    """A confirm= template may use the parameters of its tool. Only a tool whose parameters are known can be checked."""
    for name, rule in rules.items():
        if name not in specs or not isinstance(rule.confirm, str):
            continue
        try:
            fields = [re.split(r"[.\[]", part[1])[0] for part in string.Formatter().parse(rule.confirm) if part[1] is not None]
        except ValueError as failure:
            raise error("E107", name=name, message=f"confirm= of {name} is no template: {failure}",
                        fix="write {day} for the argument day, and {{ for a brace") from failure
        schema = specs[name].parameters
        if "properties" not in schema or schema.get("additionalProperties") or _ELSEWHERE & schema.keys():
            continue
        takes = schema["properties"]
        for field in fields:
            if field not in takes:
                near = words.did_you_mean(field, takes)
                raise error("E107", name=name, message=f"confirm= of {name} uses {{{field}}}, and the tool takes "
                                                       f"{', '.join(takes) or 'no arguments'}",
                            fix=f"did you mean {{{near}}}?" if near else "use the names of the tool's parameters")


def _asks(rule: ToolRule, profile: Profile) -> bool:
    """Does this rule need the caller's yes?"""
    return rule.confirm is not None or (rule.gate is None and (
        rule.effect == "irreversible" or (rule.effect == "write" and profile.confirm_writes == "all")))


def _check_tools(specs: Mapping[str, ToolSpec], rules: Mapping[str, ToolRule], brain: Brain | None, stages: Sequence[Stage],
                 row: ModelRow, profile: Profile) -> None:
    """Every policy must be enforceable, and must name something that exists (5.7)."""
    if specs and brain is None and not row.capabilities.voice_tools:
        raise error("E106")
    named = _named(stages)
    _check_questions(specs, rules)
    if brain is None:
        known: set[str] | None = set(specs)
    else:
        info = brain.info
        known = None if info.tool_list is None else {name for name, _ in info.tool_list} | set(info.ungated) | set(specs)
        if info.tools is ToolControl.NONE and (rules or named):
            raise error("E108", message=f"{info.name} runs its tools where easyv2v cannot see them, so the rules for "
                                        f"{', '.join([*rules, *named])} would protect nothing")
        if info.tools is ToolControl.ABORT:
            for name, rule in rules.items():
                if _asks(rule, profile):
                    raise error("E108", message=f"{name} needs the caller's yes, and a tool of {info.name} cannot wait for it: "
                                                "a refused call ends the whole run")
        for name in info.ungated:
            own = rules.get(name)
            if name in named or (own is not None and (own.gate is not None or _asks(own, profile))):
                raise error("E108", message=f"{name} runs at its provider or inside {info.name}, where no check can stop it, so "
                                            f"{'the stage' if name in named else 'the rule'} that names it would protect nothing")
    if known is None:
        return
    for name in [*rules, *named]:
        if name not in known:
            near = words.did_you_mean(name, known)
            raise error("E107", name=name, message=f"there is no tool named {name!r}",
                        fix=f"did you mean {near!r}?" if near else f"use one of: {', '.join(sorted(known)) or '(no tools)'}")


def _check_greeting(greeting: str | Clip | Say | None, stages: Sequence[Stage], row: ModelRow, profile: Profile,
                    context: planner.PlanContext) -> None:
    """What the app has already said it will ask for must be possible on this model."""
    asked: list[tuple[str, Directive]] = [("greeting=", greeting)] if isinstance(greeting, Say) else []
    asked += [(f"enter= of stage {stage.name!r}", item) for stage in stages for item in getattr(stage, "enter", ())]
    for where, directive in asked:
        plan = planner.plan(directive, row, profile, context)
        if plan.route is Route.REFUSED and not isinstance(directive, StageNote):
            raise error((plan.refusal or "E403").removeprefix("EASYV2V_"), message=f"{where}: {plan.degraded}")


def _abilities(given: Sequence[str], brain: Brain | None) -> tuple[str, ...]:
    if given or brain is None or brain.info.tool_list is None:
        return tuple(given)
    return tuple(about or name.replace("_", " ") for name, about in brain.info.tool_list)


def _notes(brain: Brain | None, rules: Mapping[str, ToolRule], agent_can: Sequence[str], monitors: Sequence[Monitor],
           profile: Profile, language: str, *, asks: bool, unchecked: Collection[str] = ()) -> tuple[str, ...]:
    """What the app should know at startup; in SessionStarted and in the journal's header. `asks`: the caller approves."""
    notes = []
    if not words.has_table(language):
        notes.append(f"W111: {error('W111').message} ({language!r})")
    if brain is not None:
        info = brain.info
        if info.tool_list is None and not agent_can:
            notes.append(f"W107: {error('W107').message}")
        if undeclared := [name for name, _ in info.tool_list or () if name not in rules]:
            notes.append(f"treated as writes, because no rule declares them: {', '.join(undeclared)}")
        if unchecked:
            notes.append(f"the agent does not list its tools, so the spelling of these was not checked: {', '.join(sorted(unchecked))}")
        if info.ungated:
            notes.append(f"these tools do not pass the gate: {', '.join(info.ungated)}")
        if waiting := asks and sorted(info.needs_approval - {name for name, rule in rules.items() if rule.gate is not None}):
            notes.append(f"W106: {error('W106').message}: {', '.join(waiting)}")
        notes += info.notes
    if profile.hold == "never" and any(monitor.mode == "hold" for monitor in monitors):
        notes.append(f"W110: {error('W110').message}")
    return tuple(dict.fromkeys(notes))


def _journal_path(journal: Path | bool, session_id: str) -> Path | None:
    if journal is False or os.environ.get("EASYV2V_JOURNAL", "").lower() == "off":
        return None
    return Path(".easyv2v") / "sessions" / f"{session_id}.jsonl" if journal is True else Path(journal)
