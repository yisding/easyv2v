"""`VoiceApp`: a reusable description of a voice agent."""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import importlib.util
import logging
import os
import re
import shutil
import sys
import textwrap
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, TypeVar, Unpack, get_args

from easyv2v import events as ev
from easyv2v.brains.protocol import adapt_agent
from easyv2v.errors import _REGISTRY, EasyV2VError, Issue, error, explain
from easyv2v.journal.metrics import render_timeline
from easyv2v.journal.writer import Journal
from easyv2v.models.table import resolve, voice_model
from easyv2v.oversight import Monitor
from easyv2v.profiles import BALANCED, FAST, STRICT, BridgePolicy, Limits, Profile
from easyv2v.session.session import Session
from easyv2v.steering.stages import StageMachine
from easyv2v.text import did_you_mean, has_table
from easyv2v.tools import ToolRule, tool_spec
from easyv2v.types import Strength, TaskStatus
from easyv2v.view import ConversationView, Facts

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip, Speaker
    from easyv2v.brains.protocol import Brain
    from easyv2v.journal.metrics import SessionReport
    from easyv2v.models.capabilities import ModelRow, Setting
    from easyv2v.models.protocol import ModelLink, SessionSetup, VoiceModel, WireTap
    from easyv2v.models.table import Resolved
    from easyv2v.oversight import DirectorLike
    from easyv2v.profiles import IdlePolicy, Patience
    from easyv2v.steering.directives import Say
    from easyv2v.steering.stages import Stage
    from easyv2v.tools import GateFn, ToolSpec
    from easyv2v.transports.protocol import Transport, TransportInfo

Mode = Literal["local", "browser", "twilio"]


class SessionOptions(TypedDict, total=False):
    """Every Session keyword that VoiceApp passes through. Typed, so a misspelled keyword fails mypy, not the call."""
    briefing: str | Callable[[], Awaitable[str]]
    tools: Sequence[Callable[..., Any] | ToolSpec]
    tool_rules: Mapping[str, ToolRule]
    read_only: Sequence[str]
    agent_can: Sequence[str]
    delegate_when: Sequence[str]
    dont_delegate_when: Sequence[str]
    approvals: GateFn
    triage: Callable[[ConversationView], bool | Awaitable[bool]]
    stages: Sequence[Stage]
    directors: Sequence[DirectorLike]
    monitors: Sequence[Monitor]
    greeting: str | Clip | Say
    speaker: Speaker
    voice: str
    language: str
    profile: Profile | Literal["fast", "balanced", "strict"]
    patience: Patience
    bridge: BridgePolicy
    behaviour: Mapping[str, Any]
    idle: IdlePolicy | Literal["auto"] | None
    limits: Limits
    provider_options: Mapping[str, Any]
    journal: Path | bool


class VoiceApp:
    """A reusable description of the agent. Holds no per-call state: the same keywords as Session minus transport."""
    def __init__(self, instructions: str = "", *, model: VoiceModel | str = "openai/gpt-live-1.2",
                 agent: object | None = None,
                 conversation_id: Callable[[TransportInfo], str | None] | None = None,   # per call; None or "" = the session id
                 facts: Mapping[str, Any] | Callable[[], Mapping[str, Any]] | None = None,   # a mapping is copied per call
                 deps: Callable[[TransportInfo], Any] | Any = None,
                 **session_options: Unpack[SessionOptions]) -> None:
        if not isinstance(instructions, str):
            raise error("E101", message=f"the first argument is the voice persona, not {type(instructions).__name__}",
                        fix="the first argument is the voice persona; pass your agent as `agent=`")
        options: dict[str, Any] = dict(session_options)
        _check_names(options)
        _check_kinds(model, facts, options)
        if conversation_id is not None and not callable(conversation_id):
            raise error("E112", message=f"conversation_id={conversation_id!r} would give every caller the same memory",
                        fix="pass a function of the call: conversation_id=lambda info: info.caller_id")
        for name, value in {"agent": agent, "facts": facts, "deps": deps, **options}.items():
            _refuse_live(name, value)
        self.model = model                        # session() reads both for every call;
        self.agent = agent                        # rehearse() replaces them on a shallow copy of the app
        self._instructions, self._options = instructions, options
        self._conversation_id, self._facts, self._deps = conversation_id, facts, deps
        self._handlers: list[Callable[[Session], object]] = []
        if options.get("tools") and agent is None and not voice_model(model).row().capabilities.voice_tools:
            raise error("E106")

    def on_session(self, fn: Callable[[Session], object]) -> Callable[[Session], object]:
        # sees every live call
        """Also as a decorator. The handler starts while the call connects; the greeting waits for it for up to 1.5 s."""
        if not callable(fn):
            raise error("E101", message=f"on_session takes a function of the Session, not {type(fn).__name__}",
                        fix="write @app.on_session above `async def each_call(session): ...`")
        self._handlers.append(fn)
        return fn

    def run(self, mode: Mode, *, host: str = "127.0.0.1", port: int = 8765, token: str | None = None,
            max_calls: int = 10, **transport_options: Any) -> None:
        # owns the loop
        if _inspecting:                                              # the CLI imports this module to look at the app
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise error("E101", message="run() starts an event loop of its own, and one is running already",
                        fix=f"use `await app.serve({mode!r})` here")
        try:
            asyncio.run(self.serve(mode, host=host, port=port, token=token, max_calls=max_calls, **transport_options))
        except KeyboardInterrupt:                                    # Ctrl-C is how such a program ends
            pass

    async def serve(self, mode: Mode, *, host: str = "127.0.0.1", port: int = 8765, token: str | None = None,
                    max_calls: int = 10, **transport_options: Any) -> None:
        """Everything is checked before anything is opened. "local" ends with its call, the others when cancelled."""
        if _inspecting:                                              # as run(): the CLI only looks
            return
        found = self._examine(mode, transport_options)
        for problem in found.problems:
            if _blocks(problem):
                raise problem
        if _talks():
            print(_banner(self, found, "local" if mode == "local" else f"{mode} on :{port}"), file=sys.stderr)
        for problem in found.problems:
            _log.warning("%s: %s. %s", problem.code, problem.message, problem.fix)
        if mode == "local":
            await self._call(found.transport)
        else:
            server = importlib.import_module("easyv2v.transports.server")
            await server.serve(mode, self._call, host=host, port=port, token=token, max_calls=max_calls, **transport_options)

    def session(self, transport: Transport, **overrides: Unpack[SessionOptions]) -> Session:
        """The Session of one call, not started. `overrides` replace the app's own options for this call."""
        changes: dict[str, Any] = dict(overrides)
        _check_names(changes)
        facts = self._facts() if callable(self._facts) else self._facts
        info = transport.info
        session = Session(
            model=self.model, transport=transport, instructions=self._instructions, agent=self.agent,
            facts=dict(facts) if facts is not None else None,
            deps=self._deps(info) if callable(self._deps) else self._deps,
            conversation_id=self._conversation_id(info) if self._conversation_id is not None else None,
            **self._options_with(changes))
        session._hooks.extend(self._handlers)
        return session

    def check(self) -> list[Issue]:
        # everything startup would complain about; opens nothing
        return [Issue(problem.code, problem.message, problem.fix, _blocks(problem)) for problem in self._examine().problems]

    # ---- one call ----
    async def _call(self, transport: Transport) -> None:
        session = self.session(transport)
        if _talks():
            _Console(session)
        async with session:
            report = await session.wait_closed()
        if report.reason.startswith(_PREFIX):
            _log.error("the call ended early.\n%s", _explained(report.reason))
        if _talks():
            print(_summary(report), file=sys.stderr)

    def _options_with(self, changes: Mapping[str, Any]) -> dict[str, Any]:
        options = {**self._options, **changes}
        if directors := options.get("directors"):          # a class with review() is a factory: one object per call
            options["directors"] = [item() if isinstance(item, type) else item for item in directors]
        return options

    # ---- validation ----
    def _examine(self, mode: Mode = "local", transport_options: Mapping[str, Any] | None = None) -> _Found:
        """Collects what is wrong instead of stopping at the first thing. The last word has the Session constructor, so the
        texts are the ones that a call would raise."""
        found = _Found(_transport_for(mode, transport_options or {}))
        options, attempt = self._options_with({}), found.attempt
        given = options.get("profile", BALANCED)
        found.profile = profile = _PROFILES.get(given, BALANCED) if isinstance(given, str) else given
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = attempt(lambda: voice_model(self.model))
            if self.agent is not None:
                found.brain = attempt(lambda: adapt_agent(self.agent))
            specs = [spec for tool in options.get("tools", ()) if (spec := attempt(partial(tool_spec, tool)))]
            attempt(lambda: StageMachine(options.get("stages", ())))
            if model is not None:
                found.resolved = resolved = attempt(lambda: resolve(
                    model, profile=profile, patience=options.get("patience"), overrides=options.get("behaviour"),
                    transport=found.transport.info))
                if resolved is not None:
                    attempt(lambda: resolved.setup(instructions=self._instructions, voice=options.get("voice")))
            keyless = _KeylessModel(model) if model is not None else None
            attempt(lambda: Session(**{                    # always: what a call would raise first is never left out
                **options, "model": keyless or self.model, "transport": found.transport, "instructions": self._instructions,
                "agent": found.brain or self.agent, "journal": False}))
            found.prompt = keyless.prompt if keyless is not None else ""
        if mode == "local" and transport_options is not None:
            attempt(lambda: _check_audio(found.transport.info))
        found.specs = tuple(spec.name for spec in specs)
        own = getattr(found.brain, "tool_specs", ())       # the agent runs these itself; the voice model does not see them
        rules = {spec.name: spec.rule for spec in (*own, *specs)} | dict(options.get("tool_rules") or {})
        found.rules = rules | {name: replace(rules.get(name, ToolRule()), effect="read") for name in options.get("read_only", ())}
        for notice in caught:
            found.add(_from_warning(str(notice.message)))
        for advice in _advice(self, found, options):
            found.add(advice)
        return found


_log = logging.getLogger("easyv2v")
_T = TypeVar("_T")
_PREFIX = "EASYV2V_"
_PROFILES: Mapping[str, Profile] = {profile.name: profile for profile in (FAST, BALANCED, STRICT)}
_LISTS = ("tools", "read_only", "agent_can", "delegate_when", "dont_delegate_when", "stages", "directors", "monitors")
_KINDS: Mapping[str, tuple[type, str, bool]] = {           # option -> (what it takes, in words, whether None is taken too)
    "tool_rules": (Mapping, "a mapping of tool names to ToolRule", True), "behaviour": (Mapping, "a mapping", True),
    "provider_options": (Mapping, "a mapping", True), "bridge": (BridgePolicy, "a BridgePolicy", False),
    "limits": (Limits, "a Limits", False)}
_ECHOES = ("headset", "aec", "open")
_CALL_HANDLE = ("steer", "facts", "conversation_id")       # protocols, so they are known by what they have
_TRANSPORT = ("info", "playhead", "write", "events")
_inspecting = False                                        # set by the CLI while it imports an app: run() does nothing


@dataclass
class _Found:
    """What an examination of the app has shown. The banner and the CLI print it."""
    transport: Any                                         # of the mode; not open
    problems: list[EasyV2VError] = field(default_factory=list)
    profile: Profile = BALANCED
    resolved: Resolved | None = None
    brain: Brain | None = None
    rules: Mapping[str, ToolRule] = field(default_factory=dict)
    specs: tuple[str, ...] = ()                            # the names in tools=
    prompt: str = ""                                       # the voice prompt of a call that starts now

    def add(self, problem: EasyV2VError | None) -> None:
        if problem is not None and (problem.code, problem.message) not in {(old.code, old.message) for old in self.problems}:
            self.problems.append(problem)

    def attempt(self, step: Callable[[], _T]) -> _T | None:
        try:
            return step()
        except EasyV2VError as problem:
            self.add(problem)
            return None


class _KeylessModel:
    """The voice model as a Session constructor sees it, except that a missing key does not hide what else is wrong."""
    def __init__(self, model: VoiceModel) -> None:
        self._model, self.prompt = model, ""

    @property
    def name(self) -> str:
        return self._model.name

    def row(self, *, thinking_level: str | None = None) -> ModelRow:
        return self._model.row(thinking_level=thinking_level)

    def check(self, setup: SessionSetup) -> None:
        self.prompt = setup.instructions
        try:
            self._model.check(setup)
        except EasyV2VError as problem:
            if problem.code != "EASYV2V_E201":
                raise

    async def connect(self, setup: SessionSetup, *, tap: WireTap, conn: int) -> ModelLink:
        raise RuntimeError("this model only checks; it never connects")


def _blocks(problem: EasyV2VError) -> bool:
    return problem.code.startswith(f"{_PREFIX}E") and problem.code != "EASYV2V_E411"      # E411: those tools are denied


def _check_names(options: Mapping[str, Any]) -> None:
    known = list(SessionOptions.__annotations__)
    for name, value in options.items():
        if name not in known:
            near = did_you_mean(name, [*known, "model", "agent", "conversation_id", "facts", "deps"])
            raise error("E101", option=name, message=f"there is no option {name!r}" + (f"; did you mean {near!r}?" if near else ""),
                        fix=f"write {near}=" if near else f"use one of {', '.join(known)}")
        if name in _LISTS and (isinstance(value, str) or not isinstance(value, Sequence)):
            shown = repr(value) if isinstance(value, str) else getattr(value, "__name__", type(value).__name__)
            raise error("E111", option=name, message=f"{name}= takes a list, not {shown}", fix=f"write {name}=[{shown}]")


def _check_kinds(model: object, facts: object, options: Mapping[str, Any]) -> None:
    """Values of a kind that would only fail deep inside a call, with a traceback. mypy sees them; not everybody runs it."""
    def wrong(name: str, takes: str, value: object, fix: str) -> EasyV2VError:
        given = value.__name__ if callable(value) and hasattr(value, "__name__") else type(value).__name__
        return error("E101", option=name, message=f"{name}= takes {takes}, not {given}", fix=fix)

    if not isinstance(model, str) and not all(callable(getattr(model, name, None)) for name in ("row", "check", "connect")):
        raise error("E102", message=f"model= takes the name of a voice model or a VoiceModel, not {type(model).__name__}",
                    fix='name the voice, for example model="openai/gpt-live-1.2", and pass your agent as `agent=`')
    if facts is not None and not isinstance(facts, Mapping) and not callable(facts):
        raise wrong("facts", "a mapping, or a function that returns one", facts, "write facts={...} or facts=lambda: {...}")
    for name, (kind, takes, or_none) in _KINDS.items():
        if name in options and not isinstance(options[name], kind) and not (or_none and options[name] is None):
            raise wrong(name, takes, options[name], f"pass {takes}")
    for name, rule in (options.get("tool_rules") or {}).items():
        if not isinstance(rule, ToolRule):
            raise wrong("tool_rules", "a ToolRule for each tool", rule, f"write tool_rules={{{name!r}: ToolRule(...)}}")
    for monitor in options.get("monitors", ()):
        if not isinstance(monitor, Monitor):               # a director may be a bare function; a monitor may not
            raise wrong("monitors", "Monitor objects", monitor, "wrap the check: monitors=[Monitor(check)]")


def _explained(code: str) -> str:
    """explain(), also for a code that an adapter of the app's own made up."""
    try:
        return explain(code)
    except EasyV2VError:
        return code


def _refuse_live(name: str, value: object) -> None:
    """E112: an object of one call in a description that serves many, directly or as an attribute of a director or monitor."""
    items: Sequence[object] = value if isinstance(value, list | tuple) else (value,)
    for item in items:
        inside = getattr(item, "__dict__", {}).values() if name in ("directors", "monitors") and not isinstance(item, type) else ()
        held = next((thing for thing in (item, *inside) if _is_live(thing)), None)
        if held is not None:
            what = f"a {type(held).__name__}" if held is item else f"a {type(item).__name__} that holds a {type(held).__name__}"
            raise error("E112", option=name, message=f"{name}= was given {what}, which belongs to one call",
                        fix={"directors": "pass a factory: the class itself in directors=[...] is built once per call",
                             "deps": "pass a factory: deps=lambda info: ...", "facts": "pass a factory: facts=lambda: {...}",
                             }.get(name, "pass a factory, or attach it to each call with @app.on_session"))


def _is_live(value: object) -> bool:
    if isinstance(value, type):
        return False
    return isinstance(value, Session | ConversationView | Facts) or any(
        all(hasattr(value, name) for name in names) for names in (_CALL_HANDLE, _TRANSPORT))


def _transport_for(mode: Mode, options: Mapping[str, Any]) -> Any:
    """The transport of a mode, not open: the one of the local call, and for a server one that only tells its `info`."""
    if mode not in get_args(Mode):
        near = did_you_mean(str(mode), get_args(Mode))
        raise error("E101", message=f"there is no mode {mode!r}", fix=f"use {near!r}" if near else
                    'use "local", "browser" or "twilio"')
    if mode == "local":
        for name, value in options.items():
            if name != "echo":
                raise error("E101", option=name, message=f"local has no transport option {name!r}", fix="it takes echo")
            if value is not None and value not in _ECHOES:
                near = did_you_mean(str(value), _ECHOES)
                raise error("E101", option=name, message=f"echo={value!r} is not an echo profile",
                            fix=f"use {near!r}" if near else 'use "headset", "aec" or "open"')
        return importlib.import_module("easyv2v.transports.local").LocalTransport(**options)
    module = importlib.import_module(f"easyv2v.transports.{mode}")
    return module.TwilioTransport(None, "") if mode == "twilio" else module.BrowserTransport(None)


def _check_audio(info: TransportInfo) -> None:
    """What LocalTransport.open() would say, before a session is paid for."""
    if importlib.util.find_spec("sounddevice") is None:
        raise error("E202", message="the microphone and speaker need the package sounddevice", fix='uv add "easyv2v[local]"')
    if info.echo == "aec" and importlib.util.find_spec("livekit") is None:
        raise error("E202", message='echo="aec" needs the package livekit', fix='uv add "easyv2v[aec]"')


def _from_warning(text: str) -> EasyV2VError | None:
    """A coded warning of a lower layer (the text of an EasyV2VError)."""
    said = re.match(rf"({_PREFIX}W\d+): (.*?)(?:\nFix: (.*?))?(?:\nRun `|$)", text, re.S)
    return EasyV2VError(said[1], said[2], said[3] or "") if said else None


# ---- warnings ------------------------------------------------------------------------------------------------
_ORDER = re.compile(r"\s*(please\s+)?(greet|say|ask|introduce|mention|explain|inform|remind|tell (?!me\b|us\b)|"
                    r"(begin|start|open) (by|with)\b|be (warm|friendly|polite|brief|kind)\b)", re.I)
_SCHEMA = re.compile(r"""["'](parameters|properties|inputSchema|input_schema)["']\s*:|["']type["']\s*:\s*["']function["']""")
_STEP = re.compile(r"^\s*(\d+[.)]|step \d+)\s", re.I | re.M)
_LONG_PROCEDURE = 6                                        # numbered steps


def _advice(app: VoiceApp, found: _Found, options: Mapping[str, Any]) -> list[EasyV2VError]:
    """The warnings that depend on the app as a whole. They stop nothing."""
    advice: list[EasyV2VError] = []

    def warn(code: str, detail: str = "") -> None:
        plain = error(code)
        advice.append(error(code, message=f"{plain.message}: {detail}") if detail else plain)

    persona, greeting = app._instructions, options.get("greeting")
    if _SCHEMA.search(persona) or len(_STEP.findall(persona)) >= _LONG_PROCEDURE:
        warn("W103")
    if isinstance(greeting, str) and _ORDER.match(greeting):
        warn("W109", repr(greeting if len(greeting) <= 60 else greeting[:57] + "..."))
    if found.profile.hold == "never" and any(monitor.mode == "hold" for monitor in options.get("monitors", ())):
        warn("W110")
    if not has_table(language := options.get("language") or "en"):
        warn("W111", repr(language))
    if found.brain is not None:
        info = found.brain.info
        for code in dict.fromkeys(note.partition(":")[0] for note in info.notes):
            if code in _REGISTRY:
                warn(code)
        if info.tool_list is None and not options.get("agent_can"):
            warn("W107")
        if (asked := _approved_by_caller(found)) and not options.get("approvals"):
            warn("W106", ", ".join(asked))
    if found.resolved is not None:
        row, patience = found.resolved.row, found.resolved.patience
        behaviour = row.behaviour
        if _used(behaviour.eagerness) and _chosen(behaviour.eagerness, patience) == "high":
            warn("W102")
        if patience == "brisk" and _used(behaviour.end_silence_ms) and (
                (_chosen(behaviour.end_silence_ms, "brisk") or 0) < (_chosen(behaviour.end_silence_ms, "normal") or 0)):
            warn("W108")
        if found.brain is not None and not _can_ask_for_speech(row) and not options.get("speaker"):
            warn("W104")
        writes = [name for name in _tool_names(found) if found.rules.get(name, ToolRule()).effect != "read"]
        if writes and not behaviour.allow_writes.value:
            warn("E411", ", ".join(writes))
    return advice


def _used(setting: Setting[Any]) -> bool:
    return not setting.source.startswith("n/a")


def _chosen(setting: Setting[Any], patience: str) -> Any:
    value = setting.value
    return value.get(patience, value.get("normal")) if isinstance(value, Mapping) else value


def _can_ask_for_speech(row: ModelRow) -> bool:
    caps = row.capabilities
    return any(channel.strength is not Strength.UNSUPPORTED for channel in (caps.request_speech, caps.append_rule))


def _tool_names(found: _Found) -> list[str]:
    """The agent's tools, then the ones that only a rule names. Where the agent lists its tools, a rule for none of them
    is a misspelling (E107), and no tool."""
    info = found.brain.info if found.brain is not None else None
    if info is None or info.tool_list is None:
        return list(found.rules)
    listed = [name for name, _ in info.tool_list]
    return listed + [name for name in found.rules if name not in listed and name in (*info.ungated, *found.specs)]


def _approved_by_caller(found: _Found) -> list[str]:
    """Tools whose framework pauses for an approval that no code of the app answers."""
    if found.brain is None:
        return []
    return sorted(name for name in found.brain.info.needs_approval if found.rules.get(name, ToolRule()).gate is None)


# ---- the startup banner --------------------------------------------------------------------------------------
_NO_TEXT = ("Experimental. This model accepts no text after start. Results can be spoken only while it has a tool call open; "
            "pass speaker= to be sure they are heard.")
_ECHO = {"headset": "headset: the caller can interrupt by voice",
         "aec": "echo cancellation: the caller can interrupt by voice",
         "open": "half duplex: the voice does not hear the caller while it speaks; press Enter to interrupt"}
_MEMORY = {"thread": "its own session, transactional", "window": "none of its own; recent turns are sent again", "none": "none"}


def _talks() -> bool:
    return sys.stderr.isatty() and os.environ.get("EASYV2V_QUIET") != "1"


def _version() -> str:
    try:
        return importlib.metadata.version("easyv2v")
    except importlib.metadata.PackageNotFoundError:
        return "(not installed)"


def _banner(app: VoiceApp, found: _Found, where: str) -> str:
    """What runs, what is enforced and what it costs. `found` has no blocking problem."""
    assert found.resolved is not None
    row, profile, options = found.resolved.row, found.profile, app._options
    behaviour, policy = row.behaviour, options.get("bridge", BridgePolicy())
    has_agent, name = found.brain is not None, found.resolved.model.name
    voice = f" (voice {options['voice']})" if options.get("voice") else ""
    lines = [("agent", _agent_line(found))]
    if tools := _tools_line(app, found):
        lines.append(("tools", tools))
    if options.get("stages"):
        lines.append(("stages", _path(options["stages"])))
    if has_agent:
        recovers, offers = (profile.recover_handoffs and behaviour.recover_handoffs.value,
                            profile.reoffer_unheard and behaviour.reoffer_unheard.value)
        lines += [("recovery", f"missed hand-offs: {_on(recovers)}   unheard answers: {_on(offers)}"),
                  ("waiting", _waiting_line(row, policy, options.get("speaker") is not None))]
    if hold := _hold_line(profile, options.get("monitors", ())):
        lines.append(("hold", hold))
    lines.append(("echo", _ECHO[found.transport.info.echo]))
    guesses = sum(_used(setting) and setting.grade == "provisional"
                  for setting in (getattr(behaviour, item.name) for item in fields(behaviour)))
    lines.append(("defaults", f"{guesses} are provisional on this model:  easyv2v doctor --model {name}"))
    journal = options.get("journal", True)
    off = journal is False or os.environ.get("EASYV2V_JOURNAL", "").lower() == "off"
    lines.append(("journal", "off: in memory only" if off else ".easyv2v/sessions/" if journal is True else str(journal)))
    text = [f"easyv2v {_version()}  {name}{voice}  profile {profile.name}  {where}"]
    if not _can_ask_for_speech(row):
        text.append(f"  {_NO_TEXT}" + ("" if behaviour.allow_writes.value else " Write tools are off."))
    for label, line in lines:
        first, *rest = line.split("\n")
        text += [f"  {label:<8} {first}", *(" " * 11 + more for more in rest)]
    return "\n".join(text)


def _on(value: object) -> str:
    return "on" if value else "off"


def _count(number: int, what: str) -> str:
    return f"{number} {what}" if number == 1 else f"{number} {what}s"


def _agent_line(found: _Found) -> str:
    if found.brain is None:
        if found.rules:
            return f"none: the voice calls {_count(len(found.rules), 'tool')} itself, each through the tool gate"
        return "none: the voice answers from its briefing, and a request to look something up is told that there is no backend"
    info = found.brain.info
    tools = "tools that cannot be listed" if info.tool_list is None else _count(len(info.tool_list), "tool")
    return f"{info.name}, {tools}. Tool gate: {info.tools.value}. Memory: {_MEMORY[info.memory]}"


def _tools_line(app: VoiceApp, found: _Found) -> str:
    """Each tool with its effect, who approves it and the stages that open it; then the undeclared ones."""
    stages, entries = app._options.get("stages", ()), []
    for name in _tool_names(found):
        rule = found.rules.get(name, ToolRule())
        notes: list[str] = [rule.effect]
        always_asked = rule.effect == "irreversible" or (rule.effect == "write" and found.profile.confirm_writes == "all")
        if rule.confirm is not None or (rule.gate is None and always_asked):
            notes.append("the caller confirms")
        elif name in _approved_by_caller(found):
            notes.append("your code approves" if app._options.get("approvals") else "the caller approves")
        if rule.gate is not None:
            notes.append("your code decides")
        open_in = [stage.name for stage in stages if (names := stage.tool_names()) is None or name in names]
        where = " [any stage]" if rule.any_stage else f" [{', '.join(open_in) or 'no stage'}]" if stages else ""
        entries.append(f"{name} ({', '.join(notes)}){where}")
    if found.brain is None and not entries:
        return ""
    undeclared = [name for name in _tool_names(found) if name not in found.rules]
    if found.brain is not None and found.brain.info.tool_list is None:
        entries.append("undeclared (treated as writes): cannot be listed")
    else:
        entries.append(f"undeclared (treated as writes): {', '.join(undeclared) or 'none'}"
                       + (f"; declare reads with read_only={undeclared[:1]}" if undeclared else ""))
    if found.brain is not None and found.brain.info.ungated:
        entries.append(f"not gated: {', '.join(found.brain.info.ungated)}")
    glued = "   ".join(entry.replace(" ", "\0") for entry in entries)     # a line break goes between entries, not into one
    return "\n".join(textwrap.wrap(glued, 96, break_long_words=False, break_on_hyphens=False)).replace("\0", " ")


def _path(stages: Sequence[Stage]) -> str:
    """The way through the first exits, then the stages beside it."""
    by_name = {stage.name: stage for stage in stages}
    way = [stages[0].name]
    while (ahead := next(iter(by_name[way[-1]].exit_map()), None)) is not None and ahead not in way:
        way.append(ahead)
    beside = [name for name in by_name if name not in way]
    return " -> ".join(way) + (f"   also: {', '.join(beside)}" if beside else "")


def _waiting_line(row: ModelRow, policy: BridgePolicy, has_speaker: bool) -> str:
    asked = (f"spoken update after {row.behaviour.update_after_s.value:g} s of silence" if _can_ask_for_speech(row)
             else "this model cannot be asked for a spoken update")
    if policy.waiting_clip is not None or has_speaker:
        return f"{asked}; our own audio after {policy.silence_cap_s:g} s, so silence has a hard limit"
    return f"{asked}; no waiting clip, so silence has no hard limit (BridgePolicy(waiting_clip=...))"


def _hold_line(profile: Profile, monitors: Sequence[Monitor]) -> str:
    if profile.hold == "always":
        return f"up to {profile.hold_ms:,} ms added to all speech; speech with no transcript in time is " + (
            "dropped" if profile.hold_timeout == "drop" else "played")
    if profile.hold == "never" or not any(monitor.mode == "hold" for monitor in monitors):
        return ""
    return f"off until a monitor arms it; then up to {profile.hold_ms:,} ms added to speech, for transcribed speech only"


# ---- the live console ----------------------------------------------------------------------------------------
_SHOWN: tuple[type[ev.Event], ...] = (
    ev.CallerSaid, ev.AssistantSaid, ev.ClipPlayed, ev.ReplyTimed, ev.StageChanged, ev.StageRefused, ev.TaskChanged,
    ev.AnswerTold, ev.QuestionAnswered, ev.ToolDenied, ev.ToolFinished, ev.MonitorTripped, ev.HandoffRecovered,
    ev.ClaimUnbacked, ev.DirectiveState, ev.DeadAir, ev.LinkLost, ev.LinkRestored, ev.Problem)
_SILENCE_S = 4.0                                           # a shorter silence is not worth a line
_OPEN = (TaskStatus.SETTLING, TaskStatus.RUNNING, TaskStatus.ASKING, TaskStatus.STOPPING)


class _Console:
    """The lines of the demo, as they happen: one per settled receipt, on stderr. One subscription, so the lines keep the
    order of the events."""
    def __init__(self, session: Session) -> None:
        self._tasks: dict[str, Mapping[str, Any]] = {}     # the record of each task that was last shown
        self._work: dict[str, tuple[str, float, float | None]] = {}        # tool call or task -> (name, from, until)
        session.subscribe(ev.Event, self._show)

    def _show(self, event: ev.Event) -> None:
        if isinstance(event, ev.ToolRequested):
            self._work[event.call.id] = (event.call.name, event.at, None)
        elif isinstance(event, ev.ToolFinished | ev.ToolDenied) and event.call_id in self._work:
            self._work[event.call_id] = (*self._work[event.call_id][:2], event.at)
        elif isinstance(event, ev.TaskChanged):
            began = self._work.get(event.task.id, ("", event.at, None))[1]
            self._work[event.task.id] = ("", began, None if event.task.status in _OPEN else event.at)
        if not isinstance(event, _SHOWN) or (isinstance(event, ev.DeadAir) and event.seconds < _SILENCE_S):
            return
        data = {item.name: getattr(event, item.name) for item in fields(event)}
        if isinstance(event, ev.DeadAir):
            data["waiting_on"] = self._waited_on(event)
        scratch = Journal(None, session_id=event.session_id, wire=False)
        scratch.write(ev.journal_name(event), data)
        record = {**list(scratch.records())[-1], "t": event.at}
        before: list[Mapping[str, Any]] = []
        if isinstance(event, ev.TaskChanged):              # with the line before it, a new revision reads as "revised"
            old = self._tasks.get(event.task.id)
            before = [old] if old is not None else []
            self._tasks[event.task.id] = record
        width = shutil.get_terminal_size((110, 24)).columns
        shown = len(render_timeline(before, width=width).split("\n"))          # the heading, and what was printed before
        lines = render_timeline([*before, record], width=width).split("\n")[shown:]
        if isinstance(event, ev.Problem) and (fix := _fix_of(event.code)):
            lines.append(f"{'':8}Fix: {fix}")
        for line in lines:
            print(line, file=sys.stderr)

    def _waited_on(self, event: ev.DeadAir) -> str:
        """The tools that ran while nobody spoke, or the agent whose task was open then. Else what the engine says, which
        is what was open when the silence ended."""
        began = event.at - event.seconds
        during = [name for name, since, until in self._work.values() if since < event.at and (until is None or until > began)]
        return ", ".join(dict.fromkeys(filter(None, during))) or ("agent" if during else event.waiting_on)


def _fix_of(code: str) -> str:
    try:
        return error(code).fix if code.startswith(_PREFIX) else ""
    except KeyError:                                       # a code that is not ours
        return ""


def _summary(report: SessionReport) -> str:
    """One line at the end of a call."""
    count, latency = report.handoffs, report.latency

    def seconds(value: float | None) -> str:
        return "unknown" if value is None else f"{value / 1000:.1f} s"
    share = f" ({count.delegated_share:.0%})" if count.delegated_share is not None else ""
    return (f"{count.delegated} of {count.caller_turns} turns handed over{share}, {count.recovered} missed and "
            f"recovered, {count.unheard} unheard, {_count(report.steers.get('superseded', 0), 'steer')} superseded, "
            f"{_count(latency.cut_ins, 'cut-in')}, first word p50 {seconds(latency.first_word.p50_ms)}, "
            f"answers p50 {seconds(latency.answer.p50_ms)}")
