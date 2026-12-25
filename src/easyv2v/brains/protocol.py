"""The contract between easyv2v and a text agent."""

from __future__ import annotations

import importlib
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Protocol

from easyv2v.view import CallHandle

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.tools import Allow, Deny, Replayed, ToolSpec
    from easyv2v.types import ActionRecord, Turn


class ToolGateway(Protocol):
    """What an adapter calls around every framework tool. Bound to one task run."""
    def allowed_now(self, name: str) -> Deny | None: ...       # sync: closing, revision, stage. Never waits. Call it
                                                               # BEFORE the framework asks anyone for approval
    async def admit(self, name: str, arguments: Mapping[str, Any], call_id: str) -> Allow | Deny | Replayed: ...
    async def run(self, call_id: str, invoke: Callable[[], Awaitable[Any]]) -> Any: ...
        # THE way an admitted tool is executed. For a write or irreversible tool, `invoke` runs in a session-owned,
        # shielded task: cancelling the agent run detaches the caller (CancelledError) but the tool body runs to its end
        # and the gateway records the outcome itself. Reads run inline and are cancelled with the run
    def parked(self, call_id: str) -> None: ...                # the framework paused inside this tool; the key stays open
    def finished(self, call_id: str, *, ok: bool, result: Any = None) -> None: ...
        # only for adapters that cannot route execution through run() (the LangChain tripwire): record the outcome
    async def call(self, fn: Callable[..., Any] | ToolSpec | str, /, **arguments: Any) -> Any: ...
        # for plain-callable agents: admit + run; a str names a tool passed as tools=; raises ToolRefused


@dataclass(frozen=True, slots=True, kw_only=True)
class BrainTask:
    """What the agent is asked. Built by easyv2v from its own heard-transcript ledger; no provider supplies it on GPT-Live."""
    id: str
    revision: int
    conversation_id: str                          # maps to thread_id / session id / message history
    origin: str                                   # TaskRecord.origin
    request: str                                  # the caller's words for this task, rebuilt from OUR transcript
    provider_request: str | None = None           # text the voice model supplied (Gemini); normally only a hint
    request_from: Literal["transcript", "provider"] = "transcript"   # provider: our transcript had nothing newer (6.6 step 2)
    new_turns: tuple[Turn, ...] = ()              # everything heard since this thread last ran, both sides
    transcript: tuple[Turn, ...] = ()             # the whole conversation as HEARD, for agents that keep no memory
    facts: Mapping[str, str] = field(default_factory=dict)     # keyed notes and shared facts
    stage: str | None = None
    guidance: str = ""
    allowed_tools: frozenset[str] | None = None   # None: no stage restricts tools
    already_done: tuple[ActionRecord, ...] = ()   # actions that finished under an earlier revision or a stopped run
    replaces: str | None = None                   # request text of the revision this one supersedes
    optional: bool = False                        # may be small talk: "nothing_to_do" is a fine answer
    deadline_s: float = 60.0
    first: bool = True                            # first task of this thread: render() includes the voice addendum
    addendum: str | None = ""                     # that addendum: "" = the built-in text, None = none, else this text
    def render(self) -> str:
        """Labelled text, ready to send to any agent (5.10)."""
        return str(importlib.import_module("easyv2v.prompts.text").render_task(self))


@dataclass(frozen=True, slots=True)
class Progress:                                   # silent, coalesced, latest wins; never spoken as is
    text: str


@dataclass(frozen=True, slots=True)
class Answer:
    """Facts, status, next step. A plain string from an agent becomes Answer(text); if it ends in a question,
    status becomes "needs_input" and `next` that question."""
    text: str                                     # facts to convey; the voice words it
    status: Literal["done", "needs_input", "failed", "nothing_to_do"] = "done"
    next: str = ""                                # "ask which card"; also arms hand-off recovery for the reply
    missing: tuple[str, ...] = ()                 # what the voice should still collect
    exact: Clip | None = None                     # play this instead of paraphrasing
    silent: bool = False                          # context only; do not speak
    data: Any = None


BrainEvent = Progress | Answer


@dataclass(frozen=True, slots=True)
class Question:
    text: str | Clip
    kind: Literal["yes_no", "open"] = "yes_no"
    timeout_s: float = 20.0
    clarify: int = 1


@dataclass(frozen=True, slots=True)
class Reply:
    kind: Literal["yes", "no", "text", "unclear", "timeout", "superseded", "closed"]
    text: str = ""                                # the caller's words
    @property
    def approved(self) -> bool:
        """A clear yes, and nothing else."""
        return self.kind == "yes"


class BrainContext(Protocol):
    """Everything an agent run may ask of easyv2v. One per run."""
    @property
    def tools(self) -> ToolGateway: ...
    async def ask(self, question: Question, *, tool: str | None = None,
                  arguments: Mapping[str, Any] | None = None, call_id: str | None = None) -> Reply: ...
        # parks this run; fails closed. With `tool`, ToolRule.gate / VoiceApp(approvals=) may answer instead of the caller
    def progress(self, text: str) -> None: ...
    @property
    def deps(self) -> Any: ...                    # the per-call object from VoiceApp(deps=) / Session(deps=)
    @property
    def current(self) -> bool: ...                # False once a newer revision exists
    @property
    def memory(self) -> dict[str, Any]: ...       # per conversation; the agent's own scratch space
    @property
    def call(self) -> CallHandle: ...


class ToolControl(StrEnum):
    INTERCEPT = "intercept"      # denied calls never run; the agent sees the denial and can explain it
    ABORT = "abort"              # denied calls never run; the whole agent run stops. Gates that wait are denied
    NONE = "none"                # easyv2v cannot see this agent's tool calls


@dataclass(frozen=True, slots=True, kw_only=True)
class BrainInfo:
    """What this agent object can really do. Printed in the banner, by doctor, and in SessionStarted."""
    name: str
    tools: ToolControl
    memory: Literal["thread", "window", "none"]   # thread: transactional framework memory. window: we resend recent turns
    steer: bool = False                           # accepts new speech in the middle of a run
    asks: bool = False                            # its native approval pauses are bridged
    tool_list: tuple[tuple[str, str], ...] | None = None    # (name, description); None = cannot be listed
    needs_approval: frozenset[str] = frozenset()  # tools whose framework will pause for approval
    ungated: tuple[str, ...] = ()                 # e.g. vendor-hosted tools
    shields_writes: bool = True                   # False: execution cannot go through gateway.run (tool control ABORT),
                                                  # so a write cancelled with its run is recorded "unknown"
    notes: tuple[str, ...] = ()                   # startup warnings about this agent, each "W105: <message>"; the adapter
                                                  # does not print them: the session and check() show each once


class BrainThread(Protocol):
    """One conversation with the agent. Long-lived; runs never overlap."""
    def run(self, task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]: ...
        # zero or more Progress, then exactly one Answer. Cancelling the consuming task cancels the run;
        # the adapter must have rolled its memory back by the time the generator has closed
    async def steer(self, task: BrainTask) -> bool: ...     # True once a model request carries the new words. False: not taken;
                                                              # the bridge restarts instead
    async def aclose(self) -> None: ...


class Brain(Protocol):
    """One small file per framework. Shareable across calls."""
    @property
    def info(self) -> BrainInfo: ...
    async def open(self, conversation_id: str) -> BrainThread: ...   # called while the call connects: warm up here
    # An adapter whose agent calls a live model sets a plain attribute `needs_live_model = True` on itself. It is
    # optional and read with getattr(brain, "needs_live_model", False): rehearse() raises E116 on it.
    # A brain that runs ToolSpecs of its own (tool_loop) sets `tool_specs: tuple[ToolSpec, ...]`, read with
    # getattr(brain, "tool_specs", ()): the session takes each spec's rule (effect, when) unless tool_rules= names it.


REGISTERED: list[tuple[Callable[[object], bool], Callable[[Any], Brain]]] = []   # filled by register_brain; data only


def adapt_agent(agent: object) -> Brain:
    """Find the adapter for an agent object (E104 when there is none). Detection itself lives in brains/detect.py."""
    brain: Brain = importlib.import_module("easyv2v.brains.detect").detect(agent)
    return brain


def register_brain(matches: Callable[[object], bool], build: Callable[[Any], Brain]) -> None:
    """Add an adapter. Registered adapters are tried in order, right after objects that already are a Brain."""
    REGISTERED.append((matches, build))


Deps = Any | Callable[[CallHandle], Any] | None                 # a value, or a function of the call. None = current_call().deps
Memory = Literal["thread", "window"]                            # thread: the framework's own memory. window: we resend recent turns
