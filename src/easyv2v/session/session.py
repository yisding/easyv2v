"""`Session`: one conversation."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar

from easyv2v.profiles import BridgePolicy, Limits

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip, Speaker
    from easyv2v.events import Event
    from easyv2v.journal.metrics import SessionReport
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import VoiceModel
    from easyv2v.oversight import DirectorLike, Monitor
    from easyv2v.profiles import IdlePolicy, Patience, Profile
    from easyv2v.steering.api import Steering
    from easyv2v.steering.directives import Say
    from easyv2v.steering.receipts import ReceiptRecord
    from easyv2v.steering.stages import Stage, StageMachine
    from easyv2v.tools import GateFn, ToolRule, ToolSpec
    from easyv2v.transports.protocol import Transport
    from easyv2v.types import TaskRecord
    from easyv2v.view import ConversationView, Facts

E_ = TypeVar("E_")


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
        raise NotImplementedError("WP4")

    id: str
    conversation_id: str
    caller_id: str | None
    steer: Steering
    stages: StageMachine
    facts: Facts
    tasks: Tasks
    @property
    def row(self) -> ModelRow:
        raise NotImplementedError("WP4")

    @property
    def view(self) -> ConversationView:
        raise NotImplementedError("WP4")

    @property
    def journal_path(self) -> Path | None:
        raise NotImplementedError("WP4")

    def report(self) -> SessionReport:
        # live; the same code runs over a saved journal
        raise NotImplementedError("WP4")

    async def __aenter__(self) -> Session:
        # start()
        raise NotImplementedError("WP4")

    async def __aexit__(self, *exc: object) -> None:
        # stop(force=an exception was raised)
        raise NotImplementedError("WP4")

    async def start(self) -> None:
        raise NotImplementedError("WP4")

    async def stop(self, *, force: bool = False) -> SessionReport:
        # idempotent; joins a running stop; safe inside handlers
        raise NotImplementedError("WP4")

    async def wait_closed(self) -> SessionReport:
        raise NotImplementedError("WP4")

    def subscribe(self, event: type[E_], handler: Callable[[E_], object]) -> Subscription:
        raise NotImplementedError("WP4")

    def on(self, *, caller_said: Callable[[str], object] | None = None,
           assistant_said: Callable[[str], object] | None = None,
           stage_changed: Callable[[str], object] | None = None,
           task: Callable[[TaskRecord], object] | None = None,
           steered: Callable[[ReceiptRecord], object] | None = None,
           error: Callable[[str], object] | None = None) -> Subscription:
        raise NotImplementedError("WP4")

    def events(self, *, maxsize: int = 256) -> AsyncIterator[Event]:
        # bounded queue per consumer, off the audio path
        raise NotImplementedError("WP4")

    def mute(self, on: bool = True) -> None:
        # sends silence, never nothing; does NOT silence the model
        raise NotImplementedError("WP4")

    async def rebase(self, reason: str = "app") -> None:
        # new provider session from desired state; class RECONNECT
        raise NotImplementedError("WP4")

    def end_call(self, *, after: Clip | str | None = None, reason: str = "") -> None:
        raise NotImplementedError("WP4")
