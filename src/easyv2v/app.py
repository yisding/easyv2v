"""`VoiceApp`: a reusable description of a voice agent."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip, Speaker
    from easyv2v.errors import Issue
    from easyv2v.models.protocol import VoiceModel
    from easyv2v.oversight import DirectorLike, Monitor
    from easyv2v.profiles import BridgePolicy, IdlePolicy, Limits, Patience, Profile
    from easyv2v.session.session import Session
    from easyv2v.steering.directives import Say
    from easyv2v.steering.stages import Stage
    from easyv2v.tools import GateFn, ToolRule, ToolSpec
    from easyv2v.transports.protocol import Transport, TransportInfo
    from easyv2v.view import ConversationView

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
        self.model = model                        # session() reads both for every call;
        self.agent = agent                        # rehearse() replaces them on a shallow copy of the app
        raise NotImplementedError("WP9")

    def on_session(self, fn: Callable[[Session], object]) -> Callable[[Session], object]:
        # sees every live call
        raise NotImplementedError("WP9")

    def run(self, mode: Mode, *, host: str = "127.0.0.1", port: int = 8765, token: str | None = None,
            max_calls: int = 10, **transport_options: Any) -> None:
        # owns the loop
        raise NotImplementedError("WP9")

    async def serve(self, mode: Mode, *, host: str = "127.0.0.1", port: int = 8765, token: str | None = None,
                    max_calls: int = 10, **transport_options: Any) -> None:
        raise NotImplementedError("WP9")

    def session(self, transport: Transport, **overrides: Unpack[SessionOptions]) -> Session:
        raise NotImplementedError("WP9")

    def check(self) -> list[Issue]:
        # everything startup would complain about; opens nothing
        raise NotImplementedError("WP9")
