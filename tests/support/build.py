"""Builders: one valid object of each kind, with only the fields that matter to a test given by name."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from easyv2v.audio.formats import AudioFormat, Clip
from easyv2v.brains.protocol import BrainTask
from easyv2v.models.protocol import SessionSetup
from easyv2v.models.table import model_row, resolve_model
from easyv2v.testing import vox
from easyv2v.tools import ToolCall, ToolRule, ToolSpec
from easyv2v.transports.protocol import TransportInfo
from easyv2v.types import ActionRecord, Floor, FloorState, TaskRecord, TaskStatus, Told, Turn
from easyv2v.view import ConversationView

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow

LIVE, LIVE_1_1, LIVE_AZURE = "openai/gpt-live-1.2", "openai/gpt-live-1.1", "azure-openai/gpt-live-1.2"
BIDI, DUPLEX, TURN_BASED = "gemini/gemini-live-1", "gemini/gemini-live-duplex-1", "scripted/turn-based"
ROW_NAMES = (LIVE, BIDI, DUPLEX, TURN_BASED)               # the four columns of the table in 5.3
ALL_ROW_NAMES = (*ROW_NAMES, LIVE_1_1, LIVE_AZURE)

PCM24, PCM16, MULAW8 = AudioFormat("pcm16", 24_000), AudioFormat("pcm16", 16_000), AudioFormat("mulaw", 8_000)


def make_row(name: str = LIVE, *, thinking_level: str | None = None, capabilities: Mapping[str, Any] | None = None,
             **behaviour: Any) -> ModelRow:
    """A shipped row, with some capabilities or behaviour values changed."""
    provider, model = resolve_model(name)
    row = model_row(provider, model, thinking_level=thinking_level)
    return replace(row, capabilities=replace(row.capabilities, **(capabilities or {})),
                   behaviour=row.behaviour.with_(**behaviour) if behaviour else row.behaviour)


def all_rows() -> dict[str, ModelRow]:
    return {name: make_row(name) for name in ALL_ROW_NAMES}


_TRANSPORTS: Mapping[str, TransportInfo] = {               # the table in 5.4
    "memory": TransportInfo("memory", (PCM24, PCM16), (PCM24,), "device", 20, "headset"),
    "local": TransportInfo("local", (PCM24, PCM16), (PCM24,), "device", 60, "open"),
    "browser": TransportInfo("browser", (PCM24, PCM16), (PCM24,), "client", 120, "aec"),
    "twilio": TransportInfo("twilio", (MULAW8,), (MULAW8,), "mark", 160, "headset", phone=True,
                            actions=frozenset({"hangup"}), caller_id="+15550100"),
}


def make_transport_info(kind: Literal["memory", "local", "browser", "twilio"] = "memory", **changes: Any) -> TransportInfo:
    return replace(_TRANSPORTS[kind], **changes)


def make_setup(**fields: Any) -> SessionSetup:
    return SessionSetup(**{"model": "gpt-live-1.2", "instructions": "You are a receptionist.", **fields})


def caller(text: str, at: float = 0.0, **fields: Any) -> Turn:
    return Turn("caller", text, at, fields.pop("ended_at", at + 1.0), **fields)


def assistant(text: str, at: float = 0.0, **fields: Any) -> Turn:
    return Turn("assistant", text, at, fields.pop("ended_at", at + 1.0), **fields)


@dataclass(frozen=True, slots=True)
class SimpleView(ConversationView):
    """A ConversationView whose methods work without easyv2v/view.py being implemented."""
    def transcript(self, last: int | None = None) -> str:
        names = {"caller": "Caller", "assistant": "Assistant", "app": "Recording"}
        turns = self.turns if last is None else self.turns[max(0, len(self.turns) - last):]
        return "\n".join(f"{names[turn.who]}: {turn.text}" + (f" [not heard: {turn.unheard}]" if turn.unheard else "")
                         for turn in turns)

    def heard(self, clip: Clip | str) -> bool:
        return (clip if isinstance(clip, str) else clip.id) in self.clips_heard

    def did(self, tool: str) -> bool:
        return tool in self.tools_done

    @property
    def last_caller(self) -> str:
        return next((turn.text for turn in reversed(self.turns) if turn.who == "caller"), "")

    @property
    def last_assistant(self) -> str:
        return next((turn.text for turn in reversed(self.turns) if turn.who == "assistant"), "")


def make_view(*turns: Turn, **fields: Any) -> ConversationView:
    """`revision` defaults to the number of caller turns."""
    return SimpleView(**{
        "session_id": "s1", "conversation_id": "c1", "caller_id": None,
        "revision": sum(turn.who == "caller" for turn in turns), "turns": turns, "speaking_now": "", "stage": None,
        "stage_revision": 0, "facts": {}, "tasks": (), "in_force": (), **fields})


def make_task(id: str = "t1", request: str = "book a table for two", **fields: Any) -> TaskRecord:
    """An open hand-off that is running."""
    return TaskRecord(**{
        "id": id, "revision": 1, "status": TaskStatus.RUNNING, "told": Told.NOTHING, "origin": "handoff",
        "provider_ids": ("w1",), "request": request, "stage_rev": 0, **fields})


def make_action(tool: str = "book_slot", **fields: Any) -> ActionRecord:
    """A write that finished."""
    return ActionRecord(**{"key": f"key-{tool}", "call_id": "call1", "tool": tool, "effect": "write", "status": "ok",
                           "revision": 1, "label": f"running {tool}", **fields})


def make_brain_task(request: str = "book a table for two", **fields: Any) -> BrainTask:
    return BrainTask(**{"id": "t1", "revision": 1, "conversation_id": "c1", "origin": "handoff", "request": request,
                        **fields})


def make_tool_call(name: str = "book_slot", **fields: Any) -> ToolCall:
    return ToolCall(**{"id": "call1", "name": name, "arguments": {}, "effect": "write", "task_id": "t1",
                       "task_revision": 1, "stage": None, "stage_revision": 0, "origin": "agent",
                       "idempotency_key": f"key-{name}", **fields})


def make_tool(name: str, run: Callable[..., Awaitable[Any]], *, properties: Mapping[str, Any] | None = None,
              description: str = "", required: Sequence[str] | None = None, **rule: Any) -> ToolSpec:
    """A ToolSpec without @tool. `rule` holds ToolRule fields: effect="read", confirm=..., when=..."""
    shown = dict(properties or {})
    return ToolSpec(name, description or f"The tool {name}.", {
        "type": "object", "properties": shown, "required": list(shown if required is None else required)},
        run, ToolRule(**rule))


_FLOORS: Mapping[Floor, Mapping[str, Any]] = {
    Floor.CALLER: {"caller_talking": True, "turn": "undecided", "caller_quiet_s": 0.0, "since_caller_text_s": 0.0},
    Floor.UNDECIDED: {"turn": "undecided", "caller_quiet_s": 0.2, "since_caller_text_s": 0.2},
    Floor.VOICE: {"turn": "committed", "voice_audible": True, "model_speaking": True, "voice_quiet_s": 0.0},
    Floor.WORKING: {"turn": "committed", "work_open": True},
    Floor.QUIET: {"turn": "settled"},
}


def make_floor(floor: Floor = Floor.QUIET, **changes: Any) -> FloorState:
    """A floor state whose facts agree with `floor`; anything else is calm."""
    return FloorState(**{
        "floor": floor, "caller_talking": False, "voice_audible": False, "model_speaking": False, "model_idle": None,
        "gate": "open", "turn": "none", "work_open": False, "ack_owed": False, "ack_owed_for": None,
        "speech_owed": False, "caller_quiet_s": 5.0, "voice_quiet_s": 5.0, "since_caller_text_s": 5.0, "caller_rev": 1,
        **_FLOORS[floor], **changes})


def make_clip(text: str = "This call is recorded.", *, fmt: AudioFormat = PCM24, id: str = "", trusted: bool = True) -> Clip:
    """A clip whose audio is vox speech, so what was played of it can be decoded."""
    return Clip(text, vox.encode(text, fmt), fmt, id, trusted)
