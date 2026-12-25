"""What the session and a voice-model adapter say to each other. Provider-neutral."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

from easyv2v.audio.formats import AudioFormat

if TYPE_CHECKING:
    from easyv2v.models.capabilities import Capabilities, ModelRow


@dataclass(frozen=True, slots=True)
class SeedTurn:
    role: Literal["caller", "assistant", "app"]
    text: str                                    # assistant text is what was HEARD


@dataclass(frozen=True, slots=True)
class ToolDecl:
    """A function declared to the voice model itself (Gemini). On GPT-Live nothing is declared."""
    name: str
    description: str
    parameters: Mapping[str, Any]                # JSON Schema
    when: str = ""                               # invocation condition, appended to the description


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionSetup:
    """The frozen part of a provider session. Journaled. Changing it means a new session (rebase)."""
    model: str
    instructions: str                            # composed by prompts/voice.py from DesiredState
    seed: tuple[SeedTurn, ...] = ()
    voice: str | None = None
    input_format: AudioFormat = AudioFormat()
    output_format: AudioFormat = AudioFormat()
    tools: tuple[ToolDecl, ...] = ()             # includes ask_backend when an agent exists (Gemini)
    has_agent: bool = False
    eagerness: str | None = "medium"             # None = do not send the field
    ack_delay_ms: int | None = None
    end_silence_ms: int | None = None
    thinking_level: str | None = None
    manual_turns: bool = False
    resume_token: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)    # raw provider options, merged last and journaled
    vad_prefix_ms: int | None = None             # the next four are filled by Resolved.setup() from the resolved row
    vad_sensitivity: tuple[str, str] | None = None    # (start, end); None = do not send the field
    repair_tool_names: bool = False
    language: str | None = None                  # the session's language code ("en", "de"); None = the provider's default
    def digest(self) -> str:
        """sha256 of the canonical JSON; two calls with one digest ran one config."""
        text = json.dumps(_plain(self), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()


def _plain(value: Any) -> Any:
    """Dataclasses, mappings and sequences as JSON values; anything else as its repr."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    return repr(value)


# ---- operations: what the session may ask of a connection -------------------------------------------
@dataclass(frozen=True, slots=True)
class AppendRule:                                # GPT-Live session.instructions.append
    op_id: str; text: str


@dataclass(frozen=True, slots=True)
class AppendFact:                                # GPT-Live session.thinking.append; Bidi clientContent turnComplete:false
    op_id: str; text: str; work_id: str | None = None


@dataclass(frozen=True, slots=True)
class RequestSpeech:                             # GPT-Live session.commentary.append; Bidi realtimeInput.text
    op_id: str; text: str; work_id: str | None = None
    interrupt: bool = False                      # Bidi: clientContent turnComplete:true, which also stops generation
    context: tuple[str, ...] = ()                # notes that must land BEFORE the request, in the same wire message.
                                                 # Filled by lower() only on rows with text_order == "unordered"


@dataclass(frozen=True, slots=True)
class ReplaceInstructions:                       # Bidi contextUpdate
    op_id: str; text: str; tools: tuple[ToolDecl, ...] | None = None


@dataclass(frozen=True, slots=True)
class ReplaceTools:                              # Live Interactions interaction.update {tools}
    op_id: str; tools: tuple[ToolDecl, ...]


@dataclass(frozen=True, slots=True)
class AnswerWork:
    """The answer to one provider hand-off id. Exactly one with form != "receipt" per id, on every path."""
    op_id: str; work_id: str; text: str
    form: Literal["spoken", "silent", "receipt"] = "spoken"   # receipt: "still working"; closes a Gemini call
    is_error: bool = False
    name: str | None = None                      # the function name, where the wire needs it


@dataclass(frozen=True, slots=True)
class AnswerWorkBatch:
    """Answers that must share ONE wire message: calls the provider issued together (Bidi). Built by the bridge."""
    op_id: str; answers: tuple[AnswerWork, ...]


@dataclass(frozen=True, slots=True)
class CancelGeneration:                          # turn-based models only
    op_id: str


@dataclass(frozen=True, slots=True)
class TruncateHistory:                           # turn-based models only
    op_id: str; generation: str; heard_ms: int


@dataclass(frozen=True, slots=True)
class CallerTurn:                                # manual turn control only
    op_id: str; edge: Literal["start", "end"]


ModelOp = (AppendRule | AppendFact | RequestSpeech | ReplaceInstructions | ReplaceTools | AnswerWork | AnswerWorkBatch
           | CancelGeneration | TruncateHistory | CallerTurn)


# ---- events: what a connection reports. Provider-neutral; no session, stage or directive ids ---------
@dataclass(frozen=True, slots=True)
class AudioOut:
    pcm: bytes = field(repr=False)               # in SessionSetup.output_format
    samples: int = 0
    rms: float = 0.0                             # linear, computed by the adapter
    generation: str | None = None                # None when the provider reports no generation boundaries


@dataclass(frozen=True, slots=True)
class GenerationEnded:
    generation: str
    reason: Literal["complete", "interrupted"]   # says nothing about idleness: more segments may follow in the same turn


@dataclass(frozen=True, slots=True)
class ModelIdle:
    """The provider's own report of whether the model is in a turn. Only on rows with reports_idle."""
    idle: bool


@dataclass(frozen=True, slots=True)
class Transcript:
    who: Literal["caller", "assistant"]
    text: str                                    # verbatim delta, spaces included
    start_ms: int | None = None                  # provider session timeline, where given
    end_ms: int | None = None
    replace_tail: bool = False                   # interim text that supersedes the previous interim
    generation: str | None = None


@dataclass(frozen=True, slots=True)
class WorkCall:
    """The voice model wants something done: a GPT-Live delegation or a Gemini function call."""
    work_id: str
    kind: Literal["handoff", "tool"]             # handoff: to the agent. tool: a declared voice-side tool
    tool: str | None = None
    arguments: Mapping[str, Any] = field(default_factory=dict)
    request: str | None = None                   # the model's own wording, where the provider supplies any (a hint)
    offset_ms: int | None = None                 # a hint about where on the provider timeline it happened
    siblings: tuple[str, ...] = ()               # other work ids issued in the same provider frame


@dataclass(frozen=True, slots=True)
class WorkWithdrawn:                             # the provider cancelled its call id. NOT our task
    work_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OpAcked:
    op_id: str; start_ms: int | None = None; end_ms: int | None = None


@dataclass(frozen=True, slots=True)
class OpRejected:
    op_id: str | None; code: str | None; message: str


@dataclass(frozen=True, slots=True)
class ContextUsage:
    ratio: float


@dataclass(frozen=True, slots=True)
class GoingAway:
    in_s: float; reason: str = ""


@dataclass(frozen=True, slots=True)
class ResumeToken:
    token: str | None                            # None: this moment cannot be resumed; the last handle stays valid


@dataclass(frozen=True, slots=True)
class Usage:
    totals: Mapping[str, float]                  # cumulative; keep the latest, never sum


@dataclass(frozen=True, slots=True)
class Notice:                                    # non-fatal provider error or info not tied to an op
    code: str | None; message: str


@dataclass(frozen=True, slots=True)
class Disconnected:
    kind: Literal["closed", "expired", "transient", "refused", "content", "inactive"]
    reason: str
    retry: Literal["now", "backoff", "never"]
    usage_confirmed: bool = False
    last_op_id: str | None = None                # the op written last before a protocol-error close (1007): never resent
    resumable: bool = True                       # False: forget the resume token; the next connection is a new session


ModelEvent = (AudioOut | GenerationEnded | ModelIdle | Transcript | WorkCall | WorkWithdrawn | OpAcked | OpRejected
              | ContextUsage | GoingAway | ResumeToken | Usage | Notice | Disconnected)


class WireTap(Protocol):
    def __call__(self, direction: Literal["out", "in"], frame: Mapping[str, Any]) -> None: ...   # audio elided to byte counts


class ModelLink(Protocol):
    """One live provider connection. Replaced, never repaired."""
    @property
    def capabilities(self) -> Capabilities: ...
    def events(self) -> AsyncIterator[ModelEvent]: ...          # single consumer; ends after exactly one Disconnected
    def push_audio(self, frame: bytes) -> None: ...             # never blocks; bounded lane (200 ms); drops the oldest
    def submit(self, op: ModelOp) -> None: ...                  # never blocks; ordered; raises EASYV2V_E402 if unsupported
    async def close(self, *, timeout_s: float = 15.0) -> None: ...


class VoiceModel(Protocol):
    """A cheap, shareable descriptor. Holds no per-call state, so one object serves many calls."""
    @property
    def name(self) -> str: ...                                  # "openai/gpt-live-1.2"
    def row(self, *, thinking_level: str | None = None) -> ModelRow: ...   # no I/O; the shipped row for that thinking level
    def check(self, setup: SessionSetup) -> None: ...           # raises coded errors before any I/O (key E201, ranges, formats)
    async def connect(self, setup: SessionSetup, *, tap: WireTap, conn: int) -> ModelLink: ...   # returns after the start ack
