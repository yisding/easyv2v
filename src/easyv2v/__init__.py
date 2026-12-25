"""Steerable voice-to-voice agents: a fast speech-to-speech model in front of your own agent."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.app import VoiceApp as VoiceApp
    from easyv2v.audio.formats import Clip as Clip
    from easyv2v.brains.protocol import (
        Answer as Answer,
        Brain as Brain,
        BrainContext as BrainContext,
        BrainEvent as BrainEvent,
        BrainTask as BrainTask,
        Progress as Progress,
        Question as Question,
        Reply as Reply,
    )
    from easyv2v.errors import EasyV2VError as EasyV2VError
    from easyv2v.journal.metrics import SessionReport as SessionReport
    from easyv2v.oversight import (
        Action as Action,
        Block as Block,
        Director as Director,
        DirectorPolicy as DirectorPolicy,
        EndCall as EndCall,
        GoToStage as GoToStage,
        Monitor as Monitor,
        Speech as Speech,
        StopWork as StopWork,
        agent_director as agent_director,
    )
    from easyv2v.profiles import (
        BALANCED as BALANCED,
        FAST as FAST,
        STRICT as STRICT,
        BridgePolicy as BridgePolicy,
        IdlePolicy as IdlePolicy,
        Limits as Limits,
        Profile as Profile,
    )
    from easyv2v.session.session import Session as Session
    from easyv2v.steering.directives import (
        Correct as Correct,
        Directive as Directive,
        Expect as Expect,
        Guide as Guide,
        Note as Note,
        Say as Say,
        Silence as Silence,
        Tell as Tell,
        conveys as conveys,
        judged as judged,
        matches as matches,
        mentions as mentions,
        never as never,
        words_of as words_of,
    )
    from easyv2v.steering.receipts import (
        Plan as Plan,
        Receipt as Receipt,
        ReceiptRecord as ReceiptRecord,
        ReceiptState as ReceiptState,
    )
    from easyv2v.steering.stages import Exit as Exit, Stage as Stage, StageDecision as StageDecision
    from easyv2v.tools import (
        Allow as Allow,
        AskCaller as AskCaller,
        Deny as Deny,
        ToolCall as ToolCall,
        ToolRefused as ToolRefused,
        ToolRule as ToolRule,
        ToolSpec as ToolSpec,
        end_call as end_call,
        tool as tool,
    )
    from easyv2v.types import (
        LatencyClass as LatencyClass,
        Strength as Strength,
        TaskRecord as TaskRecord,
        TaskStatus as TaskStatus,
        Told as Told,
    )
    from easyv2v.view import ConversationView as ConversationView, Facts as Facts, current_call as current_call

__version__ = "0.1.0"

# module -> the names it provides; nothing is imported before one of them is used
_EXPORTS: dict[str, str] = {
    "easyv2v.app": "VoiceApp",
    "easyv2v.session.session": "Session",
    "easyv2v.journal.metrics": "SessionReport",
    "easyv2v.view": "ConversationView Facts current_call",
    "easyv2v.profiles": "Profile FAST BALANCED STRICT BridgePolicy IdlePolicy Limits",
    "easyv2v.steering.stages": "Stage Exit StageDecision",
    "easyv2v.audio.formats": "Clip",
    "easyv2v.steering.directives": (
        "Note Guide Tell Say Silence Correct Directive Expect mentions matches conveys words_of never judged"
    ),
    "easyv2v.steering.receipts": "Receipt ReceiptRecord ReceiptState Plan",
    "easyv2v.types": "Strength LatencyClass TaskRecord TaskStatus Told",
    "easyv2v.tools": "tool ToolSpec ToolRule ToolCall ToolRefused Allow Deny AskCaller end_call",
    "easyv2v.brains.protocol": "Brain BrainTask BrainContext BrainEvent Progress Answer Question Reply",
    "easyv2v.oversight": (
        "Director DirectorPolicy agent_director GoToStage StopWork EndCall Monitor Speech Block Action"
    ),
    "easyv2v.errors": "EasyV2VError",
}
_HOME = {name: module for module, names in _EXPORTS.items() for name in names.split()}
__all__ = [*_HOME, "__version__"]


def __getattr__(name: str) -> Any:
    module = _HOME.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
