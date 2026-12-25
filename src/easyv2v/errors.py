"""Coded errors: the registry, the exception and the `Issue` that `check()` returns."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


class EasyV2VError(Exception):
    """An error with a stable code, a message about the caller's value, and the exact edit that fixes it."""
    code: str; message: str; fix: str; context: Mapping[str, Any]    # code: "EASYV2V_E404"

    def __init__(self, code: str, message: str, fix: str = "", context: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix
        self.context = dict(context or {})

    def __str__(self) -> str:
        lines = [f"{self.code}: {self.message}"]
        if self.fix:
            lines.append(f"Fix: {self.fix}")
        lines.append(f"Run `easyv2v explain {self.code.removeprefix(_PREFIX)}`")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class Issue:
    code: str; message: str; fix: str; blocking: bool


_PREFIX = "EASYV2V_"
_MEANING: Mapping[str, str] = {
    "E101": "unknown option",
    "E102": "unknown provider or model",
    "E103": "a value outside what this provider accepts",
    "E104": "this object is not a supported agent",
    "E106": "tools= without an agent on a voice model that cannot call tools",
    "E107": "a policy or behaviour override names something unknown",
    "E108": "this policy cannot be enforced on this agent",
    "E109": "this is itself a voice agent",
    "E110": "the thinking level or the stage guidance conflicts with the model row",
    "E111": "the stage graph is invalid",
    "E112": "a live per-call object was given where a reusable spec is needed",
    "E113": "current_call() was used outside a call",
    "E114": "the agent paused in a way that cannot be resumed safely",
    "E116": "rehearse() was given an app whose agent needs a live model",
    "E201": "an API key is missing",
    "E202": "an optional extra is missing",
    "E203": "there is no audio device",
    "E204": "a non-loopback bind needs a token",
    "E301": "connecting or starting timed out",
    "E302": "the provider refused the session",
    "E303": "the connection was lost and retries are exhausted",
    "E304": "the provider ended the session for content",
    "E305": "the agent's deadline passed",
    "E306": "the agent raised an exception",
    "E307": "a tool failed after admission; its outcome is unknown",
    "E402": "an adapter was asked for an unsupported operation",
    "E403": "this verb is unsupported on this model",
    "E404": "a guaranteed line has no audio, or the transport does not own playback",
    "E405": "the best available strength is below min_strength",
    "E406": "the text, with its wrapper, is over the append limit",
    "E407": "an illegal stage move",
    "E408": "the session has closed, or too many guides are in force",
    "E409": "the receipt did not succeed",
    "E411": "write tools are off for this voice model",
    "E501": "wrong command line usage",
    "E601": "not an easyv2v journal",
    "W101": "unknown model: its family's row is used",
    "W102": "high speech eagerness",
    "W103": "the voice prompt looks like an agent prompt",
    "W104": "this model has no speaker=, so some answers cannot be spoken",
    "W105": "a LangGraph agent without a checkpointer",
    "W106": "the caller answers approvals for these tools",
    "W107": "the voice prompt cannot say what the backend does",
    "W108": "brisk patience shortens the end-of-speech silence on this model",
    "W109": "the greeting reads like an instruction",
    "W110": "a hold-mode monitor only observes under this profile",
}


def error(code: str, **context: Any) -> EasyV2VError:
    """Build an error from the registry; an unknown code is a bug. `code` may be given with or without its prefix.
    `message=` and `fix=` replace the registry's text; everything else is kept as context."""
    short = code.removeprefix(_PREFIX)
    message = str(context.pop("message", _MEANING[short]))
    fix = str(context.pop("fix", ""))
    return EasyV2VError(_PREFIX + short, message, fix, context)


def explain(code: str) -> str:
    raise NotImplementedError("WP0b")
