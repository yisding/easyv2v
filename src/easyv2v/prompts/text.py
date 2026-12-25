"""Every built-in wrapper string, one pure function each."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Answer, BrainTask
    from easyv2v.models.protocol import ToolDecl
    from easyv2v.steering.store import DesiredState
    from easyv2v.tools import ToolSpec

LANG_FALLBACK = "en"


# rendered by lower() (steering/planner.py)
def note(tag: str, texts: Sequence[str]) -> str:
    raise NotImplementedError("WP2")


def guide_rule(tag: str, text: str) -> str:
    raise NotImplementedError("WP2")


def guide_fact(tag: str, text: str) -> str:
    raise NotImplementedError("WP2")


def stage_note(tag: str, name: str, rev: int, guidance: str) -> str:
    raise NotImplementedError("WP2")


def retraction(tag: str, text: str) -> str:
    raise NotImplementedError("WP2")


def tell_rule(tag: str, text: str) -> str:
    raise NotImplementedError("WP2")


def tell_speech(tag: str | None, text: str) -> str:
    # tag None (speech_text == "raw"): the text itself
    raise NotImplementedError("WP2")


def fenced_fact(tag: str, rid: str, text: str) -> str:
    raise NotImplementedError("WP2")


def pointer(tag: str, rid: str) -> str:
    raise NotImplementedError("WP2")


def verbatim(tag: str, text: str) -> str:
    raise NotImplementedError("WP2")


def app_prefix(tag: str, text: str) -> str:
    # "[app {tag}] " + text, for prewrapped lines on wrapped rows
    raise NotImplementedError("WP2")


def state_card(tag: str, desired: DesiredState) -> str:
    raise NotImplementedError("WP2")


# rendered by the bridge (bridge/results.py, bridge/approvals.py, bridge/gateway.py)
def answer_envelope(task_id: str, answer: Answer, *, max_tokens: int) -> str:
    # cut to fit WITH its wrapper
    raise NotImplementedError("WP2")


def progress(task_id: str, text: str) -> str:
    raise NotImplementedError("WP2")


def status(task_id: str, label: str) -> str:
    raise NotImplementedError("WP2")


def status_asking(task_id: str, question: str) -> str:
    raise NotImplementedError("WP2")


def question(task_id: str, text: str) -> str:
    raise NotImplementedError("WP2")


def stopping(task_id: str) -> str:
    raise NotImplementedError("WP2")


def truth(task_id: str, why: Literal["failed", "stopped", "deadline"],
          record: Literal["none", "done", "unknown"], label: str = "") -> str:
    raise NotImplementedError("WP2")


def denied(reason: str) -> str:
    raise NotImplementedError("WP2")


def reoffer_answer(tag: str, task_id: str) -> str:
    raise NotImplementedError("WP2")


def reoffer_tell(tag: str, text: str) -> str:
    raise NotImplementedError("WP2")


def receipt_object(status: Literal["working", "needs_confirmation"], question: str = "") -> Mapping[str, str]:
    raise NotImplementedError("WP2")


def closed_object() -> Mapping[str, str]:
    raise NotImplementedError("WP2")


NO_BACKEND: str = (
    "No backend is connected. Nothing can be looked up or changed on this call. Say so plainly if it matters."
)


NOTHING_ASKED: str = "Nothing was asked. Carry on."
REVISED: str = "This request was revised. Do not report an earlier result."

# rendered by the session (session/speech.py, session/call.py)
# constant: contains no heard text; stop_order() adds the tag
STOP_ORDER: str = "Stop speaking immediately. Do not continue that point."


def stop_order(tag: str) -> str:
    raise NotImplementedError("WP2")


def not_heard(tag: str, heard: str) -> str:
    raise NotImplementedError("WP2")


def clip_heard(tag: str, text: str, spoke: bool) -> str:
    raise NotImplementedError("WP2")


def idle(tag: str, prompt: str) -> str:
    raise NotImplementedError("WP2")


def nudge(tag: str) -> str:
    raise NotImplementedError("WP2")


# for agents
def tool_decls(specs: Sequence[ToolSpec], *, has_agent: bool, agent_can: Sequence[str],
               delegate_when: Sequence[str], blocking: bool) -> tuple[ToolDecl, ...]:
    raise NotImplementedError("WP2")


def agent_addendum(language: str | None) -> str:
    raise NotImplementedError("WP2")


def render_task(task: BrainTask) -> str:
    raise NotImplementedError("WP2")
