"""From a hand-off by the voice to a run of the agent, and back."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain, BrainEvent
    from easyv2v.bridge.approvals import Approvals
    from easyv2v.bridge.gateway import Gateway
    from easyv2v.bridge.ledger import TaskLedger
    from easyv2v.bridge.request import RequestBuilder
    from easyv2v.bridge.results import Results
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import WorkCall, WorkWithdrawn
    from easyv2v.profiles import BridgePolicy
    from easyv2v.session.ports import Runtime


class Bridge:
    """Hand-off intake, settling, adoption, revision, run supervision, stop, deadline. Exactly one close per provider id."""
    def __init__(self, ledger: TaskLedger, gateway: Gateway, results: Results, approvals: Approvals,
                 requests: RequestBuilder, brain: Brain | None, row: ModelRow, policy: BridgePolicy,
                 runtime: Runtime) -> None:
        raise NotImplementedError("WP3")

    async def warm(self, conversation_id: str) -> None:
        # opens the BrainThread
        raise NotImplementedError("WP3")

    def on_work_call(self, ev: WorkCall, now: float) -> None:
        raise NotImplementedError("WP3")

    def on_work_withdrawn(self, ev: WorkWithdrawn, now: float) -> None:
        # the provider id dies; the task goes on
        raise NotImplementedError("WP3")

    def on_caller_words(self, text: str, started_at: float, voiced: bool, now: float) -> None:
        # a caller transcript fragment that is not a backchannel. voiced: local VAD heard caller audio since the last hand-off
        raise NotImplementedError("WP3")

    def on_utterance_end(self, text: str, started_at: float, now: float) -> None:
        # the whole utterance, at its end
        raise NotImplementedError("WP3")

    def on_stop_phrase(self, text: str, now: float) -> None:
        # a partial began with a stop phrase (6.6 step 6)
        raise NotImplementedError("WP3")

    def on_brain_update(self, task_id: str, revision: int, update: BrainEvent | BaseException | None, now: float) -> None:
        raise NotImplementedError("WP3")

    def on_tool_done(self, task_id: str, call_id: str, now: float) -> None:
        # a shielded write ended
        raise NotImplementedError("WP3")

    def on_timer(self, name: str, now: float) -> None:
        # settle, empty hand-off, deadline, stop settle, join
        raise NotImplementedError("WP3")

    def start(self, request: str, *, origin: str, optional: bool, now: float) -> str:
        # recovery, app code, transcript
        raise NotImplementedError("WP3")

    def revise(self, task_id: str, now: float) -> None:
        # recovery rule 4: the caller corrected an open task
        raise NotImplementedError("WP3")

    def stop(self, reason: str, now: float) -> bool:
        # STOPPING now; STOPPED when the run has ended
        raise NotImplementedError("WP3")

    def on_link_replaced(self, now: float) -> None:
        # provider ids are dead; answers go out unbound
        raise NotImplementedError("WP3")

    async def shutdown(self, *, budget_s: float) -> None:
        raise NotImplementedError("WP3")
