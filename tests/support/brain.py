"""What an agent adapter is tested with: a BrainContext and a ToolGateway whose rulings the test writes."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from easyv2v.brains.protocol import Reply
from easyv2v.tools import Allow, Deny, Replayed, ToolRefused, ToolSpec
from tests.support.runtime import FakeRuntime

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Question
    from easyv2v.view import CallHandle

Verdict = Allow | Deny | Replayed
Decide = Callable[[str, Mapping[str, Any]], Verdict]


class FakeToolGateway:
    """Implements ToolGateway. Every tool is allowed unless `rulings` says otherwise.

    `rulings[name]` is a ruling, a function of (name, arguments), or a list used up one call at a time.
    `log` holds ("allowed_now" | "admit" | "run" | "ran" | "failed" | "cancelled" | "parked" | "finished", call id
    or tool name) in order."""
    def __init__(self, *, rulings: Mapping[str, Verdict | Decide | Sequence[Verdict]] | None = None,
                 not_now: Mapping[str, str] | None = None, effects: Mapping[str, str] | None = None,
                 tools: Sequence[ToolSpec] = ()) -> None:
        self.rulings: dict[str, Any] = {name: list(ruling) if isinstance(ruling, Sequence) else ruling
                                        for name, ruling in (rulings or {}).items()}
        self.not_now = dict(not_now or {})                 # tool -> reason: what allowed_now() denies
        self.effects = dict(effects or {})                 # tool -> "read" | "write" | "irreversible"; default write
        self.tools = {spec.name: spec for spec in tools}
        self.log: list[tuple[str, str]] = []
        self.admitted: dict[str, tuple[str, dict[str, Any]]] = {}      # call id -> (tool, arguments as admitted)
        self.outcomes: dict[str, tuple[bool, Any]] = {}    # call id -> (ok, result or exception)
        self.parked_calls: list[str] = []
        self._calls = 0
        self._shielded: set[asyncio.Task[Any]] = set()

    def allowed_now(self, name: str) -> Deny | None:
        self.log.append(("allowed_now", name))
        return Deny(self.not_now[name]) if name in self.not_now else None

    async def admit(self, name: str, arguments: Mapping[str, Any], call_id: str) -> Verdict:
        self.log.append(("admit", name))
        if name in self.not_now:
            return Deny(self.not_now[name])
        ruling = self.rulings.get(name, Allow())
        if isinstance(ruling, list):
            ruling = ruling.pop(0) if ruling else Allow()
        verdict: Verdict = ruling(name, arguments) if callable(ruling) else ruling
        if isinstance(verdict, Allow):
            self.admitted[call_id] = (name, dict(arguments if verdict.arguments is None else verdict.arguments))
        return verdict

    async def run(self, call_id: str, invoke: Callable[[], Awaitable[Any]]) -> Any:
        if call_id not in self.admitted:
            raise AssertionError(f"run({call_id!r}) without an Allow from admit(): the adapter skipped the gate")
        self.log.append(("run", call_id))
        if self.effects.get(self.admitted[call_id][0], "write") == "read":
            return await self._body(call_id, invoke)
        task = asyncio.ensure_future(self._body(call_id, invoke))
        self._shielded.add(task)
        task.add_done_callback(self._forget)
        return await asyncio.shield(task)

    def parked(self, call_id: str) -> None:
        self.log.append(("parked", call_id))
        self.parked_calls.append(call_id)

    def finished(self, call_id: str, *, ok: bool, result: Any = None) -> None:
        self.log.append(("finished", call_id))
        self.outcomes[call_id] = (ok, result)

    async def call(self, fn: Callable[..., Any] | ToolSpec | str, /, **arguments: Any) -> Any:
        spec = self.tools[fn] if isinstance(fn, str) else fn
        name = spec.name if isinstance(spec, ToolSpec) else getattr(spec, "__name__", "tool")
        self._calls += 1
        call_id = f"direct{self._calls}"
        verdict = await self.admit(name, arguments, call_id)
        if isinstance(verdict, Deny):
            raise ToolRefused(verdict.reason)
        if isinstance(verdict, Replayed):
            return verdict.result
        body = spec.run if isinstance(spec, ToolSpec) else spec
        final = self.admitted[call_id][1]

        async def invoke() -> Any:
            result = body(**final)
            return await result if isinstance(result, Awaitable) else result

        return await self.run(call_id, invoke)

    async def drain(self) -> None:
        """Wait for writes whose run was cancelled."""
        if self._shielded:
            await asyncio.wait(set(self._shielded))

    async def _body(self, call_id: str, invoke: Callable[[], Awaitable[Any]]) -> Any:
        try:
            result = await invoke()
        except asyncio.CancelledError:
            self.log.append(("cancelled", call_id))
            raise
        except Exception as failure:
            self.log.append(("failed", call_id))
            self.outcomes[call_id] = (False, failure)
            raise
        self.log.append(("ran", call_id))
        self.outcomes[call_id] = (True, result)
        return result

    def _forget(self, task: asyncio.Task[Any]) -> None:
        self._shielded.discard(task)
        if not task.cancelled():
            task.exception()                               # recorded in `outcomes`; the run may be gone


class FakeBrainContext:
    """Implements BrainContext. `replies` answer ask() in order; with none left the caller times out."""
    def __init__(self, *, tools: FakeToolGateway | None = None, replies: Sequence[Reply | str] = (), deps: Any = None,
                 runtime: FakeRuntime | None = None) -> None:
        self._tools = tools or FakeToolGateway()
        self._runtime = runtime or FakeRuntime()
        self._memory: dict[str, Any] = {}
        self._deps = deps
        if deps is not None:
            self._runtime.deps = deps
        self.replies = [_reply(item) if isinstance(item, str) else item for item in replies]
        self.asked: list[tuple[Question, str | None, dict[str, Any] | None, str | None]] = []
        self.progress_texts: list[str] = []
        self.is_current = True

    @property
    def tools(self) -> FakeToolGateway:
        return self._tools

    async def ask(self, question: Question, *, tool: str | None = None, arguments: Mapping[str, Any] | None = None,
                  call_id: str | None = None) -> Reply:
        self.asked.append((question, tool, None if arguments is None else dict(arguments), call_id))
        return self.replies.pop(0) if self.replies else Reply("timeout")

    def progress(self, text: str) -> None:
        self.progress_texts.append(text)

    @property
    def deps(self) -> Any:
        return self._deps

    @property
    def current(self) -> bool:
        return self.is_current

    @property
    def memory(self) -> dict[str, Any]:
        return self._memory

    @property
    def call(self) -> CallHandle:
        return self._runtime.call_handle()


def _reply(text: str) -> Reply:
    """"yes" and "no" are clear answers, anything else is the caller's words."""
    said = text.strip().lower()
    if said == "yes":
        return Reply("yes", text)
    return Reply("no", text) if said == "no" else Reply("text", text)
