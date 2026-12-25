"""A CallHandle for tools and agents under test, and stand-ins for the ContextVar functions of easyv2v.view."""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

import pytest

from easyv2v.errors import error
from easyv2v.steering.api import Steering
from easyv2v.steering.directives import Correct, Guide, Note, Say, Silence, Tell
from easyv2v.steering.stages import StageDecision
from easyv2v.types import Strength
from tests.support.stand_in import fill, is_stub

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.steering.directives import Directive, Expect, Lifetime, When
    from easyv2v.steering.receipts import Plan, Receipt
    from easyv2v.tools import ToolCall
    from easyv2v.view import CallHandle, ConversationView, Facts
    from tests.support.runtime import FakeRuntime


class SimpleFacts(dict[str, Any]):
    """What easyv2v.view.Facts promises, on one thread."""
    def __init__(self, initial: Mapping[str, Any] | None = None, *,
                 on_change: Callable[[tuple[str, ...]], None] | None = None) -> None:
        super().__init__(initial or {})
        self._shared: set[str] = set()
        self._on_change = on_change or (lambda keys: None)

    def __setitem__(self, name: str, value: Any) -> None:
        super().__setitem__(name, value)
        self._on_change((name,))

    def __delitem__(self, name: str) -> None:
        super().__delitem__(name)
        self._on_change((name,))

    def update(self, *args: Any, **kwargs: Any) -> None:
        changes = dict(*args, **kwargs)
        super().update(changes)
        self._on_change(tuple(changes))

    def pop(self, name: str, *default: Any) -> Any:
        value = super().pop(name, *default)
        self._on_change((name,))
        return value

    def setdefault(self, name: str, default: Any = None) -> Any:
        value = super().setdefault(name, default)
        self._on_change((name,))
        return value

    def clear(self) -> None:
        names = tuple(self)
        super().clear()
        self._on_change(names)

    def set(self, name: str, value: Any, *, share: bool = False) -> None:
        super().__setitem__(name, value)
        if share:
            self._shared.add(name)
        self._on_change((name,))

    def share(self, *names: str) -> None:
        self._shared.update(names)
        self._on_change(names)

    @property
    def shared(self) -> frozenset[str]:
        return frozenset(self._shared)


class FakeSteering(Steering):
    """session.steer without a planner: every verb builds its directive and gives it to runtime.issue()."""
    def __init__(self, runtime: FakeRuntime) -> None:
        self._runtime = runtime
        self.resumed = 0

    def note(self, text: str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
             expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
             min_strength: Strength = Strength.ADVISORY, lifetime: Lifetime = "session") -> Receipt:
        return self.issue(Note(text, key=key, when=when, max_wait_s=max_wait_s, expect=expect, retry=retry,
                               otherwise=otherwise, min_strength=min_strength, lifetime=lifetime))

    def guide(self, text: str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
              expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
              min_strength: Strength = Strength.ADVISORY, lifetime: Lifetime | None = None) -> Receipt:
        return self.issue(Guide(text, key=key, when=when, max_wait_s=max_wait_s, expect=expect, retry=retry,
                                otherwise=otherwise, min_strength=min_strength, lifetime=lifetime or "stage"))

    def tell(self, text: str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
             expect: Expect | None = None, retry: int = 1, otherwise: Directive | None = None,
             min_strength: Strength = Strength.ADVISORY) -> Receipt:
        return self.issue(Tell(text, key=key, when=when, max_wait_s=max_wait_s, expect=expect, retry=retry,
                               otherwise=otherwise, min_strength=min_strength))

    def say(self, line: Clip | str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
            expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
            min_strength: Strength = Strength.ADVISORY, exact: Literal["guaranteed", "checked"] = "guaranteed",
            interruptible: bool = True) -> Receipt:
        if exact == "guaranteed" and isinstance(line, str) and not self._runtime.has_speaker:
            raise error("E404")
        return self.issue(Say(line, key=key, when=when, max_wait_s=max_wait_s, expect=expect, retry=retry,
                              otherwise=otherwise, min_strength=min_strength, exact=exact, interruptible=interruptible))

    def silence(self, reason: str = "app", *, key: str | None = None, max_wait_s: float | None = None,
                otherwise: Directive | None = None, until: Literal["next_onset", "resume"] = "next_onset") -> Receipt:
        return self.issue(Silence(reason, key=key, max_wait_s=max_wait_s, otherwise=otherwise, until=until))

    def resume(self) -> None:
        self.resumed += 1

    def correct(self, text: str, *, key: str | None = None, max_wait_s: float | None = None,
                expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
                min_strength: Strength = Strength.ADVISORY, clip: Clip | None = None) -> Receipt:
        return self.issue(Correct(text, key=key, max_wait_s=max_wait_s, expect=expect, retry=retry, otherwise=otherwise,
                                  min_strength=min_strength, clip=clip))

    def issue(self, directive: Directive) -> Receipt:
        return self._runtime.issue(directive)

    def plan(self, directive: Directive) -> Plan:
        return self._runtime.plan_for(directive)

    @property
    def in_force(self) -> tuple[Directive, ...]:
        return tuple(receipt.directive for receipt in self._runtime.issued if receipt.in_force)

    @property
    def pending(self) -> tuple[Receipt, ...]:
        return tuple(receipt for receipt in self._runtime.issued if not receipt.settled)


class FakeCallHandle:
    """Implements CallHandle over a FakeRuntime. Stage moves succeed and are recorded, unless listed in `refuse_stages`."""
    def __init__(self, runtime: FakeRuntime, tool_call: ToolCall | None = None) -> None:
        self._runtime = runtime
        self._tool_call = tool_call

    @property
    def session_id(self) -> str:
        return self.view.session_id

    @property
    def conversation_id(self) -> str:
        return self.view.conversation_id

    @property
    def caller_id(self) -> str | None:
        return self.view.caller_id

    @property
    def view(self) -> ConversationView:
        return self._runtime.view()

    @property
    def facts(self) -> Facts:
        return cast("Facts", self._runtime.facts)          # same methods, without the thread overlay

    @property
    def steer(self) -> Steering:
        return self._runtime.steer

    @property
    def tool_call(self) -> ToolCall | None:
        return self._tool_call

    @property
    def deps(self) -> Any:
        return self._runtime.deps

    def go_to_stage(self, name: str, *, reason: str = "") -> StageDecision:
        now = self.view
        if name in self._runtime.refuse_stages:
            return StageDecision(False, now.stage or "", now.stage_revision, f"{name} is not an exit of this stage")
        self._runtime.stage_moves.append((name, reason))
        self._runtime.set_view(stage=name, stage_revision=now.stage_revision + 1)
        return StageDecision(True, name, now.stage_revision + 1, reason)

    def end_call(self, *, after: Clip | str | None = None, reason: str = "") -> None:
        self._runtime.ended_calls.append((after, reason))


_current: contextvars.ContextVar[CallHandle | None] = contextvars.ContextVar("tests_current_call", default=None)


def current_call() -> CallHandle:
    handle = _current.get()
    if handle is None:
        raise error("E113")
    return handle


def bind_call(handle: CallHandle) -> contextvars.Token[CallHandle | None]:
    return _current.set(handle)


def unbind_call(token: contextvars.Token[CallHandle | None]) -> None:
    _current.reset(token)


def install(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fill what easyv2v.view still has as stubs, for one test: the three ContextVar functions (all or none of them,
    because they share one ContextVar), Facts, and the methods of ConversationView."""
    from easyv2v import view
    from tests.support.build import SimpleView
    filled = []
    if fill(monkeypatch, "easyv2v.view", "current_call", current_call):
        fill(monkeypatch, "easyv2v.view", "bind_call", bind_call, None)
        fill(monkeypatch, "easyv2v.view", "unbind_call", unbind_call, None)
        filled += ["current_call", "bind_call", "unbind_call"]
    if fill(monkeypatch, "easyv2v.view", "Facts", SimpleFacts):
        filled.append("Facts")
    for name in ("transcript", "heard", "did", "last_caller", "last_assistant"):
        member = vars(view.ConversationView)[name]
        if is_stub(member.fget if isinstance(member, property) else member):
            monkeypatch.setattr(view.ConversationView, name, vars(SimpleView)[name])
            filled.append(f"ConversationView.{name}")
    return filled
