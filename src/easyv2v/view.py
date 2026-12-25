"""What tools, agents, directors, guards and gates see of a call."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from collections.abc import Callable, ItemsView, Iterator, KeysView, Mapping, ValuesView
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol

from easyv2v.errors import error

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.steering.api import Steering
    from easyv2v.steering.directives import Directive
    from easyv2v.steering.stages import StageDecision
    from easyv2v.tools import ToolCall
    from easyv2v.types import TaskRecord, Turn


_GONE: Any = object()                             # the pending value of a key that was deleted
_WHO = {"caller": "Caller", "assistant": "Assistant", "app": "Recording"}


class _Write(NamedTuple):
    thread: int
    values: Mapping[str, Any]
    shared: tuple[str, ...]


class Facts(dict[str, Any]):
    """Per-call application state. Every write re-evaluates stage guards. Safe to write from any thread (5.5).

    On the thread of the session's event loop a write applies at once. On another thread it waits for the loop, which
    applies it in a step of its own and calls on_change there; until then only the writing thread sees it. One
    exception makes a tool's result and its facts arrive together: a read on the loop's thread already applies the
    waiting writes that only set values. A removal always waits for the loop's own step, so a key never vanishes under
    code on the loop that is reading. The loop is the one that runs when the object is made or, if none runs yet, the
    first one that touches it. Before that every write applies at once. Off the loop, copy() is one consistent
    snapshot; a loop over the keys is not."""
    def __init__(self, initial: Mapping[str, Any] | None = None, *,
                 on_change: Callable[[tuple[str, ...]], None] | None = None) -> None:
        # on_change(keys) is called after every write: __setitem__, __delitem__, update, pop, setdefault, clear, set, share
        super().__init__(initial or {})
        self._on_change = on_change
        self._shared: frozenset[str] = frozenset()
        self._waiting: list[_Write] = []          # written off the loop, not applied yet, oldest first
        self._quiet: list[_Write] = []            # applied by a read since, on_change not called yet
        self._lock = threading.RLock()            # guards all of the state; never held during on_change
        self._loop: asyncio.AbstractEventLoop | None = None
        self._home: int | None = None             # the thread of that loop
        self._at_home()

    def _attach(self, loop: asyncio.AbstractEventLoop) -> None:
        """Say which loop owns these facts. Call it on the thread of that loop."""
        self._loop, self._home = loop, threading.get_ident()

    def _at_home(self) -> bool:
        if self._loop is None:
            try:
                self._attach(asyncio.get_running_loop())
            except RuntimeError:
                return True
        return threading.get_ident() == self._home

    def _write(self, values: Mapping[str, Any], shared: tuple[str, ...] = ()) -> None:
        if not values and not shared:
            return
        write = _Write(threading.get_ident(), values, shared)
        if not self._at_home() and self._loop is not None:
            with self._lock:
                self._waiting.append(write)
            try:
                self._loop.call_soon_threadsafe(self._apply_waiting)
            except RuntimeError:                  # the loop is closed: the call is over, and nobody is left to tell
                with self._lock:
                    self._take()
                    self._quiet = []
            return
        with self._lock:
            self._take()                          # in the order in which they were written
            self._apply(write)
            done, self._quiet = [*self._quiet, write], []
        self._changed(done)

    def _take(self, *, removals: bool = True) -> None:
        """Apply what other threads wrote, oldest first; without `removals`, only as far as the first write that removes
        a key. No on_change here: a read must not call back into the session. Call it with the lock held."""
        while self._waiting and (removals or not any(value is _GONE for value in self._waiting[0].values.values())):
            self._apply(self._waiting[0])
            self._quiet.append(self._waiting.pop(0))

    def _apply_waiting(self) -> None:
        with self._lock:
            self._take()
            done, self._quiet = self._quiet, []
        self._changed(done)

    def _apply(self, write: _Write) -> None:
        for name, value in write.values.items():
            if value is _GONE:
                super().pop(name, None)
            else:
                super().__setitem__(name, value)
        self._shared |= set(write.shared)

    def _changed(self, writes: list[_Write]) -> None:
        """Report each write. One on_change that raises does not keep the others from being reported."""
        failed: Exception | None = None
        if self._on_change is None:
            return
        for write in writes:
            try:
                self._on_change(tuple(dict.fromkeys((*write.values, *write.shared))))
            except Exception as problem:
                failed = failed or problem
        if failed is not None:
            raise failed

    def _own(self) -> list[_Write]:
        """The writes that only the calling thread sees. Call it with the lock held."""
        if self._at_home():                       # also: the first loop that reads the facts owns them
            self._take(removals=False)
            return []
        here = threading.get_ident()
        return [write for write in self._waiting if write.thread == here]

    def _seen(self) -> dict[str, Any]:
        """A copy of what the calling thread sees."""
        with self._lock:
            own = self._own()
            seen = dict(super().items())
        for write in own:
            seen.update(write.values)
        return {name: value for name, value in seen.items() if value is not _GONE} if own else seen

    # ---- writes ----
    def set(self, name: str, value: Any, *, share: bool = False) -> None:
        """facts[name] = value; with share=True it is shared in the same step."""
        self._write({name: value}, (name,) if share else ())

    def share(self, *names: str) -> None:
        # render these in the state card the voice model gets, and in BrainTask.facts
        self._write({}, names)

    def __setitem__(self, name: str, value: Any) -> None:
        self._write({name: value})

    def __delitem__(self, name: str) -> None:
        self[name]                                # raises KeyError
        self._write({name: _GONE})

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._write(dict(*args, **kwargs))

    def __ior__(self, other: Any) -> Facts:       # type: ignore[override]
        self.update(other)
        return self

    def pop(self, name: str, *default: Any) -> Any:
        value = self._seen().pop(name, *default)
        if name in self:
            self._write({name: _GONE})
        return value

    def popitem(self) -> tuple[str, Any]:
        name, value = self._seen().popitem()
        self._write({name: _GONE})
        return name, value

    def setdefault(self, name: str, default: Any = None) -> Any:
        if name not in self:
            self._write({name: default})
        return self[name]

    def clear(self) -> None:
        self._write(dict.fromkeys(self, _GONE))

    # ---- reads: what the calling thread sees. A view or an iterator is of a copy, so another thread cannot disturb it ----
    @property
    def shared(self) -> frozenset[str]:
        with self._lock:
            return self._shared.union(*(write.shared for write in self._own()))

    def __getitem__(self, name: str) -> Any: return self._seen()[name]
    def get(self, name: str, default: Any = None, /) -> Any: return self._seen().get(name, default)
    def __contains__(self, name: object) -> bool: return name in self._seen()
    def __iter__(self) -> Iterator[str]: return iter(self._seen())
    def __reversed__(self) -> Iterator[str]: return reversed(self._seen())
    def __len__(self) -> int: return len(self._seen())
    def keys(self) -> KeysView[str]: return self._seen().keys()             # type: ignore[override]
    def values(self) -> ValuesView[Any]: return self._seen().values()       # type: ignore[override]
    def items(self) -> ItemsView[str, Any]: return self._seen().items()     # type: ignore[override]
    def copy(self) -> dict[str, Any]: return self._seen()
    def __or__(self, other: Any) -> Any: return self._seen() | other
    def __ror__(self, other: Any) -> Any: return other | self._seen()
    def __eq__(self, other: object) -> bool: return self._seen() == other
    def __ne__(self, other: object) -> bool: return self._seen() != other
    def __repr__(self) -> str: return repr(self._seen())
    def __reduce__(self) -> tuple[Any, ...]: return dict, (self._seen(),)   # a copy or a pickle is a plain dict


@dataclass(frozen=True, slots=True)
class ConversationView:
    """Immutable snapshot given to agents, directors, guards, gates and monitors."""
    session_id: str
    conversation_id: str
    caller_id: str | None
    revision: int                                 # caller_rev: +1 for every confirmed caller utterance
    turns: tuple[Turn, ...]                       # as HEARD
    speaking_now: str                             # generated by the voice, not yet heard
    stage: str | None
    stage_revision: int
    facts: Mapping[str, Any]
    tasks: tuple[TaskRecord, ...]                 # open and recent, newest last
    in_force: tuple[Directive, ...]
    clips_heard: frozenset[str] = frozenset()     # ids of clips played to their end (confirmed), over the whole call
    tools_done: frozenset[str] = frozenset()      # names of tools that finished successfully, over the whole call
    trigger: Literal["caller_turn", "assistant_turn", "tool", "stage", "manual"] = "manual"
    def transcript(self, last: int | None = None) -> str:
        """One line per turn, the newest `last` turns: "Caller: ...\\nAssistant: ... [not heard: ...]". A clip that we
        played is a "Recording"."""
        turns = self.turns if last is None else self.turns[max(0, len(self.turns) - last):]
        return "\n".join(" ".join(filter(None, (f"{_WHO[turn.who]}:", turn.text.strip(), turn.unheard.strip() and
                                                f"[not heard: {turn.unheard.strip()}]"))) for turn in turns)

    def heard(self, clip: Clip | str) -> bool:
        # the clip's id is in clips_heard
        return (clip if isinstance(clip, str) else clip.id) in self.clips_heard

    def did(self, tool: str) -> bool:
        # the name is in tools_done
        return tool in self.tools_done

    @property
    def last_caller(self) -> str:
        # text of the newest caller turn, "" if none
        return next((turn.text for turn in reversed(self.turns) if turn.who == "caller"), "")

    @property
    def last_assistant(self) -> str:
        # heard text of the newest assistant turn
        return next((turn.text for turn in reversed(self.turns) if turn.who == "assistant"), "")


class CallHandle(Protocol):
    """What current_call() returns inside any tool, gate, agent run or callback. Never the raw Session."""
    @property
    def session_id(self) -> str: ...
    @property
    def conversation_id(self) -> str: ...
    @property
    def caller_id(self) -> str | None: ...
    @property
    def view(self) -> ConversationView: ...
    @property
    def facts(self) -> Facts: ...
    @property
    def steer(self) -> Steering: ...
    @property
    def tool_call(self) -> ToolCall | None: ...
    @property
    def deps(self) -> Any: ...
    def go_to_stage(self, name: str, *, reason: str = "") -> StageDecision: ...
    def end_call(self, *, after: Clip | str | None = None, reason: str = "") -> None: ...    # once the goodbye was heard


_current: contextvars.ContextVar[CallHandle | None] = contextvars.ContextVar("easyv2v_current_call", default=None)


def current_call() -> CallHandle:
    """The call that this tool, gate, agent run or callback belongs to. Raises E113 outside a call."""
    handle = _current.get()
    if handle is None:
        raise error("E113")
    return handle


def bind_call(handle: CallHandle) -> contextvars.Token[CallHandle | None]:
    # set it; the caller must unbind
    return _current.set(handle)


def unbind_call(token: contextvars.Token[CallHandle | None]) -> None:
    _current.reset(token)
