"""Recording doubles of the skeleton's component classes, and a Parts made of them."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar, cast

from easyv2v.profiles import BALANCED
from easyv2v.session.ports import Parts
from tests.support.build import make_row
from tests.support.player import FakePlayer
from tests.support.runtime import FakeRuntime

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.profiles import Profile

T = TypeVar("T")
Log = list[tuple[str, Any]]

_SCALARS: dict[str, Any] = {"bool": False, "int": 0, "float": 0.0, "str": ""}


def _default(function: object) -> Any:
    """The empty value of the return annotation: () for a tuple, False, 0, 0.0 or ""; None for anything else."""
    returns = str(getattr(function, "__annotations__", {}).get("return", ""))
    if returns.startswith("tuple["):
        return ()
    return frozenset() if returns.startswith("frozenset[") else _SCALARS.get(returns)


def double(cls: type[T], log: Log | None = None, /, **answers: Any) -> T:
    """An object of class `cls` whose constructor takes nothing and whose public methods only record and answer.

    Every call appends ("Class.method", arguments) to `log`; keyword arguments follow the positional ones as one dict.
    `answers[name]` is what a method or property returns: a value, or a function that is called with the arguments.
    An answer for a name the class only annotates becomes a plain attribute.
    Without an answer a method returns the empty value of its return annotation. See calls_to() and script()."""
    record: Log = [] if log is None else log
    script_: dict[str, Any] = dict(answers)
    fields = {name for base in cls.__mro__ for name in vars(base).get("__annotations__", {})} - set(dir(cls))
    unknown = [name for name in script_ if not hasattr(cls, name) and name not in fields]
    if unknown:
        raise AttributeError(f"{cls.__name__} has no {unknown}")

    def answer(name: str, member: object, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name not in script_:
            return _default(member)
        scripted = script_[name]
        return scripted(*args, **kwargs) if callable(scripted) else scripted

    def method(name: str, member: Callable[..., Any]) -> Callable[..., Any]:
        def note(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            record.append((f"{cls.__name__}.{name}", (*args, kwargs) if kwargs else args))

        if inspect.iscoroutinefunction(member):
            async def recorded_async(self: object, *args: Any, **kwargs: Any) -> Any:
                note(args, kwargs)
                result = answer(name, member, args, kwargs)
                return await result if inspect.isawaitable(result) else result
            return recorded_async

        def recorded(self: object, *args: Any, **kwargs: Any) -> Any:
            note(args, kwargs)
            return answer(name, member, args, kwargs)
        return recorded

    def value(name: str, member: property) -> property:
        def read(self: object) -> Any:
            return answer(name, member.fget, (), {})
        return property(read)

    namespace: dict[str, Any] = {"__init__": lambda self: None, "_double_log": record, "_double_script": script_}
    for name in dir(cls):
        member = inspect.getattr_static(cls, name)
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            namespace[name] = value(name, member)
        elif inspect.isfunction(member):
            namespace[name] = method(name, member)
    made = type(f"Double{cls.__name__}", (cls,), namespace)()
    for name in fields & set(script_):                     # a plain attribute the class only annotates
        setattr(made, name, script_[name])
    return cast("T", made)


def calls_to(fake: object, name: str) -> list[Any]:
    """The arguments of every call of one method of a double, in order."""
    wanted = f"{type(fake).__mro__[1].__name__}.{name}"
    log: Log = getattr(fake, "_double_log")
    return [arguments for method, arguments in log if method == wanted]


def script(fake: object, **answers: Any) -> None:
    """Change what a double answers from now on."""
    getattr(fake, "_double_script").update(answers)


def make_parts(runtime: FakeRuntime | None = None, *, row: ModelRow | None = None, profile: Profile = BALANCED,
               **parts: Any) -> Parts:
    """A Parts for a Core under test: a FakePlayer, the runtime's FakeSteering, and a double of every other component.

    All of them write to `runtime.log`, so one list shows the order across components, wire and events. The floor
    double answers state() with `runtime.floor()`. Pass a component by its field name to use it in place of its double."""
    runtime = runtime or FakeRuntime()
    made: dict[str, Any] = {"row": row or make_row(), "profile": profile, "player": FakePlayer(log=runtime.log),
                            "steering": runtime.steer, **parts}
    for name, annotation in inspect.get_annotations(Parts).items():
        if name not in made:
            cls = _component(str(annotation))
            made[name] = double(cls, runtime.log, **({"state": lambda now: runtime.floor()} if name == "floor" else {}))
    return Parts(**made)


def _component(name: str) -> type[Any]:
    import importlib
    for module in ("steering.floor", "steering.delivery", "steering.receipts", "steering.verify", "steering.store",
                   "steering.stages", "bridge.ledger", "bridge.gateway", "bridge.bridge", "bridge.results",
                   "bridge.recovery", "bridge.approvals", "oversight"):
        found = getattr(importlib.import_module(f"easyv2v.{module}"), name, None)
        if isinstance(found, type):
            return found
    raise LookupError(name)
