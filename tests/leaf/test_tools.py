"""easyv2v.tools: schemas from functions, the decorator and the ready-made end_call."""

from __future__ import annotations

import asyncio
import enum
import functools
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired, Optional, TypedDict

import pytest

from easyv2v.errors import EasyV2VError
from easyv2v.tools import ToolRule, ToolSpec, end_call, tool, tool_spec
from easyv2v.view import bind_call, unbind_call
from tests.support import FakeRuntime

if TYPE_CHECKING:
    from somewhere import RunContext  # type: ignore[import-not-found]


class Size(enum.Enum):
    SMALL = "s"
    LARGE = "l"


class Guest(TypedDict):
    name: str
    age: NotRequired[int]


@dataclass
class Address:
    street: str
    size: Size = Size.SMALL


async def book(day: str, guests: int, *, price: float = 9.5, window: bool = False, note: str | None = None,
               meal: Literal["fish", "meat"] = "fish", size: Size = Size.LARGE, tags: Sequence[str] = (),
               when: Annotated[str, "24-hour time"] = "", extra: Any = None) -> dict[str, Any]:
    """Book a table.
    It is confirmed at once.

    Args:
        day: The weekday,
            in English.
        guests (int): How many people.

    Returns:
        The booking.
    """
    return {"day": day, "guests": guests, "size": size}


def test_tool_schema_from_type_hints() -> None:
    spec = tool_spec(book)
    assert (spec.name, spec.description) == ("book", "Book a table.\nIt is confirmed at once.")
    assert spec.rule == ToolRule() and spec.rule.effect == "write"
    assert spec.parameters == {"type": "object", "required": ["day", "guests"], "properties": {
        "day": {"type": "string", "description": "The weekday, in English."},
        "guests": {"type": "integer", "description": "How many people."},
        "price": {"type": "number", "default": 9.5},
        "window": {"type": "boolean", "default": False},
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "meal": {"type": "string", "enum": ["fish", "meat"], "default": "fish"},
        "size": {"type": "string", "enum": ["s", "l"]},
        "tags": {"type": "array", "items": {"type": "string"}, "default": []},
        "when": {"type": "string", "description": "24-hour time", "default": ""},
        "extra": {"default": None}}}
    assert spec.decl().parameters == spec.parameters


async def test_nested_types_are_described_and_built() -> None:
    def deliver(to: Address, guests: list[Guest], sizes: dict[str, Size], again: Optional[Size] = None,  # noqa: UP045
                pair: tuple[int, ...] = ()) -> tuple[Any, ...]:
        """:param to: where it goes"""
        return to, guests, sizes, again, pair

    spec = tool_spec(deliver)
    size = {"type": "string", "enum": ["s", "l"]}
    assert spec.description == "deliver"
    assert spec.parameters["properties"] == {
        "to": {"type": "object", "properties": {"street": {"type": "string"}, "size": size}, "required": ["street"],
               "description": "where it goes"},
        "guests": {"type": "array", "items": {"type": "object", "required": ["name"], "properties": {
            "name": {"type": "string"}, "age": {"type": "integer"}}}},
        "sizes": {"type": "object", "additionalProperties": size},
        "again": {"anyOf": [size, {"type": "null"}], "default": None},
        "pair": {"type": "array", "items": {"type": "integer"}, "default": []}}
    made = await spec.run(to={"street": "High Street", "size": "l"}, guests=[{"name": "Dana"}], sizes={"a": "s"},
                          again="l", pair=[1, 2])
    assert made == (Address("High Street", Size.LARGE), [{"name": "Dana"}], {"a": Size.SMALL}, Size.LARGE, (1, 2))


async def test_run_awaits_async_tools_and_moves_sync_ones_off_the_loop() -> None:
    assert await tool_spec(book).run(day="Friday", guests=2, size="s") == {"day": "Friday", "guests": 2, "size": Size.SMALL}

    def where() -> int:
        return threading.get_ident()

    async def later() -> int:
        await asyncio.sleep(0)
        return threading.get_ident()

    assert await tool_spec(where).run() != threading.get_ident()
    assert await tool_spec(later).run() == threading.get_ident()
    assert await tool_spec(_returns_coroutine).run() == "done"


def _returns_coroutine() -> Any:
    async def body() -> str:
        return "done"
    return body()


def test_a_parameter_without_a_json_form_is_an_error_that_names_it() -> None:
    def pay(ctx: RunContext[str], cents: int) -> None:
        """Pay."""

    def anything(*args: int) -> None: ...
    def raw(data: bytes) -> None: ...

    for fn, name in ((pay, "ctx"), (anything, "args"), (raw, "data"), (lambda x: x, "<lambda>")):
        with pytest.raises(EasyV2VError, match="E103") as raised:
            tool_spec(fn)
        assert name in raised.value.message and raised.value.fix

    marked = tool(effect="irreversible")(pay)               # a framework runs this one, with its own schema
    assert marked is pay
    attached: ToolSpec = pay.__easyv2v_tool__               # type: ignore[attr-defined]
    assert attached.rule.effect == "irreversible" and attached.parameters["properties"]["cents"] == {"type": "integer"}
    assert "not described" in attached.parameters["properties"]["ctx"]["description"]
    with pytest.raises(EasyV2VError, match="E103"):
        tool_spec(pay)


async def test_tool_decorator_keeps_function_callable() -> None:
    @tool
    def add(a: int, b: int = 1) -> int:
        """Add."""
        return a + b

    @tool(effect="read")
    async def slots(day: str) -> list[str]:
        """Free slots."""
        return [day]

    assert add(1, b=2) == 3 and add.__name__ == "add" and await slots("Friday") == ["Friday"]
    assert tool_spec(add) is add.__easyv2v_tool__           # type: ignore[attr-defined]
    assert tool_spec(tool_spec(slots)) is tool_spec(slots)
    assert await tool_spec(slots).run(day="Friday") == ["Friday"] and await tool_spec(add).run(a=1) == 2

    class Desk:
        @tool(effect="read")
        def room(self, number: int) -> str:
            """A room."""
            return f"room {number}"

    bound = tool_spec(Desk().room)
    assert list(bound.parameters["properties"]) == ["number"] and bound.rule.effect == "read"
    assert await bound.run(number=4) == "room 4"


def test_tool_rule_when_and_status_label() -> None:
    @tool(effect="read", when="the caller asks which times are free", status_label="checking the calendar",
          any_stage=True, run_timeout_s=4.0, confirm="Shall I look at {day}?")
    def free_slots(day: str) -> list[str]:
        """Open appointment times for a day."""
        return [day]

    spec = tool_spec(free_slots)
    assert spec.rule == ToolRule(effect="read", when="the caller asks which times are free", any_stage=True,
                                 status_label="checking the calendar", run_timeout_s=4.0, confirm="Shall I look at {day}?")
    decl = spec.decl()
    assert (decl.name, decl.description, decl.when) == (
        "free_slots", "Open appointment times for a day.", "the caller asks which times are free")


def test_a_misused_decorator_is_e101() -> None:
    with pytest.raises(EasyV2VError, match="E101.*did you mean 'effect'"):
        tool(efect="read")                                  # type: ignore[call-overload]
    with pytest.raises(EasyV2VError, match="E101.*takes a function"):
        tool("read")                                        # type: ignore[call-overload]


async def test_end_call_tool_ends_the_call() -> None:
    runtime = FakeRuntime()
    token = bind_call(runtime.call_handle())
    try:
        said = await end_call.run(reason="all done")
    finally:
        unbind_call(token)
    assert runtime.ended_calls == [(None, "all done")] and "goodbye" in said
    assert end_call.rule.ends_call and end_call.rule.any_stage and end_call.decl().when == end_call.rule.when
    with pytest.raises(EasyV2VError, match="E113"):
        await end_call.run()


def _transfer(account: str, cents: int, memo: Optional[str] = None) -> str:  # noqa: UP045
    """Move money.

    :param cents: the amount
    """
    return f"{account}:{cents}:{memo}"


class _Lookup:
    """Find a customer."""
    def __call__(self, name: str) -> str:
        return name.upper()


async def test_partials_callable_objects_and_classes_are_tools() -> None:
    fixed = tool_spec(functools.partial(_transfer, "acct-1"))          # the name, the text and the hints of the function
    assert (fixed.name, fixed.description) == ("_transfer", "Move money.")
    assert fixed.parameters == {"type": "object", "required": ["cents"], "properties": {
        "cents": {"type": "integer", "description": "the amount"},
        "memo": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}}}
    assert await fixed.run(cents=5) == "acct-1:5:None"

    lookup = tool_spec(_Lookup())
    assert (lookup.name, lookup.description, list(lookup.parameters["properties"])) == ("_Lookup", "Find a customer.", ["name"])
    assert await lookup.run(name="dana") == "DANA"

    made = tool_spec(Address)                               # a class is called to build one
    assert made.name == "Address" and made.parameters["required"] == ["street"]
    assert await made.run(street="High Street", size="l") == Address("High Street", Size.LARGE)


def test_a_tool_that_cannot_be_declared_is_a_coded_error() -> None:
    with pytest.raises(EasyV2VError, match="E101.*did you mean 'write'"):
        tool(effect="wirte")                                # type: ignore[call-overload]    # must not pass for a read
    with pytest.raises(EasyV2VError, match="E101.*no effect"):
        tool(effect=None)                                   # type: ignore[call-overload]
    with pytest.raises(EasyV2VError, match="E101.*cannot mark"):
        tool(len)                                           # nothing can be attached to a builtin
    with pytest.raises(EasyV2VError, match="E103"):
        tool_spec(len)
    for effect in ("read", "write", "irreversible"):
        options: dict[str, Any] = {"effect": effect}

        @tool(**options)
        def act() -> None: ...
        assert tool_spec(act).rule.effect == effect
    more: dict[str, Any] = {"gate_timeout_s": 3.0, "repeatable": True}             # every field of ToolRule is an option
    assert tool(**more)(_transfer) is _transfer
    assert tool_spec(_transfer).rule == ToolRule(gate_timeout_s=3.0, repeatable=True)


async def test_tool_arguments_are_converted_once_and_unknown_ones_fail_before_side_effects() -> None:
    ran: list[Any] = []

    @tool
    def ship(to: Address, sizes: list[Size]) -> str:
        """Ship it."""
        ran.append((to, sizes))
        return "shipped"

    spec = tool_spec(ship)
    assert await spec.run(to={"street": "Low Road"}, sizes=["s", "l"]) == "shipped"
    assert ran == [(Address("Low Road"), [Size.SMALL, Size.LARGE])]
    for bad in ({"to": {"street": "x"}, "sizes": ["huge"]}, {"to": {"road": "x"}, "sizes": []},
                {"to": {"street": "x"}, "sizes": [], "extra": 1}):
        with pytest.raises((TypeError, ValueError), match="huge|road|extra"):       # and the error names the stranger
            await spec.run(**bad)
    assert len(ran) == 1                                    # the function did not start with arguments it cannot take
