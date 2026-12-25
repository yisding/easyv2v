"""easyv2v.view: the snapshot, the facts with their thread overlay, and the current call."""

from __future__ import annotations

import asyncio
import copy
import json
import random
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from easyv2v.errors import EasyV2VError
from easyv2v.types import Turn
from easyv2v.view import ConversationView, Facts, bind_call, current_call, unbind_call
from tests.support import FakeRuntime, assistant, caller, make_clip, make_view


def _view(*turns: Turn, **fields: Any) -> ConversationView:
    """make_view() returns a subclass with methods of its own; these tests need the real ones."""
    made = make_view(*turns, **fields)
    return ConversationView(**{name: getattr(made, name) for name in ConversationView.__dataclass_fields__})


# ---- the current call ------------------------------------------------------------------------------------

async def test_current_call_contextvar_in_threads() -> None:
    handle = FakeRuntime().call_handle()
    with pytest.raises(EasyV2VError, match="E113"):
        current_call()
    token = bind_call(handle)
    try:
        assert await asyncio.to_thread(current_call) is handle             # to_thread copies the context
        assert await asyncio.create_task(_ask()) is handle
        with ThreadPoolExecutor(1) as bare, pytest.raises(EasyV2VError, match="E113"):
            bare.submit(current_call).result()                             # a bare thread does not inherit it
    finally:
        unbind_call(token)


async def _ask() -> Any:
    return current_call()


async def test_bind_and_unbind_call() -> None:
    outer, inner = FakeRuntime().call_handle(), FakeRuntime().call_handle()
    first = bind_call(outer)
    second = bind_call(inner)
    assert current_call() is inner
    unbind_call(second)
    assert current_call() is outer

    async def other() -> Any:
        token = bind_call(inner)
        await asyncio.sleep(0)
        unbind_call(token)
        return current_call()

    task = asyncio.create_task(other())
    await asyncio.sleep(0)
    assert current_call() is outer and await task is outer                 # a binding stays in its own task
    unbind_call(first)
    with pytest.raises(EasyV2VError, match="E113"):
        current_call()


# ---- facts ------------------------------------------------------------------------------------------------

WRITES: list[tuple[Callable[[Facts], object], tuple[str, ...], dict[str, Any]]] = [
    (lambda f: f.__setitem__("a", 9), ("a",), {"a": 9, "b": 2}),
    (lambda f: f.__delitem__("a"), ("a",), {"b": 2}),
    (lambda f: f.update({"a": 3}, c=4), ("a", "c"), {"a": 3, "b": 2, "c": 4}),
    (lambda f: f.update([("c", 1)]), ("c",), {"a": 1, "b": 2, "c": 1}),
    (lambda f: f.__ior__({"c": 5}), ("c",), {"a": 1, "b": 2, "c": 5}),
    (lambda f: f.pop("b"), ("b",), {"a": 1}),
    (lambda f: f.popitem(), ("b",), {"a": 1}),
    (lambda f: f.setdefault("c", 7), ("c",), {"a": 1, "b": 2, "c": 7}),
    (lambda f: f.clear(), ("a", "b"), {}),
    (lambda f: f.set("a", 5, share=True), ("a",), {"a": 5, "b": 2}),
    (lambda f: f.share("a", "b"), ("a", "b"), {"a": 1, "b": 2}),
]


async def test_facts_notify_on_every_write_path() -> None:
    for write, keys, after in WRITES:
        seen: list[tuple[tuple[str, ...], dict[str, Any]]] = []

        def changed(names: tuple[str, ...], seen: list[Any] = seen) -> None:
            seen.append((names, dict(facts)))

        facts = Facts({"a": 1, "b": 2}, on_change=changed)
        write(facts)
        assert seen == [(keys, after)], keys                               # once, after the write
        assert facts == after

    calls: list[tuple[str, ...]] = []
    facts = Facts({"a": 1}, on_change=calls.append)
    assert facts.pop("zz", None) is None and facts.setdefault("a", 9) == 1 and facts.get("zz") is None
    facts.update({})
    with pytest.raises(KeyError):
        del facts["zz"]
    with pytest.raises(KeyError):
        facts.pop("zz")
    assert calls == []                                                     # nothing was written


async def test_shared_facts() -> None:
    facts = Facts({"tier": "gold"})
    assert facts.shared == frozenset()
    facts.set("day", "Friday", share=True)
    facts.set("secret", 1)
    facts.share("tier")
    facts.set("day", "Monday")
    assert facts.shared == {"day", "tier"} and facts["day"] == "Monday"


async def test_facts_reads_and_copies() -> None:
    facts = Facts({"a": 1, "b": 2})
    for copied in (dict(facts), {**facts}, facts.copy(), copy.copy(facts), copy.deepcopy(facts), json.loads(json.dumps(facts))):
        assert type(copied) is dict and copied == {"a": 1, "b": 2}
    assert list(facts) == list(facts.keys()) == ["a", "b"] and list(facts.values()) == [1, 2] and len(facts) == 2
    assert facts == Facts({"a": 1, "b": 2}) and facts != {"a": 1} and "a" in facts and repr(facts) == "{'a': 1, 'b': 2}"
    assert facts | {"c": 3} == {"a": 1, "b": 2, "c": 3} == {"c": 3} | facts
    for name in facts:                                                     # an iterator is of a copy
        facts[name + name] = 0
    assert len(facts) == 4


async def test_facts_overlay_reads_own_write_off_loop() -> None:
    changed: list[tuple[tuple[str, ...], int]] = []
    facts = Facts({"a": 1, "b": 2}, on_change=lambda keys: changed.append((keys, threading.get_ident())))
    home = threading.get_ident()

    def work() -> None:
        facts["a"] = 10
        facts.set("c", 3, share=True)
        del facts["b"]
        facts.update(d=4)
        assert facts == {"a": 10, "c": 3, "d": 4} and dict(facts) == {**facts} == {"a": 10, "c": 3, "d": 4}
        assert facts["a"] == 10 and "b" not in facts and facts.get("b", "gone") == "gone" and len(facts) == 3
        assert facts.pop("d") == 4 and "d" not in facts and facts.shared == {"c"}

    def look() -> tuple[dict[str, Any], frozenset[str]]:
        return dict(facts), facts.shared

    with ThreadPoolExecutor(1) as writer, ThreadPoolExecutor(1) as other:
        writer.submit(work).result()                       # blocks the loop, so nothing can be applied meanwhile
        assert dict(dict.items(facts)) == {"a": 1, "b": 2}
        assert other.submit(look).result() == ({"a": 1, "b": 2}, frozenset())           # only the writer sees it
        assert writer.submit(look).result() == ({"a": 10, "c": 3}, frozenset({"c"}))
        assert facts == {"a": 10, "b": 2, "c": 3} and facts.shared == {"c"}     # a read on the loop applies what was set,
        assert other.submit(look).result()[0] == {"a": 10, "b": 2, "c": 3}      # but a removal waits for the loop's step,
        assert changed == []                                                    # and a read never calls back
        await asyncio.sleep(0)
        assert facts == {"a": 10, "c": 3} == other.submit(look).result()[0] and facts.shared == {"c"}
    assert [keys for keys, _ in changed] == [("a",), ("c",), ("b",), ("d",), ("d",)]
    assert {thread for _, thread in changed} == {home}      # on_change runs on the loop's thread

    for number in range(200):                               # a tool's writes are visible as soon as its result is
        await asyncio.to_thread(facts.__setitem__, "e", number)
        assert facts["e"] == number
    await asyncio.sleep(0)
    assert len(changed) == 205 and changed[-1] == (("e",), home)


async def test_facts_many_threads_lose_no_write() -> None:
    facts = Facts()
    rng = random.Random(1)
    names = [f"k{number}" for number in range(400)]
    rng.shuffle(names)

    def write(part: list[str]) -> None:
        for name in part:
            facts[name] = name
            assert facts[name] == name

    await asyncio.gather(*(asyncio.to_thread(write, names[at::8]) for at in range(8)))
    assert facts == {name: name for name in names}


def test_facts_made_before_the_loop_runs() -> None:
    changed: list[int] = []
    facts = Facts(on_change=lambda keys: changed.append(threading.get_ident()))
    facts["early"] = 1                                      # no loop yet: applied at once
    assert facts == {"early": 1} and len(changed) == 1

    async def call() -> None:
        assert facts["early"] == 1                          # the session's loop touches it first and owns it
        await asyncio.to_thread(facts.__setitem__, "late", 2)
    asyncio.run(call())
    assert facts == {"early": 1, "late": 2} and set(changed) == {threading.get_ident()}

    with ThreadPoolExecutor(1) as pool:                     # the call is over and its loop is closed
        pool.submit(facts.__setitem__, "after", 3).result()
    assert facts["after"] == 3 and len(changed) == 2        # applied, and the session is not called from that thread
    facts["home"] = 4                                       # the thread that owned the loop still writes inline
    assert facts["home"] == 4 and len(changed) == 3


async def test_facts_loop_and_thread_writes_keep_their_order() -> None:
    changed: list[tuple[str, ...]] = []
    facts = Facts(on_change=changed.append)
    with ThreadPoolExecutor(1) as worker:
        worker.submit(facts.update, {"x": 1, "only_theirs": 1}).result()
        facts["x"] = 2                                      # written later, on the loop: it must not be overwritten
        assert facts == {"x": 2, "only_theirs": 1} and changed == [("x", "only_theirs"), ("x",)]
        worker.submit(facts.pop, "x").result()
        assert worker.submit(facts.get, "x", "gone").result() == "gone" and facts["x"] == 2       # a removal waits
        facts.set("x", 3)                                   # the pop came first, so the set wins
    await asyncio.sleep(0)
    assert facts == {"x": 3, "only_theirs": 1} and changed[2:] == [("x",), ("x",)]


async def test_facts_report_every_write_when_on_change_raises() -> None:
    seen: list[tuple[str, ...]] = []

    def changed(keys: tuple[str, ...]) -> None:
        seen.append(keys)
        if keys == ("a",):
            raise ValueError("a guard failed")

    facts = Facts(on_change=changed)
    with ThreadPoolExecutor(1) as worker:
        worker.submit(facts.__setitem__, "a", 1).result()
        worker.submit(facts.__setitem__, "b", 2).result()
    with pytest.raises(ValueError, match="a guard failed"):
        facts["c"] = 3                                      # the write itself is applied, and so are the two before it
    assert seen == [("a",), ("b",), ("c",)] and facts == {"a": 1, "b": 2, "c": 3}


async def test_facts_loop_copy_is_never_torn_by_a_thread() -> None:
    """dict(facts) asks for the keys and then for each value. A deletion from a tool's thread must not land in between."""
    facts = Facts({f"k{number}": number for number in range(40)})
    stop = threading.Event()

    def churn() -> None:
        while not stop.is_set():
            facts["extra"] = 1
            del facts["extra"]
            facts.pop("k7", None)
            facts["k7"] = 7

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        with ThreadPoolExecutor(1) as worker:
            running = worker.submit(churn)
            try:
                for _ in range(3_000):
                    copied = dict(facts)                    # KeyError here would end a Core step
                    assert {**facts}.keys() >= copied.keys() - {"extra", "k7"} and len(copied) >= 39
                    if _ % 100 == 0:
                        await asyncio.sleep(0)              # lets the waiting writes in
            finally:
                stop.set()
            running.result()
    finally:
        sys.setswitchinterval(interval)
    await asyncio.sleep(0)
    assert facts == {**{f"k{number}": number for number in range(40)}}


# ---- the snapshot ----------------------------------------------------------------------------------------

def test_view_heard_did_last_caller_and_transcript() -> None:
    clip = make_clip("Calls are recorded.")
    view = _view(Turn("app", "Calls are recorded.", 0.0), caller("Two slots?", 1.0),
                 assistant("Yes, nine", 2.0, unheard=" or ten "), caller("Nine.", 3.0),
                 assistant("", 4.0, unheard="Done."), clips_heard=frozenset({clip.id}), tools_done=frozenset({"find_slots"}))
    assert view.heard(clip) and view.heard(clip.id) and not view.heard("other") and not view.heard(make_clip("Another."))
    assert view.did("find_slots") and not view.did("book_slot")
    assert view.last_caller == "Nine." and view.last_assistant == ""
    lines = ["Recording: Calls are recorded.", "Caller: Two slots?", "Assistant: Yes, nine [not heard: or ten]",
             "Caller: Nine.", "Assistant: [not heard: Done.]"]
    assert view.transcript() == view.transcript(9) == "\n".join(lines)
    assert view.transcript(2) == "\n".join(lines[-2:]) and view.transcript(0) == ""
    empty = _view()
    assert (empty.transcript(), empty.last_caller, empty.last_assistant) == ("", "", "")
