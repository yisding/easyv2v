"""The caller's request, rebuilt from the transcript."""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Any

from easyv2v.brains.protocol import BrainTask
from easyv2v.bridge.request import RequestBuilder
from easyv2v.profiles import BridgePolicy
from easyv2v.prompts import text as wrap
from easyv2v.steering.directives import Note
from easyv2v.steering.stages import StageMachine
from easyv2v.types import TaskRecord, TaskStatus, Told
from easyv2v.view import ConversationView
from tests.support import assistant, caller, double, make_action, make_task, make_view


def _build(requests: RequestBuilder, record: TaskRecord, view: ConversationView, **fields: Any) -> BrainTask:
    return requests.build(record, view, **{"provider_request": None, "optional": False, "replaces": None,
                                           "already_done": (), **fields})


def _record(id: str = "t1", **fields: Any) -> TaskRecord:
    return make_task(id, "", **fields)


def test_request_is_the_callers_words_since_the_last_statement() -> None:
    view = make_view(caller("What are your hours?", 1), assistant("Nine to five.", 2), caller("Book me in.", 3),
                     assistant("Which day?", 4), caller("Thursday.", 5))
    task = _build(RequestBuilder(BridgePolicy()), _record(), view)
    assert task.request == "Book me in. ... Thursday." and task.request_from == "transcript"
    assert task.new_turns == view.turns == task.transcript and task.first


def test_only_new_turns_after_a_run() -> None:
    requests = RequestBuilder(BridgePolicy())
    turns = (caller("Book me in.", 1), assistant("Done.", 2))
    _build(requests, _record(), make_view(*turns))
    requests.mark_ran(2)
    assert not requests.newer_than_last_run(make_view(*turns))
    more = make_view(*turns, caller("And a taxi.", 3))
    assert requests.newer_than_last_run(more)
    task = _build(requests, _record("t2"), more)
    assert task.request == "And a taxi." and [turn.text for turn in task.new_turns] == ["And a taxi."]
    assert not task.first and len(task.transcript) == 3


def test_a_turn_that_grows_after_the_run_began() -> None:
    requests = RequestBuilder(BridgePolicy())
    _build(requests, _record(), make_view(caller("Book me in", 1)))
    requests.mark_ran(1)
    grown = make_view(caller("Book me in on Friday.", 1))
    assert requests.newer_than_last_run(grown)
    assert _build(requests, _record("t2"), grown).request == "on Friday."


def test_a_revision_keeps_the_whole_request() -> None:
    requests = RequestBuilder(BridgePolicy())
    first = caller("Book Thursday.", 1)
    _build(requests, _record(), make_view(first))
    revised = make_view(first, assistant("I have noted that.", 2), caller("No, Friday.", 3))
    task = _build(requests, _record(revision=2), revised, replaces="Book Thursday.")
    assert task.request == "Book Thursday. ... No, Friday." and task.replaces == "Book Thursday." and task.revision == 2


def test_provider_text_only_without_words_of_our_own() -> None:
    requests = RequestBuilder(BridgePolicy())
    task = _build(requests, _record(), make_view(), provider_request="Book a table.")
    assert (task.request, task.request_from) == ("Book a table.", "provider")
    task = _build(requests, _record("t2"), make_view(caller("For three.", 1)), provider_request="Book a table.")
    assert (task.request, task.request_from, task.provider_request) == ("For three.", "transcript", "Book a table.")


def test_a_request_from_the_app_stays_as_it_is() -> None:
    task = _build(RequestBuilder(BridgePolicy()), make_task("t1", "Look up the file.", origin="app"),
                  make_view(caller("Hello.", 1)))
    assert task.request == "Look up the file."


def test_facts_stage_and_what_was_never_heard() -> None:
    requests = RequestBuilder(BridgePolicy(deadline_s=33))
    stage: Any = type("Stage", (), {"guidance": "Ask for the day.", "tool_names": lambda self: frozenset({"find"})})()
    requests.stages = double(StageMachine, current=stage)
    unheard = make_task("t0", status=TaskStatus.DONE, told=Told.GAVE_UP, answer="Nine is free.")
    view = make_view(caller("Book me in.", 1), tasks=(unheard,), stage="booking",
                     in_force=(Note("Prefers mornings.", key="habit"), Note("not keyed")))
    task = _build(requests, _record(), view, already_done=(make_action(),), optional=True)
    assert task.facts["habit"] == "Prefers mornings." and "Nine is free." in task.facts.values()
    assert (task.guidance, task.allowed_tools, task.stage) == ("Ask for the day.", frozenset({"find"}), "booking")
    assert task.deadline_s == 33 and task.optional and [action.tool for action in task.already_done] == ["book_slot"]
    requests.mark_ran(1)
    assert "Nine is free." not in _build(requests, _record("t2"), view).facts.values()     # it is told once


def test_every_word_is_requested_once() -> None:
    """Whatever the timing: over a call, each caller word is in exactly one task's request."""
    for seed in range(200):
        chance = random.Random(seed)
        requests = RequestBuilder(BridgePolicy())
        turns: list[Any] = []
        asked: list[str] = []
        said = 0
        for number in range(12):
            for _ in range(chance.randint(1, 3)):
                said += 1
                if turns and turns[-1].who == "caller" and chance.random() < 0.5:
                    turns[-1] = replace(turns[-1], text=f"{turns[-1].text} w{said}")
                else:
                    turns.append(caller(f"w{said}", float(said)))
            view = make_view(*turns)
            asked += _build(requests, _record(f"t{number}"), view).request.replace(" ... ", " ").split()
            requests.mark_ran(len(turns))
            if chance.random() < 0.6:
                turns.append(assistant("Done.", said + 0.5))
        assert asked == [f"w{index + 1}" for index in range(said)], seed


def test_the_voice_addendum_follows_the_policy() -> None:
    def addendum(policy: BridgePolicy) -> str | None:
        requests = RequestBuilder(policy)
        requests.language = "de"
        return _build(requests, _record(), make_view(caller("Hello.", 1))).addendum
    assert addendum(BridgePolicy(agent_addendum=None)) is None
    assert addendum(BridgePolicy(agent_addendum="Be brief.")) == "Be brief."
    assert addendum(BridgePolicy()) == wrap.agent_addendum("de") != ""
