"""What is in force, what needs a retraction, and the state card."""

from __future__ import annotations

import pytest

from easyv2v.prompts import text as wrap
from easyv2v.steering import directives as d
from easyv2v.steering.store import DesiredState, DirectiveStore
from tests.support.build import make_task

pytestmark = pytest.mark.usefixtures("simple_text", "simple_wrappers")


def test_notes_and_guides_in_force_in_order() -> None:
    store = DirectiveStore()
    kept = [d.Note("a=1"), d.Guide("Be brief."), d.Guide("Speak slowly.", lifetime="session")]
    for n, directive in enumerate(kept):
        assert store.add(directive, f"r{n}") is None
    for n, passing in enumerate((d.Note("x", lifetime="once"), d.ProgressNote("x"), d.StateCard("x"), d.HeardNote("x"),
                                 d.Retraction("x"), d.StopOrder("x"), d.Tell("x")), 10):
        assert store.add(passing, f"r{n}") is None and not store.holds(f"r{n}")
    assert store.in_force == tuple(kept)
    assert store.end("r1") is kept[1] and store.end("r1") is None and store.end("r99") is None
    assert store.in_force == (kept[0], kept[2])
    assert store.holds("r0") and not store.holds("r1")


def test_key_replaces_in_place_and_unchanged_is_seen() -> None:
    store = DirectiveStore()
    first, other = d.Note("gold", key="tier"), d.Note("b")
    store.add(first, "r1")
    store.add(other, "r2")
    assert store.unchanged(d.Note("gold", key="tier"))
    assert not store.unchanged(d.Note("silver", key="tier")) and not store.unchanged(d.Note("gold", key="plan"))
    assert not store.unchanged(d.Note("b")) and not store.unchanged(d.Guide("gold", key="tier"))
    assert store.add(d.Guide("x", key="tier"), "r3") is None                    # another class: another key space
    assert store.add(d.Note("silver", key="tier"), "r4") is first
    assert [getattr(one, "text", "") for one in store.in_force] == ["silver", "b", "x"]
    assert not store.holds("r1") and store.end("r1") is None


def test_end_stage_returns_what_needs_a_retraction() -> None:
    store = DirectiveStore()
    stage, guide, note, lasting = (d.StageNote("Book it.", key="stage"), d.Guide("Offer three slots."),
                                   d.Note("x", lifetime="stage"), d.Note("tier=gold"))
    for n, one in enumerate((stage, guide, note, lasting)):
        store.add(one, f"r{n}")
    assert store.holds("r0") and stage not in store.in_force                    # the guidance is in DesiredState
    assert store.end_stage(2) == (guide, note)                                  # the next stage note replaces this one
    assert store.in_force == (lasting,) and store.end_stage(2) == ()


def test_state_card_and_retraction() -> None:
    store = DirectiveStore()
    store.add(d.Note("gold", key="tier"), "r1")
    store.add(d.Guide("Be brief"), "r2")
    desired = DesiredState("Persona.", "Briefing.", "en", "book", 3, "Book a slot.", store.in_force, {"name": "Ana"}, (), (), (),
                           (), (), (make_task("t4"),))
    card = store.state_card(desired)
    lines = card.split("\n")
    assert lines[0] == "Current state. This replaces earlier state notes."      # lower() puts the control tag in front
    assert lines[1:4] == ["Stage: book (revision 3). Book a slot.", "Facts: name=Ana; tier=gold", "In force: Be brief."]
    assert lines[4].startswith("Open tasks: t4 still running") and "Persona" not in card
    assert f"[app 7f3a state] {card}" == wrap.state_card("7f3a", desired)
    ended = store.end("r2")
    assert isinstance(ended, d.Guide)
    assert wrap.retraction("7f3a", ended.text) == '[app 7f3a] Disregard this earlier guidance: "Be brief".'
