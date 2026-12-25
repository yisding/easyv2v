"""The task ledger: pure state, so plain tests."""

from __future__ import annotations

import random

import pytest

from easyv2v.bridge.ledger import TaskLedger
from easyv2v.types import TaskStatus, Told
from tests.support.build import make_action

ENDED = {TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.STOPPED, TaskStatus.NOISE}


def ledger_with(*provider_ids: str | None) -> TaskLedger:
    ledger = TaskLedger("c1")
    for provider_id in provider_ids:
        ledger.open("book a table", origin="handoff", provider_id=provider_id, stage_rev=1)
    return ledger


def test_task_ledger_properties() -> None:
    """Random operations; what must hold after each of them."""
    for seed in range(60):
        rng = random.Random(seed)
        ledger, closes, ended = TaskLedger("c1"), dict[str, int](), dict[tuple[str, int], TaskStatus]()
        issued: list[str] = []
        for step in range(80):
            tasks = ledger.all
            action = rng.choice(["open", "attach", "revise", "status", "status", "answer", "answer", "action", "told"])
            if action == "open" or not tasks:
                issued.append(f"w{step}")
                parent = rng.choice(tasks).id if tasks and rng.random() < 0.5 else None
                ledger.open("words", origin="handoff", provider_id=issued[-1], stage_rev=0, parent=parent)
                continue
            task = rng.choice(tasks)
            if action == "attach":
                issued.append(rng.choice([*issued, f"w{step}"]))
                ledger.attach(task.id, issued[-1])
                assert ledger.get(task.id).provider_ids.count(issued[-1]) == 1
            elif action == "revise":
                after = ledger.revise(task.id, "newer words")
                assert (after.revision, after.answer) == (task.revision + 1, None)
                assert not ledger.is_current(task.id, task.revision)
            elif action == "status":
                status = rng.choice(list(TaskStatus))
                ledger.set_status(task.id, status, answer="so")
                if status in ENDED:
                    ended.setdefault((task.id, task.revision), status)
            elif action == "answer":
                id = rng.choice(issued)
                closes[id] = closes.get(id, 0) + ledger.mark_answered(id, rng.choice(["answered", "joined", "withdrawn"]))
            elif action == "action":
                record = make_action(call_id=f"c{step}", key=rng.choice("abc"), revision=task.revision,
                                     status=rng.choice(["asked", "denied", "running", "ok", "failed", "unknown"]))
                ledger.upsert_action(task.id, record)
                assert ledger.get(task.id).actions[-1] == record
            else:
                ledger.set_told(task.id, rng.choice(list(Told)), offered=True)
                assert ledger.get(task.id).offers == task.offers + 1
            # one close per provider id, and an id means one task
            assert all(count <= 1 for count in closes.values())
            assert set(ledger.unanswered()) == {id for id in issued if not closes.get(id)}
            owners = [id for item in ledger.all for id in item.provider_ids]
            assert len(owners) == len(set(owners))
            # the first end of a revision is its only end
            for (id, revision), status in ended.items():
                if ledger.is_current(id, revision):
                    assert ledger.get(id).status is status
            # the active task and the queue are the open tasks, oldest first
            still_open = [item for item in ledger.all if item.status not in ENDED]
            assert [*([ledger.active] if ledger.active else []), *ledger.queued] == still_open
            assert [item.id for item in ledger.all] == [f"t{n + 1}" for n in range(len(ledger.all))]
            for item in ledger.all:
                assert item.asking is None or item.status is TaskStatus.ASKING


def test_a_reused_id_moves_to_the_later_task_and_a_closed_id_stays_closed() -> None:
    ledger = ledger_with("w1", "w2")
    assert ledger.mark_answered("w1")
    ledger.attach("t2", "w1")
    assert (ledger.get("t1").provider_ids, ledger.get("t2").provider_ids) == ((), ("w2", "w1"))
    assert ledger.unanswered() == ("w2",)
    assert not ledger.mark_answered("w1", "withdrawn")
    assert ledger.mark_answered("never seen")
    assert not ledger.mark_answered("never seen")


def test_revise_reopens_a_task_whose_answer_was_held() -> None:
    ledger = ledger_with("w1")
    ledger.set_status("t1", TaskStatus.DONE, answer="Friday at 3")
    assert ledger.active is None
    record = ledger.revise("t1", "make it Thursday", provider_id="w2")
    assert (record.status, record.answer, record.revision, record.request) == (
        TaskStatus.SETTLING, None, 2, "make it Thursday")
    assert ledger.active == record


def test_replay_and_admission_use_the_shared_namespace() -> None:
    ledger = ledger_with("w1")
    child = ledger.open("and a bag", origin="handoff", provider_id=None, stage_rev=1, parent="t1")
    grandchild = ledger.open("and a seat", origin="handoff", provider_id=None, stage_rev=1, parent=child.id)
    other = ledger.open("something else", origin="handoff", provider_id=None, stage_rev=1)
    assert ledger.key_namespace(grandchild.id) == "t1"
    ledger.upsert_action("t1", make_action(key="k", status="running"))
    assert ledger.replay(grandchild.id, "k") is None
    assert ledger.write_in_flight("t1") and ledger.write_admitted("t1")
    ledger.upsert_action("t1", make_action(key="k", result="booked"))
    assert len(ledger.get("t1").actions) == 1
    replayed = ledger.replay(grandchild.id, "k")
    assert replayed is not None and replayed.result == "booked"
    assert ledger.replay(other.id, "k") is None
    assert not ledger.write_in_flight("t1") and ledger.write_admitted("t1")


@pytest.mark.parametrize(("effect", "status"), [("read", "ok"), ("write", "denied"), ("write", "asking")])
def test_these_do_not_pass_the_point_of_no_return(effect: str, status: str) -> None:
    ledger = ledger_with("w1")
    ledger.upsert_action("t1", make_action(effect=effect, status=status))
    assert not ledger.write_admitted("t1")


def test_a_follow_up_needs_an_existing_parent() -> None:
    with pytest.raises(KeyError):
        ledger_with().open("more", origin="handoff", provider_id=None, stage_rev=0, parent="t9")
    assert ledger_with("w1").set_request("t1", "more words").revision == 1
