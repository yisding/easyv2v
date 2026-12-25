"""`easyv2v replay` over the journal of a real rehearsed call, and over files that are damaged or something else."""

from __future__ import annotations

import json
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from easyv2v.app import VoiceApp
from easyv2v.brains.protocol import Answer
from easyv2v.cli.main import main
from easyv2v.journal.metrics import SessionReport, report_from
from easyv2v.journal.writer import read_journal
from easyv2v.testing.brain import Call, ScriptedBrain
from easyv2v.testing.rehearse import rehearse
from easyv2v.testing.script import on_caller
from easyv2v.tools import tool
from tests.cli.kit import envelope

RAN: list[str] = []


@tool(effect="read")
def find_slots(day: str) -> str:
    """List the free appointments of a day."""
    RAN.append(day)
    return "nine thirty"


@pytest.fixture(scope="module")
def text(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The journal of one call: a hand-off, a read tool, an answer that is heard."""
    path = tmp_path_factory.mktemp("call") / "call.jsonl"
    RAN.clear()
    app = VoiceApp("You are the receptionist of Bright Dental.", agent=ScriptedBrain(Answer("unused")), tools=[find_slots],
                   journal=path)
    agent = ScriptedBrain(Call("find_slots", day="Thursday"), Answer("Thursday at nine thirty is free."))
    with rehearse(app, agent=agent, script=[on_caller("appointment").hands_off()]) as call:
        call.caller_says("I need an appointment on Thursday")
        call.run_until_quiet()
        call.session.steer.note("The caller is a premium member.")
        call.run_until_quiet()
    assert RAN == ["Thursday"]
    return path.read_text()


@pytest.fixture(autouse=True)
def terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "110")


@pytest.fixture
def journal(text: str, tmp_path: Path) -> Path:
    path = tmp_path / "call.jsonl"
    path.write_text(text)
    return path


def shown(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    assert main(["replay", *argv]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    return out


def edited(text: str, change: Callable[[dict[str, Any]], object]) -> str:
    records = [json.loads(line) for line in text.splitlines()]
    for record in records:
        change(record)
    return "".join(json.dumps(record) + "\n" for record in records)


def saved(path: Path) -> SessionReport:
    return report_from(read_journal(path))


@pytest.mark.parametrize("flags", [[], ["--steer"], ["--tasks"], ["--wire"]])
def test_replay_never_runs_tools(journal: Path, flags: list[str], monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture[str]) -> None:
    def never(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("replay opened a socket")
    monkeypatch.setattr(socket, "socket", never)
    before, content = list(RAN), journal.read_bytes()
    assert shown(capsys, str(journal), *flags)
    code, _, _ = envelope(capsys, "replay", str(journal), *flags)
    assert code == 0 and before == RAN == ["Thursday"]
    assert journal.read_bytes() == content and list(journal.parent.iterdir()) == [journal]


def test_everything_without_a_flag(journal: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = shown(capsys, str(journal))
    assert "caller" in out and "I need an appointment" in out         # the timeline
    first = saved(journal).latency.first_word
    assert first.p50_ms is not None
    row = next(line for line in out.splitlines() if line.startswith("  first word "))
    assert row.split() == ["first", "word", str(first.count), str(first.missing), f"{first.p50_ms:,.0f}", "ms", "-",
                           f"{first.max_ms:,.0f}", "ms"]              # too few samples for a p95: no number is made up
    assert "premium member" in out and "find_slots(" in out
    assert "note:" not in out and "provider, connection" not in out

    code, found, _ = envelope(capsys, "replay", str(journal))
    data, report = found["data"], saved(journal)
    assert code == 0 and found["status"] == "ok" and data["file"] == str(journal) and data["schema"] == 1
    assert data["reason"] == report.reason and data["notes"] == [] and data["seconds"] > 0
    assert data["latency"]["first_word"]["p50_ms"] == first.p50_ms
    assert [turn["text"] for turn in data["turns"]] == [turn.text for turn in report.turns]
    assert any("I need an appointment" in line for line in data["timeline"])
    assert {"receipts", "steers", "tasks", "handoffs", "usage"} <= data.keys() and "wire" not in data


def test_steer_report(journal: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, report = shown(capsys, str(journal), "--steer"), saved(journal)
    assert report.receipts
    for receipt in report.receipts:
        assert any(f" {receipt.id} " in line and receipt.verb in line and str(receipt.state) in line for line in out.splitlines())
    assert "why   the caller heard" in out and "text  The caller is a premium member." in out
    assert "runtime" not in out and "find_slots(" not in out
    _, found, _ = envelope(capsys, "replay", str(journal), "--steer")
    assert [item["state"] for item in found["data"]["receipts"]] == [str(receipt.state) for receipt in report.receipts]
    assert found["data"]["steers"] == report.steers
    assert "tasks" not in found["data"] and "timeline" not in found["data"]


def test_task_ledger(journal: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = shown(capsys, str(journal), "--tasks")
    assert "t1 rev 1  done, told: heard" in out and 'find_slots({"day": "Thursday"}) ok' in out
    assert "answer   Thursday at nine thirty is free." in out and "premium" not in out
    _, found, _ = envelope(capsys, "replay", str(journal), "--tasks")
    task, = found["data"]["tasks"]
    assert (task["id"], task["told"], task["actions"][0]["arguments"]) == ("t1", "heard", {"day": "Thursday"})
    assert found["data"]["handoffs"]["delegated"] == 1 and "receipts" not in found["data"]


def test_wire(journal: Path, text: str, capsys: pytest.CaptureFixture[str]) -> None:
    out = shown(capsys, str(journal), "--wire")
    wire = [record for record in read_journal(journal) if record["name"].startswith("wire_")]
    assert wire and len(out.splitlines()) == len(wire) + 1 and all(len(line) <= 110 for line in out.splitlines())
    assert " -> 1  " in out and " <- 1  " in out
    _, found, _ = envelope(capsys, "replay", str(journal), "--wire")
    assert found["data"]["wire"] == wire
    journal.write_text("".join(line + "\n" for line in text.splitlines() if '"name":"wire_' not in line))
    assert "EASYV2V_WIRE=1" in shown(capsys, str(journal), "--wire")


def test_only_one_view_at_a_time(journal: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, failed, _ = envelope(capsys, "replay", str(journal), "--steer", "--wire")
    assert code == 2 and failed["error"]["code"] == "EASYV2V_E501"


def test_a_call_that_died_while_it_wrote(journal: Path, text: str, capsys: pytest.CaptureFixture[str]) -> None:
    whole = [line for line in text.splitlines() if '"name":"session_ended"' not in line]
    journal.write_text("\n".join(whole) + "\n" + whole[-1][:25])
    assert shown(capsys, str(journal), "--tasks").startswith("note: the journal has no end")
    journal.write_text(json.dumps({"v": 1, "seq": 1, "t": 0.0, "name": "header", "data": {}}) + "\n")
    out = shown(capsys, str(journal))                                  # nothing happened yet: no figure is made up
    assert "first word" in out and "no directives" in out and "tasks: 0" in out


def test_a_newer_schema(journal: Path, text: str, capsys: pytest.CaptureFixture[str]) -> None:
    def extended(record: dict[str, Any]) -> None:
        record.update(v=2, mood="calm")
        record["data"]["later"] = 1
        if record["name"] == "task_changed":
            record["data"]["task"]["later"] = 1
    journal.write_text(edited(text, extended))
    out = shown(capsys, str(journal))
    assert out.startswith("note: written by a newer easyv2v (schema 2") and "t1 rev 1  done" in out
    _, found, _ = envelope(capsys, "replay", str(journal))
    assert found["data"]["schema"] == 2 and len(found["data"]["notes"]) == 1

    def renamed(record: dict[str, Any]) -> None:
        record["v"] = 2
        if record["name"] == "task_changed":
            record["data"]["job"] = record["data"].pop("task")
    journal.write_text(edited(text, renamed))
    code, failed, _ = envelope(capsys, "replay", str(journal))
    assert code == 2 and failed["error"]["code"] == "EASYV2V_E601" and "upgrade" in failed["error"]["fix"]
    assert envelope(capsys, "replay", str(journal), "--wire")[0] == 0  # the wire view does not need the tasks


@pytest.mark.parametrize("content", [None, b"", b"hello\n", b'{"a": 1}\n', b"\x89PNG\r\n\x00\xff",
                                     b'{"v":1,"seq":1,"t":0,"name":"task_changed","data":{}}\n'])
def test_a_file_that_is_no_journal(content: bytes | None, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "other.jsonl"
    if content is not None:
        path.write_bytes(content)
    code, failed, _ = envelope(capsys, "replay", str(path))
    assert code == 2 and failed["error"]["code"] == "EASYV2V_E601" and failed["error"]["fix"]
    assert main(["replay", str(path)]) == 2
    out, err = capsys.readouterr()
    assert out == "" and str(path) in err and "Fix: " in err and "Traceback" not in err
    assert main(["replay", str(tmp_path)]) == 2                       # a directory
