"""`easyv2v demo`: what it prints is what the journal of the call holds, and each mode shows what it promises."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from easyv2v.cli.main import main
from easyv2v.journal.metrics import SessionReport, render_timeline, report_from
from easyv2v.journal.writer import read_journal
from easyv2v.profiles import BALANCED, FAST, STRICT

KEYS = ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "AZURE_OPENAI_API_KEY", "ANTHROPIC_API_KEY")


@dataclass(frozen=True)
class Shown:
    text: str
    timeline: str                                          # with single spaces, so that a wrapped line can be found
    data: dict[str, Any]
    records: list[Any]
    report: SessionReport
    keys_read: list[str]

    def named(self, name: str) -> list[Any]:
        return [record["data"] for record in self.records if record["name"] == name]

    @property
    def heard(self) -> str:
        """Decoded from the audio that was played, not from our own ledger."""
        return str(self.named("played_words")[-1]["words"])

    def receipt(self, text: str) -> Any:
        return next(receipt for receipt in self.report.receipts if receipt.text.startswith(text))


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    """Runs the command once per set of arguments, as text and as JSON, with provider keys in the environment."""
    seen: dict[tuple[str, ...], Shown] = {}

    def play(*argv: str) -> Shown:
        if argv in seen:
            return seen[argv]
        folder, read = tmp_path_factory.mktemp("demo"), list[str]()
        with pytest.MonkeyPatch.context() as patch, pytest.MonkeyPatch.context() as spy:
            patch.chdir(folder)
            patch.setenv("COLUMNS", "110")
            patch.delenv("EASYV2V_JOURNAL", raising=False)
            for key in KEYS:
                patch.setenv(key, "not-a-key")
            look_up = type(os.environ).__getitem__

            def watched(environ: Any, name: str) -> str:
                if name in KEYS:
                    read.append(name)
                return look_up(environ, name)
            spy.setattr(type(os.environ), "__getitem__", watched)
            printed = _stdout(["demo", *argv])
            data = json.loads(_stdout(["demo", *argv, "--json"]))
        assert data["status"] == "ok" and data["command"] == "demo" and data["schema_version"] == 1
        saved = list((folder / ".easyv2v/sessions").iterdir())
        assert [file.name for file in saved] == ["demo.jsonl"]        # of two calls: the file holds the one shown last
        records = list(read_journal(saved[0]))
        seen[argv] = Shown(printed, " ".join(render_timeline(records, width=400).split()), data["data"], records,
                           report_from(records), read)
        return seen[argv]
    yield play


def _stdout(argv: list[str]) -> str:
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert main(argv) == 0
    return out.getvalue()


def test_demo_runs_offline_and_reports_clocks(demo: Any) -> None:
    """T54. The network is blocked for every test."""
    shown = demo()
    assert shown.keys_read == []
    position = 0
    for part in ("[clip] This call is recorded.", "say enforced", "greeting observed", "book_slot denied: stage", "t1 told: heard",
                 "stage verify -> schedule (rev 2)", "task t3 revised (rev 2)", "t3 told: heard", "guide delivered, held",
                 "recovery ! no hand-off", "monitor ! no_guarantees tripped", "correct observed", "question observed",
                 "t4 question answered: yes", "tool + book_slot", "t4 told: heard", "guide FAILED"):
        position = shown.timeline.index(part, position)
    latency = shown.report.latency
    assert latency.first_word.count >= 5 and latency.answer.count >= 4 and latency.reserve.p50_ms == 100
    assert latency.added_hold.p50_ms == 0
    assert re.search(rf"first word p50 .*{latency.first_word.p50_ms / 1000:.1f} s", shown.text)
    assert "simulated" in shown.data and "Latencies are the script's" in shown.text
    assert "easyv2v replay .easyv2v/sessions/demo.jsonl" in shown.text


def test_demo_prints_only_lines_of_its_own_journal(demo: Any) -> None:
    for argv in ((), ("--disobey",), ("--bare",)):
        shown = demo(*argv)
        everything = set(render_timeline(shown.records, width=110).split("\n"))
        printed = shown.text.split("\n\n")[1].split("\n")
        assert len(printed) > 40 and shown.data["timeline"] == printed
        assert [line for line in printed if line not in everything] == []


def test_demo_receipts_tell_the_truth(demo: Any) -> None:
    shown = demo()
    closing, pace = shown.receipt("End every reply"), shown.receipt("Speak more slowly")
    states = [data["record"]["state"] for data in shown.named("directive_state") if data["record"]["id"] == closing.id]
    assert closing.state == "failed" and "acked" in states and "anything else" not in shown.heard
    assert pace.state == "delivered" and pace.held_ms > 1000 and not pace.forced
    assert "guarantee a" not in shown.heard and "results vary" in shown.heard
    booked = [action for task in shown.report.tasks for action in task.actions if action.tool == "book_slot" and action.status == "ok"]
    assert [action.arguments for action in booked] == [{"day": "Thursday", "time": "nine thirty"}]
    assert shown.data["certain"] == {"tools denied by stage": "1 of 1", "writes without a yes": "0", "notice heard": "in full",
                                     "booked": "Thursday at nine thirty"}
    assert shown.report.handoffs.recovered == 1 and shown.report.handoffs.superseded == 1


def test_demo_disobey_still_enforces(demo: Any) -> None:
    shown = demo("--disobey")
    assert [data["rule"] for data in shown.named("tool_denied") if data["name"] == "book_slot"] == ["stage", "timeout"]
    assert not [data for data in shown.named("tool_finished") if data["name"] == "book_slot"]
    assert shown.heard.startswith("This call is recorded.") and shown.named("clip_played")[0]["fraction"] == 1.0
    assert "I've booked that for you" in shown.heard and shown.named("claim_unbacked")
    states = {receipt.verb: receipt.state for receipt in shown.report.receipts if receipt.verb in ("say", "correct", "question")}
    assert states == {"say": "enforced", "correct": "failed", "question": "failed"}
    assert shown.receipt("End every reply").state == "failed"
    assert shown.data["certain"]["booked"] == "nothing" and shown.data["certain"]["writes without a yes"] == "0"


def test_demo_bare_shows_the_failures(demo: Any) -> None:
    shown = demo("--bare")
    assert "You're booked, tomorrow at two." in shown.heard and "guarantee a perfect result every single time." in shown.heard
    assert "For tomorrow I have" in shown.heard                # the stale answer, after the caller had changed their mind
    assert not shown.named("tool_denied") and not shown.named("handoff_recovered") and shown.named("promise_unbacked")
    assert shown.data["certain"] == {"tools denied by stage": "0 of 1", "writes without a yes": "1", "notice heard": "in full",
                                     "booked": "tomorrow at two"}
    assert "0 recovered" in shown.data["caught"]["hand-offs missed"]
    assert list(shown.data["profiles"]) == ["balanced"]


def test_demo_profile_table_matches_profiles(demo: Any) -> None:
    """The columns of the table are what each profile measures when it is run alone."""
    table = demo().data["profiles"]
    assert list(table) == ["fast", "balanced", "strict"]
    for profile in (FAST, BALANCED, STRICT):
        alone = demo("--profile", profile.name)
        assert alone.data["profiles"] == {profile.name: table[profile.name]}
        assert alone.named("header")[0]["profile"]["name"] == profile.name
        hold = alone.report.latency.added_hold                 # balanced holds only while it is armed, after the trip
        assert hold.p50_ms > 0 if profile.hold == "always" else hold.p50_ms == 0
        assert hold.max_ms <= profile.hold_ms
        assert table[profile.name]["heard of the banned promise"].startswith("0 of") == (profile.hold == "always")
        assert table[profile.name]["hand-offs recovered"] == "1 of 1"
        assert ("fast changes the hand-off settle" in alone.text) == (profile is FAST)


@pytest.mark.parametrize("model", ["gemini/gemini-live-1", "gemini/gemini-live-duplex-1", "openai/gpt-live-1.1", "scripted/turn-based"])
def test_demo_enforces_the_same_on_every_row(demo: Any, model: str) -> None:
    shown = demo("--like", model, "--profile", "balanced")
    assert shown.named("header")[0]["model"] == model and shown.keys_read == []
    certain, rules = shown.data["certain"], [data["rule"] for data in shown.named("tool_denied") if data["name"] == "book_slot"]
    assert certain[f"tools denied by {rules[0]}"] == "1 of 1" and rules[0] == ("model" if "duplex" in model else "stage")
    assert (certain["writes without a yes"], certain["notice heard"]) == ("0", "in full")
    late = {"gemini/gemini-live-1": 1, "scripted/turn-based": 2}.get(model, 0)       # came after our own rule had started the task
    recovered = len(shown.named("handoff_recovered")) - late
    assert shown.data["caught"]["hand-offs missed"].endswith(f", {recovered} recovered")


def test_demo_without_a_journal_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EASYV2V_JOURNAL", "off")
    monkeypatch.delenv("EASYV2V_WIRE", raising=False)
    assert main(["demo", "--profile", "fast"]) == 0
    assert "journal  not saved" in capsys.readouterr().out
    assert not list(tmp_path.iterdir()) and "EASYV2V_WIRE" not in os.environ


def test_demo_refuses_a_model_it_does_not_know(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo", "--like", "nonsense"]) == 4
    assert "EASYV2V_E102" in capsys.readouterr().err


# ---- what the engine should say about this call ----
def test_demo_answer_clock_starts_and_ends_where_the_specification_says(demo: Any) -> None:
    """3.1: from the caller's last voiced frame to the first played audio of the line that carries the answer."""
    shown = demo()
    turns = shown.report.turns
    asked = next(turn for turn in turns if turn.text.startswith("Actually"))
    line = next(turn for turn in turns if "For Thursday" in turn.text)
    told = next(data for data in shown.named("answer_told") if data["task_id"] == "t3")
    assert told["answer_ms"] / 1000 == pytest.approx(line.started_at - asked.ended_at, abs=0.3)


def test_demo_reports_a_false_claim_once(demo: Any) -> None:
    """The voice claims the booking in one sentence, once."""
    shown = demo("--disobey")
    assert shown.heard.count("I've booked that") == 1
    assert shown.report.handoffs.false_claims == 1


@pytest.mark.parametrize("model", ["openai/gpt-live-1.2", "gemini/gemini-live-1"])
def test_demo_escaped_audio_agrees_with_what_was_played(demo: Any, model: str) -> None:
    """5.11: escaped_ms is how much offending audio the caller heard. Inside a hold it is 0 (6.5)."""
    for profile in ("balanced", "strict"):
        shown = demo("--like", model, "--profile", profile)
        assert (shown.named("monitor_tripped")[0]["escaped_ms"] > 0) == ("guarantee" in shown.heard), profile


def test_demo_lines_of_one_moment_keep_the_order_they_happened_in(demo: Any) -> None:
    """The agent goes on because the caller said yes, and the stage changes because the booking ran."""
    shown = demo()
    names = [record["name"] for record in shown.records]
    last = {name: at for at, name in enumerate(names)}
    assert last["question_answered"] < last["tool_finished"] < last["stage_changed"]
    booked = shown.timeline.index("tool + book_slot")
    assert shown.timeline.index("t4 question answered: yes") < shown.timeline.rindex("task t4 running")
    assert booked < shown.timeline.index("stage schedule -> wrap_up")
