"""The journal file: never in the way of a call, honest about what is missing, readable afterwards."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from easyv2v.errors import EasyV2VError
from easyv2v.events import CallerStopped, DirectiveIssued
from easyv2v.journal import writer
from easyv2v.journal.metrics import report_from
from easyv2v.journal.writer import Journal, read_journal
from easyv2v.steering.receipts import ReceiptRecord, ReceiptState
from tests.support.build import make_action, make_task


class Clock:
    now = 50.0

    def __call__(self) -> float:
        return self.now


async def test_journal_never_blocks_the_loop_and_degrades(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release, writers = threading.Event(), set()
    real = json.dumps

    def slow(*args: Any, **kwargs: Any) -> str:
        writers.add(threading.current_thread())
        release.wait(5)
        return real(*args, **kwargs)

    # a disk that hangs: every write returns at once, and all I/O happens on one other thread
    monkeypatch.setattr(json, "dumps", slow)
    monkeypatch.setattr(writer, "_QUEUE", 100)
    journal = Journal(tmp_path / "slow.jsonl", session_id="s1", wire=True)
    lag = 0.0
    with pytest.warns(UserWarning, match="incomplete") as warned:
        for index in range(500):
            before = asyncio.get_running_loop().time()
            assert journal.write("wire_in", {"type": "x", "n": index}) == index + 2          # the header is line 1
            lag = max(lag, asyncio.get_running_loop().time() - before)
    assert lag < 0.5 and len(warned) == 1
    assert journal.degraded                                # the queue ran over: from there on in memory only
    assert [record["seq"] for record in journal.records()] == list(range(1, 502))             # nothing is missing there
    release.set()
    await asyncio.to_thread(journal.close)
    assert len(writers) == 1 and threading.current_thread() not in writers
    saved = list(read_journal(tmp_path / "slow.jsonl"))
    assert 0 < len(saved) < 501 and [record["seq"] for record in saved] == list(range(1, len(saved) + 1))
    monkeypatch.undo()

    # a disk that fails: the same, and the call never sees an exception
    (tmp_path / "file").write_text("")
    broken = Journal(tmp_path / "file" / "x.jsonl", session_id="s1", wire=True)
    with pytest.warns(UserWarning, match="incomplete") as warned:
        broken.write("header", {})
        for _ in range(100):
            await asyncio.sleep(0.01)
            broken.write("problem", {"code": "x"})
            if broken.degraded:
                break
        broken.write("problem", {"code": "y"})
        broken.close()
    assert broken.degraded and len(warned) == 1
    assert [record["name"] for record in broken.records()][-1] == "problem"


def test_close_gives_up_on_a_dead_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()
    monkeypatch.setattr(json, "dumps", lambda *_, **__: release.wait(10) and "{}")
    monkeypatch.setattr(writer, "_FLUSH_S", 0.05)
    journal = Journal(tmp_path / "dead.jsonl", session_id="s1", wire=False)
    journal.write("header", {})
    before = time.perf_counter()
    with pytest.warns(UserWarning, match="incomplete"):
        journal.close()
    assert time.perf_counter() - before < 2.0 and journal.degraded
    release.set()


def test_journal_header_and_redaction(tmp_path: Path) -> None:
    path, clock = tmp_path / "deep" / "s1.jsonl", Clock()
    journal = Journal(path, session_id="s1", wire=True)
    journal.clock = clock
    assert journal.write("header", {"model": {"name": "openai/gpt-live-1.2", "digest": "abc"}, "prompt": "live/1"}) == 1
    clock.now += 1.25
    journal.write("wire_out", {
        "type": "session.start", "headers": {"X-Any": "secret-1"}, "Authorization": "Bearer secret-2", "api_key": "secret-3",
        "url": "wss://host/path?key=secret-4&alt=1", "note": "sent with Bearer secret-5", "max_tokens": 5,
        "nested": [{"x-goog-api-key": "secret-6", "client_secret": {"value": "secret-7"}}], "audio": b"\0" * 960})
    journal.write("tool_requested", {"arguments": {"name": "Dana", "password": "secret-8"}})
    journal.close()
    text = path.read_text()
    assert "secret-" not in text
    assert "secret-" not in json.dumps(list(journal.records()))
    header, wire, tool = read_journal(path)
    assert header["name"] == "header" and header["seq"] == 1 and header["t"] == 0.0
    assert header["data"]["session_id"] == "s1" and header["data"]["path"] == str(path) and header["data"]["easyv2v"]
    assert "personal data" in header["data"]["notice"]
    assert header["data"]["model"] == {"name": "openai/gpt-live-1.2", "digest": "abc"}
    assert header["wall"].endswith("Z") and wire["t"] == 1.25
    assert wire["data"]["audio"] == {"bytes": 960} and wire["data"]["max_tokens"] == 5
    assert "alt=1" in wire["data"]["url"]
    assert tool["data"]["arguments"]["name"] == "Dana"     # tool arguments are kept
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_a_header_is_written_even_if_the_session_did_not() -> None:
    journal = Journal(None, session_id="s1", wire=False)
    assert journal.write("caller_started", {}) == 2
    assert [record["name"] for record in journal.records()] == ["header", "caller_started"]


def test_wire_records_only_when_asked() -> None:
    journal = Journal(None, session_id="s1", wire=False)
    journal.write("header", {})
    journal.write("wire_out", {"type": "x"})
    assert journal.write("caller_started", {}) == 2        # no gap in the sequence
    assert journal.path is None and not journal.degraded


def test_played_words_record(tmp_path: Path) -> None:
    path = tmp_path / "s1.jsonl"
    journal = Journal(path, session_id="s1", wire=False)
    journal.write("header", {})
    words = [{"text": "this", "start_ms": 0, "end_ms": 300}, {"text": "call", "start_ms": 300, "end_ms": 600}]
    journal.write("played_words", {"words": words})
    journal.close()
    in_memory = [record for record in journal.records() if record["name"] == "played_words"]
    saved = [record for record in read_journal(path) if record["name"] == "played_words"]
    assert saved == in_memory and len(saved) == 1
    assert saved[0]["data"]["words"] == words


def test_events_are_written_from_their_fields_and_equal_after_reading(tmp_path: Path) -> None:
    path = tmp_path / "s1.jsonl"
    journal = Journal(path, session_id="s1", wire=False)
    journal.fences = lambda: {"conn": 2, "seg": 7, "stage_rev": 1, "caller_rev": 4, "task": "t3.2"}
    record = ReceiptRecord("r9", "tell", "The 3 pm slot", ReceiptState.OBSERVED, held_ms=1410.5)
    for event in (DirectiveIssued(record=record), CallerStopped(last_voiced_at=None)):
        journal.write("event", {name: getattr(event, name) for name in type(event).__dataclass_fields__}, cause="r9")
    odd: Any = {1: float("nan"), "set": {"b", "a"}, "object": object, "deep": (1, (2, 3))}
    journal.write("odd", odd)
    journal.close()
    assert list(read_journal(path)) == list(journal.records())
    first = list(journal.records())[1]
    assert first["data"]["record"]["state"] == "observed" and first["data"]["record"]["held_ms"] == 1410.5
    assert (first["conn"], first["seg"], first["stage_rev"], first["caller_rev"], first["task"]) == (2, 7, 1, 4, "t3.2")
    assert list(journal.records())[-1]["data"]["1"] is None


def test_wall_time_is_on_about_one_record_a_second() -> None:
    clock = Clock()
    journal = Journal(None, session_id="s1", wire=False)
    journal.clock = clock
    for _ in range(30):
        journal.write("floor", {})
        clock.now += 0.1
    assert sum(record["wall"] is not None for record in journal.records()) == 3


def test_reader_accepts_a_torn_end_and_refuses_other_files(tmp_path: Path) -> None:
    path = tmp_path / "s1.jsonl"
    journal = Journal(path, session_id="s1", wire=False)
    journal.write("caller_started", {})
    journal.close()
    whole = path.read_text()
    path.write_text(whole + '{"v":1,"seq":3,"t":0.2,"na')
    assert [record["name"] for record in read_journal(path)] == ["header", "caller_started"]
    path.write_text(whole.replace('{"v":1,', '{"v":2,"new_key":true,', 1))
    assert "new_key" not in next(iter(read_journal(path)))
    for text in ("", "hello\n", '{"a": 1}\n', '{"torn\n' + whole):
        path.write_text(text)
        with pytest.raises(EasyV2VError) as caught:
            read_journal(path)
        assert caught.value.code == "EASYV2V_E601"
    with pytest.raises(EasyV2VError):
        read_journal(tmp_path / "missing.jsonl")


class Array:
    """Like a numpy array or a data frame: it has no truth value."""
    def __bool__(self) -> bool:
        raise ValueError("the truth value of an array is ambiguous")

    def __str__(self) -> str:
        return "[1 2 3]"


class Broken:
    def __str__(self) -> str:
        raise RuntimeError("detached")


def saved(value: Any) -> Any:
    journal = Journal(None, session_id="s1", wire=False)
    journal.write("odd", {"value": value})
    return list(journal.records())[-1]["data"]["value"]


def test_an_odd_value_costs_only_itself() -> None:
    assert saved({"rows": Array(), "token": Array(), "bad": [Broken(), 2], "password": "", "secret": None}) == {
        "rows": "[1 2 3]", "token": "[removed]", "bad": [{"unreadable": "RuntimeError"}, 2], "password": "", "secret": None}
    journal = Journal(None, session_id="s1", wire=False)
    task = make_task("t1", actions=(make_action(result=Array(), arguments={"rows": Array()}), make_action(result=Broken())))
    journal.write("task_changed", {"task": task, "why": "done"})
    journal.write("task_changed", {"task": task, "why": Broken()})
    records = [*journal.records(), {**list(journal.records())[-1], "data": {"unreadable": "ValueError"}}]   # an older file
    [task] = report_from(records).tasks
    assert [action.result for action in task.actions] == ["[1 2 3]", {"unreadable": "RuntimeError"}]


def test_credentials_are_removed_by_key_and_by_form() -> None:
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJkZW1vIn0.c2lnbmF0dXJl"
    for key in ("token", "access_token", "refresh-token", "session_token", "id_token", "bearer_token", "aws_secret_access_key",
                "aws_access_key_id", "secret_key", "client_secret", "passphrase", "pwd", "db_pwd", "password", "user_password",
                "auth", "Authorization", "Proxy-Authorization", "x-api-key", "apiKey", "private_key", "Set-Cookie", "headers",
                "credentials", "resumeToken"):
        assert saved({key: "value"}) == {key: "[removed]"}, key
    for key in ("max_tokens", "totalTokenCount", "tokens", "author", "secretary", "key", "authorised", "keyword", "cookies_eaten"):
        assert saved({key: "value"}) == {key: "value"}, key
    for text in ("sk-abcdefghijklmnop1234", "sk_live_abcdefghijklmnop", "rk_test_abcdefghijklmnop", "ghp_" + "a1" * 18,
                 "github_pat_" + "a1" * 18, "xoxb-1234567890-abcdefghij", "AKIAIOSFODNN7EXAMPLE", "AIza" + "b2" * 16, jwt,
                 "Basic dXNlcjpwYXNzd29yZDE="):
        assert saved(f"refused: {text} (401)") == "refused: [removed] (401)", text
    for text, left in (
            ("Authorization: Basic abcd", "Authorization: Basic [removed]"), ("Authorization: abcd", "Authorization: [removed]"),
            ("sent with Bearer abcd.", "sent with Bearer [removed]"),
            ("cannot reach postgres://app:hunter2@db/x", "cannot reach postgres://app:[removed]@db/x"),
            ("redis://:hunter2@cache:6379", "redis://:[removed]@cache:6379"),
            ("https://host/v1?apikey=abcd&page=2", "https://host/v1?apikey=[removed]&page=2"),
            ("https://host/v1?key=abcd&page=2", "https://host/v1?key=[removed]&page=2"),
            ("api_key=abcd user=dana", "api_key=[removed] user=dana"), ("PWD = 'abcd'; X=1", "PWD = '[removed]'; X=1"),
            ('{"password": "abcd", "id": 7}', '{"password": "[removed]", "id": 7}'), ("password: abcd", "password: [removed]")):
        assert saved(text) == left, text
    for text in ("I need some basic information about tokens.", "Basic understanding is enough.", "max_tokens=5",
                 "Unexpected token: a comma", "https://host:8080/a@b", "My secretary will call.", "Risk_assessment_of_the_year"):
        assert saved(text) == text


def test_a_large_tool_result_is_cut() -> None:
    def result(value: Any) -> Any:
        journal = Journal(None, session_id="s1", wire=False)
        journal.write("task_changed", {"task": make_task("t1", actions=(make_action(result=value),))})
        return list(journal.records())[-1]["data"]["task"]["actions"][0]["result"]

    class Rows(list[Any]):
        read = 0

        def __iter__(self) -> Any:
            for item in super().__iter__():
                self.read += 1
                yield item

    rows = Rows({"id": n, "text": "x" * 200} for n in range(5_000))
    kept = result(rows)
    assert rows.read < 30 and kept[0] == {"id": 0, "text": "x" * 200} and kept[-1] == "[... 5,000 items]"
    assert len(json.dumps(kept)) < 6_000
    text = result("y" * 1_000_000)
    assert text.startswith("yyy") and text.endswith("y [... 1,000,000 characters]") and len(text) < 4_100
    assert "[... 9,000 items]" in result({f"k{n}": n for n in range(9_000)})
    assert result({("a", 1), ("b", 2)}) == [["a", 1], ["b", 2]]                      # an ordinary result is whole
    assert result({"slot": 9, "at": (1, 2.5), "note": "x" * 3_000, "deep": [[None]]}) == {
        "slot": 9, "at": [1, 2.5], "note": "x" * 3_000, "deep": [[None]]}
    across = "z" * 3_985 + " sk-" + "abcdefghij" * 3                                   # the cut would leave a part of the key
    assert "sk-" not in result(across)


def test_every_session_has_its_own_file(tmp_path: Path) -> None:
    def call(session_id: str, path: Path) -> Journal:
        journal = Journal(path, session_id=session_id, wire=False)
        journal.write("caller_started", {"who": session_id})
        return journal

    one = tmp_path / "calls.jsonl"
    first, second = call("s1", one), call("s2", one)       # at the same time
    first.close()
    second.close()
    third = call("s3", one)                                # and later
    third.close()
    assert [journal.path for journal in (first, second, third)] == [
        one, tmp_path / "calls-s2.jsonl", tmp_path / "calls-s3.jsonl"]
    one.unlink()
    assert call("s5", one).path == one                     # nothing is lost there
    for folder in (tmp_path / "calls", tmp_path):          # a directory, whether or not it exists
        journal = call("s4", folder)
        journal.close()
        assert journal.path == folder / "s4.jsonl"
    for journal, session_id in ((second, "s2"), (third, "s3")):
        assert journal.path is not None
        header, record = read_journal(journal.path)
        assert record["data"] == {"who": session_id} and header["data"]["path"] == str(journal.path)
