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
from easyv2v.journal.writer import Journal, read_journal
from easyv2v.steering.receipts import ReceiptRecord, ReceiptState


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
