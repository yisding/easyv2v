"""The session journal: one append-only JSONL file per session."""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import re
import threading
import warnings
import weakref
from collections.abc import Callable, Iterator, Mapping
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from easyv2v import _clock
from easyv2v.errors import error
from easyv2v.types import ActionRecord

SCHEMA = 1
_QUEUE = 20_000                                  # records that may wait for the disk; more means it cannot keep up
_FLUSH_S = 1.0                                   # close() waits this long for the disk (teardown step 8)
_DEPTH = 12                                      # nesting beyond this is written as text
_NOTICE = "This file holds what was said and what tools were asked to do. It may contain personal data."

_RESULT = 4_000                                  # characters of one tool result that a record keeps
_LONGEST_KEY = 500                               # a credential is not longer than this

# a key is compared without its case, digits and separators. "max_tokens" is a counter; "secretary" is a person
_SECRET_KEY = re.compile(r"^(headers|cookie|setcookie)$|(token|pwd|auth)$"
                         r"|secret(?!ar)|passphrase|password|passwd|credential|authorization|(api|access|private)key")
_SECRET_NAME = r"(?:api[_-]?key|access[_-]?key|private[_-]?key|secret|passphrase|password|passwd|pwd)"
_SECRET_TEXT = re.compile(                       # what comes before the value is kept
    r"(?i)(\bbearer\s+|\bauthorization[\"']?\s*[:=]\s*[\"']?(?:\w+\s+(?=\S))?|[?&]key=|"
    rf"(?:{_SECRET_NAME}|token)[\"']?\s*=\s*[\"']?|token[\"']\s*:\s*[\"']|{_SECRET_NAME}[\"']?\s*:\s*[\"']?)[^\s&\"',;]+")
_PASSWORD_IN_URL = re.compile(r"(://[^\s/:@]*:)[^\s/]+(?=@)")
_KEY_TEXT = re.compile(
    r"\b(?:[spr]k[-_][\w-]{16,}|AIza[\w-]{20,}|gh[pousr]_\w{16,}|github_pat_\w{16,}|xox[a-z]-[\w-]{8,}"
    r"|A[KS]IA[A-Z0-9]{12,}|eyJ[\w-]{8,}\.[\w-]+(?:\.[\w-]*)?|Basic\s+(?=[A-Za-z+/]*[\d=])[\w+/]{8,}=*)")
_REMOVED = "[removed]"


class Journal:
    """write() assigns the sequence number and keeps the record in memory; one thread does all file I/O.

    The session may set two attributes. `clock` is what `t` counts: by default the running loop's time, and without a
    loop the last value is repeated. `fences` is asked at every write for conn, seg, stage_rev, caller_rev and task."""
    path: Path | None
    degraded: bool

    def __init__(self, path: Path | None, *, session_id: str, wire: bool) -> None:
        self.path = None if path is None else _own_file(Path(path), session_id)      # see there what a path means
        self.degraded = False                            # True: records from here on are in memory only
        self.clock: Callable[[], float] = _clock.now
        self.fences: Callable[[], Mapping[str, Any]] | None = None
        self._session_id, self._wire = session_id, wire
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._origin: float | None = None
        self._t = 0.0
        self._wall_at = float("-inf")
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(_QUEUE)
        self._thread: threading.Thread | None = None
        self._why = ""
        self._warned = self._closed = False
        if self.path is not None:
            _in_use[self.path.absolute()] = self

    def write(self, name: str, data: Mapping[str, Any], *, cause: str | None = None) -> int:
        """Add a record and return its sequence number. Never raises, never blocks."""
        with self._lock:
            if name.startswith("wire_") and not self._wire:
                return len(self._records)
            if not self._records and name != "header":
                self._add("header", {}, None)
            seq = self._add(name, data, cause)
        self._warn_once()
        return seq

    def records(self) -> Iterator[Mapping[str, Any]]:
        return iter(tuple(self._records))

    def close(self) -> None:
        """Flush, for at most a second. Later records are kept in memory only."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if self._thread is not None:
            with contextlib.suppress(queue.Full):
                self._queue.put(None, timeout=_FLUSH_S)
            self._thread.join(_FLUSH_S)
            if self._thread.is_alive():
                self._degrade("the disk did not take the last records in time")
        self._warn_once()

    # ---- one record ----
    def _add(self, name: str, data: Mapping[str, Any], cause: str | None) -> int:
        t = self._now()
        plain = _plain(data)
        if name == "header":
            plain = {"easyv2v": _version(), "session_id": self._session_id, "path": str(self.path) if self.path else None,
                     "notice": _NOTICE, "loop_origin": self._origin or 0.0, **plain}
        wall = None
        if t - self._wall_at >= 1.0:
            self._wall_at = t
            wall = datetime.fromtimestamp(_clock.wall(), UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        record = {"v": SCHEMA, "seq": len(self._records) + 1, "t": t, "wall": wall, "name": name, **self._fences(),
                  "cause": cause, "data": plain}
        self._records.append(record)
        self._send(record)
        return len(self._records)

    def _now(self) -> float:
        try:
            now = self.clock()
        except RuntimeError:                             # no loop runs here
            return self._t
        if self._origin is None:
            self._origin = now
        self._t = max(self._t, round(now - self._origin, 3))
        return self._t

    def _fences(self) -> dict[str, Any]:
        found: Mapping[str, Any] = {}
        if self.fences is not None:
            with contextlib.suppress(Exception):
                found = self.fences()
        return {"conn": found.get("conn", 0), "seg": found.get("seg", 0), "stage_rev": found.get("stage_rev", 0),
                "caller_rev": found.get("caller_rev", 0), "task": found.get("task")}

    # ---- the file ----
    def _send(self, record: dict[str, Any]) -> None:
        if self.path is None or self.degraded or self._closed:
            return
        try:
            if self._thread is None:
                self._thread = threading.Thread(target=self._write_file, name="easyv2v-journal", daemon=True)
                self._thread.start()
            self._queue.put_nowait(record)
        except queue.Full:
            self._degrade("the disk is slower than the call")
        except RuntimeError as exc:                      # no thread to be had
            self._degrade(str(exc))

    def _write_file(self) -> None:
        assert self.path is not None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with open(handle, "w", encoding="utf-8", newline="\n") as file:
                self.path.chmod(0o600)                   # it may have existed with a wider mode
                while (record := self._queue.get()) is not None:
                    file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    if self._queue.empty():
                        file.flush()
        except (OSError, ValueError) as exc:
            self._degrade(str(exc))

    def _degrade(self, why: str) -> None:
        if not self.degraded:
            self._why, self.degraded = why, True

    def _warn_once(self) -> None:
        if self.degraded and not self._warned:
            self._warned = True
            with contextlib.suppress(Warning):           # also where warnings are turned into errors
                warnings.warn(f"the journal {self.path} is incomplete, the rest is kept in memory only: {self._why}",
                              UserWarning, stacklevel=3)


_in_use: weakref.WeakValueDictionary[Path, Journal] = weakref.WeakValueDictionary()


def _own_file(path: Path, session_id: str) -> Path:
    """The file of one session. A path is the file, unless it holds another session: then the session id is added to its
    name. For a directory, or a path without a suffix, the file is `<session id>.jsonl` in it."""
    if path.is_dir() or not path.suffix and not path.exists():
        return path / f"{session_id}.jsonl"
    other = _in_use.get(path.absolute())                 # it may not have written anything yet
    try:
        taken = other is not None and not other._closed or path.stat().st_size > 0
    except OSError:                                      # there is no such file yet
        taken = False
    return path.with_name(f"{path.stem}-{session_id}{path.suffix}") if taken else path


def read_journal(path: Path) -> Iterator[Mapping[str, Any]]:
    """The records of a saved journal. Unknown keys are ignored and a torn last line is accepted; otherwise E601."""
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").split("\n")
    except OSError as exc:
        raise error("E601", message=f"{path} cannot be read: {exc.strerror or exc}") from exc
    records: list[Mapping[str, Any]] = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            if number == len(lines) and records:         # the process died while it wrote this
                break
            raise error("E601", message=f"line {number} of {path} is not JSON") from None
        if not (isinstance(record, dict) and isinstance(record.get("name"), str) and isinstance(record.get("seq"), int)
                and isinstance(record.get("t"), int | float) and isinstance(record.get("data"), dict)):
            raise error("E601", message=f"line {number} of {path} is not a journal record")
        records.append({key: record.get(key) for key in _KEYS})
    if not records:
        raise error("E601", message=f"{path} is empty")
    return iter(records)


_KEYS = ("v", "seq", "t", "wall", "name", "conn", "seg", "stage_rev", "caller_rev", "task", "cause", "data")


def _plain(value: Any, depth: int = 0) -> Any:
    """What JSON can hold, without credentials, and equal to itself after a round trip through the file."""
    return _contained(_convert, value, depth)


def _contained(convert: Callable[[Any, Any], Any], value: Any, option: Any) -> Any:
    try:
        return convert(value, option)
    except Exception as exc:                             # an object that breaks when it is looked at costs only itself
        return {"unreadable": type(exc).__name__}


def _convert(value: Any, depth: int) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return _plain(value.value, depth)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        text = _KEY_TEXT.sub(_REMOVED, value.encode("utf-8", "replace").decode())
        return _PASSWORD_IN_URL.sub(rf"\1{_REMOVED}", _SECRET_TEXT.sub(rf"\1{_REMOVED}", text))
    if isinstance(value, bytes | bytearray | memoryview):
        return {"bytes": len(value)}
    if depth >= _DEPTH:
        return _plain(str(value))
    if is_dataclass(value) and not isinstance(value, type):
        shown = _shown(value)
        if isinstance(value, ActionRecord):
            shown["result"] = _contained(_start_of, value.result, [_RESULT])
        value = shown
    if isinstance(value, Mapping):
        return {str(key): _REMOVED if _secret(key) and not _empty(item) else _plain(item, depth + 1)
                for key, item in value.items()}
    if isinstance(value, set | frozenset):
        return sorted((_plain(item, depth + 1) for item in value), key=str)
    if isinstance(value, list | tuple):
        return [_plain(item, depth + 1) for item in value]
    return _plain(str(value))


def _start_of(value: Any, room: list[int], depth: int = 0) -> Any:
    """As much of a tool result as fits. It is converted on the loop that paces the audio, and kept until the call ends."""
    room[0] -= 1
    if value is None or isinstance(value, bool | int | float | bytes | bytearray | memoryview | Enum):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        value = _shown(value)
    if depth >= _DEPTH or not isinstance(value, Mapping | list | tuple | set | frozenset):
        text = str(value)
        kept = max(min(len(text), room[0]), 0)
        room[0] -= kept
        if kept == len(text):
            return text
        redacted = _convert(text[:kept + _LONGEST_KEY], 0)       # a credential may lie across the cut
        return f"{redacted[:kept]} [... {len(text):,} characters]"
    more = f"[... {len(value):,} items]"
    if isinstance(value, Mapping):
        start: dict[Any, Any] = {}
        for key, item in value.items():
            if room[0] <= 0:
                return start | {more: None}
            start[key] = _start_of(item, room, depth + 1)
        return start
    items: list[Any] = []
    for item in value:
        if room[0] <= 0:
            return [*items, more]
        items.append(_start_of(item, room, depth + 1))
    return items if isinstance(value, list | tuple) else sorted(items, key=str)


def _shown(value: Any) -> dict[str, Any]:
    return {field.name: getattr(value, field.name) for field in fields(value) if field.repr}


def _empty(value: object) -> bool:
    """Is there nothing to remove? Asks no object for its truth: an array has none."""
    return value is None or isinstance(value, str | bytes | int | float | list | tuple | Mapping) and not value


def _secret(key: object) -> bool:
    return _SECRET_KEY.search(re.sub(r"[^a-z]", "", str(key).lower())) is not None


def _version() -> str:
    try:
        return version("easyv2v")
    except PackageNotFoundError:
        return "0"
