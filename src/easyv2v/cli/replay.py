"""`easyv2v replay`: a timeline, a steer report and a task ledger from a journal."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from easyv2v.cli.main import Output
from easyv2v.errors import error
from easyv2v.journal.metrics import render_timeline, report_from
from easyv2v.journal.writer import SCHEMA, read_journal

if TYPE_CHECKING:
    import argparse

    from easyv2v.journal.metrics import SessionReport, Stat

Records = Sequence[Mapping[str, Any]]


def run(args: argparse.Namespace) -> Output:
    """Without a flag everything but the wire. It reads the records and nothing else: no app, no tool, no socket."""
    records = list(read_journal(args.file))
    schema = max((record["v"] for record in records if isinstance(record["v"], int)), default=SCHEMA)
    width = 110 if args.json else max(shutil.get_terminal_size((110, 24)).columns, 80)
    notes = []
    if schema > SCHEMA:
        notes.append(f"written by a newer easyv2v (schema {schema}, this one reads {SCHEMA}): what it does not know is left out")
    if not any(record["name"] == "session_ended" for record in records):
        notes.append("the journal has no end: the call still runs, or its process died")
    try:
        parts, data = _wire(records, width) if args.wire else _views(records, args, width)
    except (AttributeError, KeyError, TypeError, ValueError) as problem:       # records with other fields than ours
        newer = {"fix": "upgrade easyv2v to the version that wrote this file"} if schema > SCHEMA else {}
        raise error("E601", message=f"{args.file} has a record that cannot be read ({type(problem).__name__}: {problem})",
                    **newer) from problem
    head = {"file": str(args.file), "schema": schema, "seconds": records[-1]["t"], "notes": notes}
    return Output("\n\n".join([*(f"note: {note}" for note in notes), *parts]), {**head, **data})


def _views(records: Records, args: argparse.Namespace, width: int) -> tuple[list[str], dict[str, Any]]:
    report, everything = report_from(records), not (args.steer or args.tasks)
    parts: list[str] = []
    data: dict[str, Any] = {}
    if everything:
        timeline = render_timeline(records, width=width)
        parts += [timeline, _latency(report)]
        data = {**asdict(report), "timeline": timeline.split("\n")}
    if everything or args.steer:
        parts.append(_steer(records, report, width))
        data |= {"steers": dict(report.steers), "receipts": [asdict(receipt) for receipt in report.receipts],
                 "steer_latency": {verb: asdict(stat) for verb, stat in report.latency.steer.items()}}
    if everything or args.tasks:
        parts.append(_tasks(records, report, width))
        data |= {"tasks": [asdict(task) for task in report.tasks], "handoffs": asdict(report.handoffs)}
    return parts, data


# ---- the four views ----
def _latency(report: SessionReport) -> str:
    latency = report.latency
    rows = [_stat(name, stat) for name, stat in (
        ("first word", latency.first_word), ("answer", latency.answer), ("answer done", latency.answer_done),
        ("stop", latency.stop), ("added by steering", latency.added_hold), ("reserve", latency.reserve))]
    return "\n".join([
        _table(["latency", "count", "missing", "p50", "p95", "max"], rows),
        f"  cut-ins {latency.cut_ins}, longest silence {latency.longest_silence_s:.1f} s "
        f"(unexplained {latency.longest_unexplained_silence_s:.1f} s), "
        f"played without a check {latency.released_unchecked_ms:,} ms"])


def _steer(records: Records, report: SessionReport, width: int) -> str:
    if not report.receipts:
        return "  steering: no directives"
    issued: dict[str, float] = {}
    for record in records:
        if record["name"] in ("directive_issued", "directive_state"):
            issued.setdefault(record["data"]["record"]["id"], record["t"])
    rows = [[f"{issued[item.id]:04.1f}", item.id, item.verb, item.state + (", forced" if item.forced else ""), item.strength,
             _ms(item.held_ms), _ms(item.steer_latency_ms)] for item in report.receipts]
    heading, *lines = _table(["time", "id", "steering", "state", "strength", "held", "effect"], rows).split("\n")
    for line, item in zip(lines, report.receipts, strict=True):
        heading += f"\n{line}"
        for name, text in (("text", item.text), ("why", item.why)):
            heading += "\n" + _cut(f"        {name:<5} {text}", width) if text else ""
    return "\n".join([
        heading, "",
        _table(["proven effect", "count", "missing", "p50", "p95", "max"],
               [_stat(verb, stat) for verb, stat in report.latency.steer.items()]),
        "  " + ", ".join(f"{count} {state}" for state, count in report.steers.items())])


def _tasks(records: Records, report: SessionReport, width: int) -> str:
    count = report.handoffs
    lines = [f"  tasks: {len(report.tasks)}, {count.delegated} of {count.caller_turns} turns handed over, {count.recovered} "
             f"missed and recovered, {count.unheard} unheard, {count.superseded} superseded"]
    began: dict[str, float] = {}
    for record in records:
        if record["name"] == "task_changed":
            began.setdefault(record["data"]["task"]["id"], record["t"])
    for task in report.tasks:
        parent = f", follows {task.parent}" if task.parent else ""
        lines += ["", _cut(f"  {began[task.id]:04.1f}  {task.id} rev {task.revision}  {task.status}, told: {task.told} "
                           f"(offers {task.offers}), from {task.origin}{parent}", width),
                  _cut(f"        request  {task.request}", width)]
        lines += [_cut(f"        {action.effect:<8} {action.tool}({_json(action.arguments)}) {action.status} "
                       f"(rev {action.revision})" + (f": {_json(action.result)}" if action.result is not None else ""), width)
                  for action in task.actions]
        lines += [_cut(f"        {name:<8} {text}", width) for name, text in (("asking", task.asking), ("answer", task.answer)) if text]
    return "\n".join(lines)


def _wire(records: Records, width: int) -> tuple[list[str], dict[str, Any]]:
    wire = [record for record in records if record["name"] in ("wire_out", "wire_in")]
    if not wire:
        return ["  no wire records: they are written only when EASYV2V_WIRE=1 is set during the call"], {"wire": []}
    lines = [_cut(f"  {record['t']:07.3f}  {'->' if record['name'] == 'wire_out' else '<-'} {record['data'].get('conn', record['conn'])}  "
                  f"{record['data'].get('type')}  "
                  f"{_json({key: value for key, value in record['data'].items() if key not in ('type', 'conn')})}", width)
             for record in wire]
    return ["\n".join(["  time     to/from the provider, connection, message", *lines])], {"wire": wire}


# ---- text ----
def _stat(name: str, stat: Stat) -> list[str]:
    low = f" ({stat.low_confidence} of low confidence)" if stat.low_confidence else ""
    return [name, str(stat.count), str(stat.missing), _ms(stat.p50_ms), _ms(stat.p95_ms), _ms(stat.max_ms) + low]


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:,.0f} ms"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _cut(line: str, width: int) -> str:
    """One line of at most `width`. --json has the whole text."""
    line = line.replace("\n", " ").replace("\r", " ")
    return line if len(line) <= width else line[:width - 3] + "..."


def _table(heading: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    sizes = [max(map(len, column)) for column in zip(heading, *rows, strict=True)]
    return "\n".join(("  " + "  ".join(cell.ljust(size) for cell, size in zip(row, sizes, strict=True))).rstrip()
                     for row in (heading, *rows))
