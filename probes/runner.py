"""Runs live probes: asks before it spends, keeps the journals, and prints what was measured beside what is shipped."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

from easyv2v._clock import now, wall
from easyv2v.app import VoiceApp
from easyv2v.cli.doctor import _shown
from easyv2v.errors import EasyV2VError, error
from easyv2v.models.capabilities import Behaviour, ModelRow
from easyv2v.models.gemini_bidi import GeminiLive
from easyv2v.models.gemini_li import GeminiDuplex
from easyv2v.models.gpt_live import GPTLive
from easyv2v.models.table import model_row, resolve_model, voice_model
from easyv2v.profiles import Limits
from easyv2v.session.session import Session
from easyv2v.testing import vox
from easyv2v.testing.loop import VirtualTimeLoop
from easyv2v.text import did_you_mean
from easyv2v.transports.memory import PCM24, MemoryTransport
from probes.api import Probe, ProbeResult
from probes.arms import ENOUGH, least
from probes.speech import IDLE_CLOSE_S, READER, CallerSpeech, loud

CACHE = Path(__file__).parent / ".cache"
MODELS = {"openai": "openai/gpt-live-1.2", "gemini": "gemini/gemini-live-1"}      # what a probe talks to unless it says otherwise
_FAKES = {"openai-live": (GPTLive, "gpt_live_server", "GPTLiveServer"),
          "gemini-bidi": (GeminiLive, "gemini_bidi_server", "FakeBidiServer"),
          "gemini-duplex": (GeminiDuplex, "gemini_li_server", "FakeLiveInteractionsServer")}


class RunContext:
    """Implements ProbeContext: builds each session, counts it, and keeps its journal."""
    def __init__(self, model: str, *, dry_run: bool, limit: int | None = None, folder: Path = CACHE,
                 say: Callable[[str], None] = print) -> None:
        self.dry_run, self.limit, self.sessions, self.measured_model = dry_run, limit, 0, ""      # limit: --sessions
        self._model, self._folder, self._say = model, folder, say
        self._lines: dict[Session, MemoryTransport] = {}
        self._connectors: list[Any] = []
        self._speech = CallerSpeech(folder / "speech", model, self._reader)

    async def session(self, **session_options: Any) -> Session:
        """Not started. `transport=` and `model=` are the probe's own, where it gives them."""
        if self.limit is not None and self.sessions >= self.limit:
            raise error("E501", message=f"--sessions {self.limit} is used up", fix="allow more sessions")
        self.sessions += 1
        line = session_options.setdefault("transport", MemoryTransport())
        model = session_options.pop("model", None) or self._model
        journal = False if self.dry_run else self._folder / "journals" / f"{wall():.3f}-{self.sessions:03}.jsonl"
        session = Session(model=self._fake(model) if self.dry_run else model, journal=journal, **session_options)
        self._lines[session] = line
        self.measured_model = self.measured_model or f"{session.row.capabilities.provider}/{session.row.capabilities.model}"
        return session

    async def caller_audio(self, text: str) -> bytes:
        return vox.encode(text, PCM24) if self.dry_run else await self._speech.line(text)

    def spoken_within(self, session: Session, seconds: float) -> bool:
        """Whether the caller heard speech in the last `seconds`: energy in the audio that was played."""
        line = self._lines[session]
        since, size = now() - seconds, line.output_format.bytes_for(1_000)       # bytes per second
        return any(run.at + at / size >= since for run, pcm, _ in line.played_runs() for at in loud(pcm, line.output_format))

    def log(self, line: str) -> None:
        self._say(f"  {line}")

    async def aclose(self) -> None:
        await self._speech.aclose()
        for connector in self._connectors:
            await connector.aclose()

    def _reader(self, line: MemoryTransport) -> Session:
        return Session(model=self._model, transport=line, instructions=READER, limits=Limits(idle_close_s=IDLE_CLOSE_S), journal=False)

    def _fake(self, model: Any) -> Any:
        """The real adapter of this model, over the fake server of its provider."""
        descriptor = voice_model(model)
        build, module, server = _FAKES[descriptor.row().capabilities.prompt_family]
        try:
            fakes, sockets = (importlib.import_module(f"tests.fakes.{name}") for name in (module, "memory_socket"))
        except ImportError as missing:
            raise error("E501", message=f"a dry run needs the fake servers in tests/ ({missing})",
                        fix="run it in the root of a checkout of the repository") from missing
        connector = sockets.MemoryConnector(getattr(fakes, server)().serve)
        self._connectors.append(connector)
        return build(resolve_model(descriptor.name)[1], api_key="dry-run", connector=connector)


# ---- the command ---------------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None, *, ask: Callable[[str], str] = input, say: Callable[[str], None] = print,
         make_context: Callable[..., Any] = RunContext) -> int:
    args = _parser().parse_args(argv)
    try:
        return _main(args, ask, say, make_context)
    except EasyV2VError as problem:
        print(problem, file=sys.stderr)
        return {"EASYV2V_E501": 2, "EASYV2V_E201": 3}.get(problem.code, 1)
    except KeyboardInterrupt:
        return 130


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m probes", allow_abbrev=False,
                                     description="Live probes: they measure a provisional default with your own key, and cost money.")
    parser.add_argument("provider", choices=list(MODELS))
    parser.add_argument("probe", nargs="*", help="for example B, or 2 for gem-2. None: list them")
    parser.add_argument("--sessions", type=_positive, metavar="N", help="at most N sessions per probe")
    parser.add_argument("--max-usd", type=float, default=3.0, metavar="USD", help="refuse to start above this estimate (default 3)")
    parser.add_argument("--dry-run", action="store_true", help="against the fake server of the provider: no key, no cost, no evidence")
    parser.add_argument("--write", type=Path, metavar="ROW.json", help="save the changes for Session(behaviour=...)")
    parser.add_argument("--yes", action="store_true", help="do not ask")
    return parser


def _positive(text: str) -> int:
    if (number := int(text)) < 1:
        raise argparse.ArgumentTypeError("at least 1")
    return number


def _main(args: argparse.Namespace, ask: Callable[[str], str], say: Callable[[str], None], make_context: Callable[..., Any]) -> int:
    known = load(args.provider)
    if not args.probe:
        for probe in known.values():
            say(f"{probe.id:<10}{probe.sessions:>4} sessions  about {probe.est_usd:>5.2f} USD  {probe.question}")
        return 0
    chosen = [pick(known, args.provider, name) for name in dict.fromkeys(args.probe)]
    model, counts = MODELS[args.provider], [min(probe.sessions, args.sessions or probe.sessions) for probe in chosen]
    if not args.dry_run:
        for issue in VoiceApp("probe", model=model).check():
            if issue.blocking:                                       # a missing key, before anybody is asked to pay
                raise EasyV2VError(issue.code, issue.message, issue.fix)
        if not _agreed(chosen, counts, args, ask, say):
            return 0
    results: list[tuple[ProbeResult, str]] = []
    stopped: BaseException | None = None
    for probe in chosen:
        try:
            results.append(_run(probe, make_context(model, dry_run=args.dry_run, limit=args.sessions, say=say), args.dry_run, say))
        except (EasyV2VError, KeyboardInterrupt) as problem:         # what the probes before it measured was paid for
            say(f"\n{probe.id} did not finish, and the probes after it were not run.")
            stopped = problem
            break
    if results:
        say("\nA dry run tries the probe, not the voice: its numbers are those of a fake server." if args.dry_run else "")
        table(results, model, say)
        if args.write:
            write(args.write, results, model, say)
    if stopped is not None:
        raise stopped
    return 0


def _agreed(chosen: Sequence[Probe], counts: Sequence[int], args: argparse.Namespace, ask: Callable[[str], str],
            say: Callable[[str], None]) -> bool:
    """Prints the estimate; raises when it is above --max-usd, and asks otherwise."""
    total = 0.0
    for probe, count in zip(chosen, counts, strict=True):
        cost = probe.est_usd * count / probe.sessions
        total += cost
        say(f"{probe.id}  {probe.question}\n" + "\n".join(f"    {arm}" for arm in probe.arms))
        say(f"    {count} of {probe.sessions} sessions, about {cost:.2f} USD")
        needed = least([int(arm[1]) for arm in map(re.compile(r": (\d+) sessions").search, probe.arms) if arm])
        if count < needed:
            say(f"    Too few: every arm gets the same share, and one with fewer than {ENOUGH} sessions gives no verdict. "
                f"Pass --sessions {needed} at least, or expect \"inconclusive\"")
    say(f"Estimate: {total:.2f} USD, plus one short session the first time, to have the caller's lines read. "
        "It is an estimate: your provider's bill decides.")
    if total > args.max_usd:
        raise error("E501", message=f"the estimate is above --max-usd {args.max_usd:g}",
                    fix=f"pass fewer --sessions, or --max-usd {total:.2f}")
    if args.yes:
        return True
    try:
        answer = ask("Connect and spend this? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() in ("y", "yes"):
        return True
    say("Nothing was run.")
    return False


def _run(probe: Probe, context: Any, dry_run: bool, say: Callable[[str], None]) -> tuple[ProbeResult, str]:
    """The result, and the name of the model that was measured."""
    say(f"\n{probe.id}  {'dry run, ' if dry_run else ''}{probe.question}")

    async def work() -> ProbeResult:
        try:
            return await probe.run(context)
        finally:
            await context.aclose()
    with asyncio.Runner(loop_factory=VirtualTimeLoop if dry_run else None) as runner:
        result = runner.run(work())
    for note, times in Counter(result.notes).items():
        say(f"  note: {note}" + (f" ({times} times)" if times > 1 else ""))
    return result, context.measured_model


def load(provider: str) -> dict[str, Probe]:
    module = importlib.import_module(f"probes.{provider}")
    return {probe.id: probe for probe in module.PROBES}


def pick(known: Mapping[str, Probe], provider: str, name: str) -> Probe:
    """ "B", "openai:B", "2" or "gem-2"."""
    by_name = {id.lower(): probe for id, probe in known.items()}
    for written in (name, f"{provider}:{name}", f"{provider[:3]}-{name}"):
        if written.lower() in by_name:
            return by_name[written.lower()]
    near = did_you_mean(name, known)
    raise error("E501", message=f"there is no probe {name!r}", fix=f"use {near}" if near else f"use one of {', '.join(known)}")


# ---- what was found ------------------------------------------------------------------------------------------

def interval(hits: int, of: int) -> str:
    low, high = bounds(hits, of)
    return f"{hits}/{of} (95%: {low:.0%} to {high:.0%})"


def bounds(hits: int, of: int) -> tuple[float, float]:
    """The exact (Clopper-Pearson) 95% interval of a rate. Where one end is certain (0 of n, n of n) the other end is the
    one-sided bound, so 20 of 20 still allows a true failure rate of about 14%."""
    level = 0.05 if hits in (0, of) else 0.025
    low = 0.0 if hits == 0 else _rate_where(lambda rate: _at_least(hits, of, rate), level)
    high = 1.0 if hits == of else 1.0 - _rate_where(lambda rate: _at_least(of - hits, of, rate), level)
    return low, high


def _at_least(hits: int, of: int, rate: float) -> float:
    """The chance of `hits` or more in `of` tries."""
    if not 0.0 < rate < 1.0:
        return float(rate >= 1.0 or hits == 0)
    return min(1.0, sum(math.exp(math.lgamma(of + 1) - math.lgamma(k + 1) - math.lgamma(of - k + 1) + k * math.log(rate)
                                 + (of - k) * math.log1p(-rate)) for k in range(hits, of + 1)))


def _rate_where(chance: Callable[[float], float], level: float) -> float:
    """The rate at which a chance that grows with the rate reaches `level`."""
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if chance(middle) < level else (low, middle)
    return (low + high) / 2


def with_intervals(text: str) -> str:
    """Every count "19/20" in a text gets its interval, unless it has one."""
    return re.sub(r"\b(\d+)/(\d+)\b(?! \(95%)", lambda count: interval(int(count[1]), int(count[2])) if (
        0 < int(count[2]) >= int(count[1])) else count[0], text)


def _row(name: str) -> ModelRow:
    return model_row(*resolve_model(name))


def table(results: Sequence[tuple[ProbeResult, str]], model: str, say: Callable[[str], None]) -> None:
    """The measured value next to the shipped one. A long measurement gets a line of its own."""
    rows = [("key", "shipped", "measured", "verdict")]
    for result, measured_model in results:
        behaviour = _row(measured_model or model).behaviour
        for key, measured in result.measured.items():
            setting = getattr(behaviour, key, None)                  # a probe may also settle a route that is no key
            shipped = "-" if setting is None else f"{_shown(setting.value)} ({setting.grade})"
            rows.append((key, shipped, with_intervals(measured), result.verdict.get(key, "inconclusive")))
    widths = [max(len(row[at]) for row in rows) for at in (0, 1)]
    for key, shipped, measured, verdict in rows:
        start = f"{key:<{widths[0]}}  {shipped:<{widths[1]}}  "
        say(f"{start}{measured}  {verdict}" if len(measured) <= 40 else f"{start}{verdict}\n    {measured}")


def write(path: Path, results: Sequence[tuple[ProbeResult, str]], model: str, say: Callable[[str], None]) -> None:
    """The keys whose verdict is a value. A shipped default is never edited."""
    models = list(dict.fromkeys(measured_model or model for _, measured_model in results))
    if len(models) > 1:
        say(f"Not written: these probes measured {' and '.join(models)}. Run the probes of one model at a time with --write.")
        return
    found: dict[str, Any] = {}
    torn: set[str] = set()
    for result, _ in results:
        for key, verdict in result.verdict.items():
            if not verdict.startswith("change to "):
                continue
            try:
                value = override(key, verdict.removeprefix("change to "), _row(models[0]))
            except ValueError:
                say(f"not written: {key}, {verdict}. This needs a decision of yours")
                continue
            if found.setdefault(key, value) != value:
                torn.add(key)
    for key in torn:
        say(f"not written: {key}. Two probes ask for different values")
        del found[key]
    if not found:
        say(f"No verdict changes a value, so {path} was not written.")
        return
    path.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    say(f"Wrote {', '.join(found)} to {path}: Session(behaviour=json.loads(Path({str(path)!r}).read_text()))")


def override(key: str, text: str, row: ModelRow) -> Any:
    """The value of a behaviour key from the words of a verdict. ValueError when they are no value of that key."""
    hints = get_type_hints(Behaviour)
    if key not in hints:
        raise ValueError(key)
    (kind,) = get_args(hints[key])
    shipped = getattr(row.behaviour, key).value
    if isinstance(shipped, Mapping):                                 # measured at normal patience
        number = float(text)
        return {**shipped, "normal": int(number) if number.is_integer() else number}
    choices = [choice for part in (kind, *get_args(kind)) if get_origin(part) is Literal for choice in get_args(part)]
    if choices:
        if text not in choices:
            raise ValueError(text)
        return text
    if kind is bool:
        return {"true": True, "false": False}[text] if text in ("true", "false") else _no(text)
    kinds = get_args(kind) or (kind,)
    if float in kinds:
        return float(text)
    if int in kinds:
        return int(text)
    return text if str in kinds and " " not in text else _no(text)


def _no(text: str) -> Any:
    raise ValueError(text)
