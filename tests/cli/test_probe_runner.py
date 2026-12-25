"""`python -m probes`: the cost question, the final table, the override file, and the caller's voice. Nothing here is live."""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from easyv2v.audio.formats import AudioFormat
from easyv2v.errors import EasyV2VError, error
from easyv2v.models.capabilities import Behaviour
from easyv2v.models.gemini_bidi import GeminiLive
from easyv2v.models.table import model_row
from easyv2v.profiles import Limits
from easyv2v.session.session import Session
from easyv2v.steering.stages import Stage
from easyv2v.testing import ScriptedVoiceModel, on_start, vox
from easyv2v.testing.loop import VirtualTimeLoop
from easyv2v.transports.memory import PCM24, MemoryTransport
from easyv2v.transports.protocol import CallerAudio
from probes import runner
from probes.api import Probe, ProbeContext, ProbeResult
from probes.arms import least, run_arms, shares
from probes.speech import READER, CallerSpeech, trimmed
from tests.support import FakeProbeContext

LIVE = "openai/gpt-live-1.2"


class FakeContext:
    """What a probe is given in place of a live connection."""
    def __init__(self, model: str, *, dry_run: bool, limit: int | None = None, say: Callable[[str], None] = print) -> None:
        self.model, self.dry_run, self.limit, self.measured_model, self.closed = model, dry_run, limit, model, False
        FakeContext.made.append(self)
    made: list[FakeContext] = []

    async def aclose(self) -> None:
        self.closed = True


def probe(id: str = "openai:B", *, measured: dict[str, str] | None = None, verdict: dict[str, str] | None = None,
          run: Callable[[ProbeContext], Awaitable[ProbeResult]] | None = None, sessions: int = 80, usd: float = 4.0) -> Probe:
    async def ran(ctx: ProbeContext) -> ProbeResult:
        return ProbeResult(measured or {"unprompted_via": "rule 19/20"}, verdict or {"unprompted_via": "keep"}, sessions, ("noted",) * 3)
    return Probe(id, "Which channel is heard?", ("unprompted_via",), ("commentary: 40 sessions", "instruction: 40 sessions"),
                 sessions, usd, run or ran)


class Desk:
    """A person at the terminal: what was printed, what was asked, and one answer."""
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *probes: Probe, answer: str = "y") -> None:
        monkeypatch.setattr(FakeContext, "made", [])
        monkeypatch.setattr(runner, "load", lambda provider: {item.id: item for item in probes})
        self.answer, self.asked, self.lines = answer, list[str](), list[str]()

    def ask(self, question: str) -> str:
        assert FakeContext.made == []                                  # nothing is connected before the answer
        self.asked.append(question)
        return self.answer

    def run(self, *argv: str) -> int:
        self.lines.clear()
        return runner.main(argv, ask=self.ask, say=self.lines.append, make_context=FakeContext)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def test_probe_runner_asks_before_spending_and_prints_measured_next_to_shipped(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    desk = Desk(monkeypatch, probe(measured={"unprompted_via": "commentary 3/20, rule 19/20", "tell_slot": "never"}), answer="no")
    assert desk.run("openai", "B") == 3 and "OPENAI_API_KEY" in capsys.readouterr().err     # no key: no question either
    assert desk.asked == []

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert desk.run("openai", "B", "--max-usd", "2") == 2               # 4 USD for all 80 sessions
    assert "--max-usd" in capsys.readouterr().err and desk.asked == [] and "about 4.00 USD" in desk.text

    assert desk.run("openai", "B", "--sessions", "40", "--max-usd", "3") == 0
    assert "40 of 80 sessions, about 2.00 USD" in desk.text and "Nothing was run." in desk.text
    assert len(desk.asked) == 1 and FakeContext.made == []

    desk.answer = "y"
    assert desk.run("openai", "B", "--sessions", "40", "--max-usd", "3") == 0
    (context,) = FakeContext.made
    assert (context.model, context.dry_run, context.limit, context.closed) == (LIVE, False, 40, True)
    shipped = model_row("openai", "gpt-live-1.2").behaviour.unprompted_via
    head, row, detail = desk.text[desk.text.index("key "):].splitlines()[:3]
    assert head.split() == ["key", "shipped", "measured", "verdict"]
    assert row.split() == ["unprompted_via", str(shipped.value), f"({shipped.grade})", "keep"]
    assert detail.strip() == "commentary 3/20 (95%: 3% to 38%), rule 19/20 (95%: 75% to 100%)"
    assert "note: noted (3 times)" in desk.text


def test_silence_and_a_closed_terminal_mean_no(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    desk = Desk(monkeypatch, probe(usd=1.0), answer="")
    assert desk.run("openai", "B") == 0 and FakeContext.made == []

    def closed(question: str) -> str:
        raise EOFError
    monkeypatch.setattr(desk, "ask", closed)
    assert desk.run("openai", "B") == 0 and FakeContext.made == []
    assert desk.run("openai", "B", "--yes") == 0 and len(FakeContext.made) == 1


def test_a_dry_run_needs_no_key_and_asks_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    loops: list[object] = []

    async def run(ctx: ProbeContext) -> ProbeResult:
        loops.append(asyncio.get_running_loop())
        return ProbeResult({"untrusted_guide": "followed 0/0"}, {"untrusted_guide": "inconclusive"}, 1)
    desk = Desk(monkeypatch, probe(run=run))
    assert desk.run("openai", "openai:B", "--dry-run") == 0
    assert desk.asked == [] and isinstance(loops[0], VirtualTimeLoop) and FakeContext.made[0].dry_run
    assert "untrusted_guide  -" in desk.text and "followed 0/0" in desk.text and "fake server" in desk.text


def test_write_saves_only_values_that_a_session_accepts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    verdict = {"unprompted_via": "change to speech", "reply_grace_s": "change to 0.9", "settle_ms": "change to 410",
               "recover_handoffs": "change to false", "ack_delay_ms": "change to 400", "stage_via": "keep",
               "guide_slot": "change to a slot that also sends in VOICE", "correction_via": "change to sideways",
               "untrusted_guide": "change to fact"}
    desk = Desk(monkeypatch, probe(measured=dict.fromkeys(verdict, "seen"), verdict=verdict))
    path = tmp_path / "row.json"
    assert desk.run("openai", "B", "--dry-run", "--write", str(path)) == 0
    found = json.loads(path.read_text(encoding="utf-8"))
    shipped = model_row("openai", "gpt-live-1.2").behaviour
    assert found == {"unprompted_via": "speech", "reply_grace_s": 0.9, "settle_ms": {**shipped.settle_ms.value, "normal": 410},
                     "recover_handoffs": False, "ack_delay_ms": 400}
    for left_out in ("guide_slot", "correction_via", "untrusted_guide"):
        assert f"not written: {left_out}" in desk.text
    row = Session(model=ScriptedVoiceModel(), transport=MemoryTransport(), behaviour=found, journal=False).row
    assert row.behaviour.reply_grace_s.value == 0.9 and row.behaviour.reply_grace_s.grade == "override"
    assert model_row("openai", "gpt-live-1.2").behaviour == shipped    # the shipped row is what it was

    again = Desk(monkeypatch, probe("openai:B", verdict={"reply_grace_s": "change to 0.9"}, measured={"reply_grace_s": "a"}),
                 probe("openai:H", verdict={"reply_grace_s": "change to 1.4"}, measured={"reply_grace_s": "b"}))
    path.unlink()
    assert again.run("openai", "B", "H", "--dry-run", "--write", str(path)) == 0
    assert "Two probes ask for different values" in again.text and not path.exists()


def test_real_probe_lists_and_names(capsys: pytest.CaptureFixture[str]) -> None:
    assert runner.main(["openai"]) == 0 and runner.main(["gemini"]) == 0
    listed = capsys.readouterr().out
    assert "openai:A" in listed and "openai:Y" in listed and "gem-11" in listed
    gemini, openai = runner.load("gemini"), runner.load("openai")
    assert runner.pick(gemini, "gemini", "2").id == runner.pick(gemini, "gemini", "gem-2").id == "gem-2"
    assert runner.pick(openai, "openai", "b").id == runner.pick(openai, "openai", "openai:B").id == "openai:B"
    with pytest.raises(EasyV2VError, match="E501"):
        runner.pick(openai, "openai", "Z")


EVERY_PROBE = [(provider, id) for provider in runner.MODELS for id in runner.load(provider)]


@pytest.mark.parametrize(("provider", "name"), EVERY_PROBE)
def test_dry_run_of_a_real_probe_talks_to_the_fake_server(provider: str, name: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Every shipped probe, through the real context, the real adapter and the fake server of its provider."""
    assert len(EVERY_PROBE) == 22
    assert runner.main([provider, name, "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "failed" not in printed and "inconclusive" in printed
    head = printed[printed.index("\nkey "):].splitlines()[1]
    assert head.split() == ["key", "shipped", "measured", "verdict"]
    settled = [key for key in runner.load(provider)[name].settles if key in Behaviour.__dataclass_fields__]
    assert all(f"\n{key} " in printed for key in settled)             # each behaviour key of the probe has its row


def test_sessions_limit_ends_a_real_probe_early(capsys: pytest.CaptureFixture[str]) -> None:
    assert runner.main(["openai", "B", "--dry-run", "--sessions", "2"]) == 0      # its dry run has four sessions
    printed = capsys.readouterr().out
    assert "2/2 " in printed and "3/" not in printed.partition("\nkey ")[0] and "failed" not in printed and "\nkey " in printed


def test_a_limit_is_shared_equally_and_a_useless_one_is_named_before_money_is_spent(monkeypatch: pytest.MonkeyPatch) -> None:
    """The documented command: 40 sessions of openai:B are 10 for each arm, which is enough for its verdicts."""
    b, g = runner.load("openai")["openai:B"], runner.load("openai")["openai:G"]
    assert shares([20] * 4, 40) == [10] * 4 and shares([10, 20, 30], 45) == [10, 18, 17] and shares([4, 4], None) == [4, 4]
    assert (least([20] * 4), least([4, 4]), least([10, 30])) == (40, 8, 20)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    desk = Desk(monkeypatch, b, g, answer="no")
    assert desk.run("openai", "B", "--sessions", "40", "--max-usd", "3") == 0 and "Too few" not in desk.text
    assert desk.run("openai", "B", "--sessions", "39") == 0 and "Pass --sessions 40" in desk.text and "Nothing was run." in desk.text
    assert desk.run("openai", "G") == 0 and "Too few" not in desk.text


async def test_an_arm_that_opens_more_sessions_than_planned_keeps_what_was_measured() -> None:
    async def one() -> int:
        nonlocal opened
        opened += 1
        if opened > 2:
            raise error("E501", message="--sessions 2 is used up")
        return opened
    opened = 0
    assert await run_arms(FakeProbeContext(dry_run=False), 0, {"a": (5, one)}) == ({"a": [1, 2]}, 2, [])


def test_what_was_measured_survives_a_probe_that_fails(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def failing(problem: BaseException) -> Callable[[ProbeContext], Awaitable[ProbeResult]]:
        async def run(ctx: ProbeContext) -> ProbeResult:
            raise problem
        return run
    for problem, code in ((error("E303"), 1), (KeyboardInterrupt(), 130)):
        desk = Desk(monkeypatch, probe("openai:B"), probe("openai:C", run=failing(problem)), probe("openai:D"))
        assert desk.run("openai", "B", "C", "D", "--dry-run") == code
        assert "openai:C did not finish" in desk.text and "unprompted_via" in desk.text[desk.text.index("\nkey "):]
        assert [made.closed for made in FakeContext.made] == [True, True]         # D was not started; C was closed
        assert ("E303" in capsys.readouterr().err) is (code == 1)
    desk = Desk(monkeypatch, probe("openai:B", run=failing(error("E303"))))
    assert desk.run("openai", "B", "--dry-run") == 1 and "key " not in desk.text  # nothing was measured: no table


def test_intervals_are_sound_for_every_count() -> None:
    def chance(at_least: int, of: int, rate: float) -> float:          # the definition, in whole numbers
        return sum(math.comb(of, k) * rate ** k * (1 - rate) ** (of - k) for k in range(at_least, of + 1))
    rng = random.Random(3)
    for _ in range(300):
        of = rng.randint(1, 300)
        hits = rng.choice([0, of, rng.randint(0, of)])
        low, high = runner.bounds(hits, of)
        level = 0.05 if hits in (0, of) else 0.025                     # one end is certain: the other is one-sided
        assert 0.0 <= low <= hits / of <= high <= 1.0, (hits, of)
        assert (low == 0.0) if hits == 0 else abs(chance(hits, of, low) - level) < 1e-6, (hits, of)
        assert (high == 1.0) if hits == of else abs(1 - chance(hits + 1, of, high) - level) < 1e-6, (hits, of)
        if 0 < hits < of:
            assert runner.bounds(hits - 1, of)[0] < low and runner.bounds(hits + 1, of)[1] > high
        assert re.fullmatch(rf"{hits}/{of} \(95%: \d+% to \d+%\)", runner.interval(hits, of))
    # the specification's own example: with 20 sessions, 20 of 20 still allows a true failure rate of about 14%
    assert runner.interval(20, 20) == "20/20 (95%: 86% to 100%)" and runner.interval(0, 20) == "0/20 (95%: 0% to 14%)"
    text = "commentary 3/20, rule 19/20; 95th percentile 0.9 (n=1); 0/0 seen; 7/3"
    once = runner.with_intervals(text)
    assert once == ("commentary 3/20 (95%: 3% to 38%), rule 19/20 (95%: 75% to 100%); 95th percentile 0.9 (n=1); 0/0 seen; 7/3")
    assert runner.with_intervals(once) == once                         # a count never gets two intervals


# ---- the context ------------------------------------------------------------------------------------------------

@pytest.mark.virtual_time
async def test_context_counts_sessions_and_hears_energy(tmp_path: Path) -> None:
    context = runner.RunContext(LIVE, dry_run=True, limit=1, folder=tmp_path, say=lambda line: None)
    line = MemoryTransport()
    async with await context.session(transport=line, greeting="Hello there.") as session:
        assert not context.spoken_within(session, 5.0)                 # connected and acked, and nobody has spoken
        for _ in range(150):
            line.feed(_silence())
            await asyncio.sleep(0.02)
        assert context.spoken_within(session, 3.0) and context.measured_model == LIVE
        await asyncio.sleep(3.0)
        assert not context.spoken_within(session, 1.0)
    with pytest.raises(EasyV2VError, match="--sessions 1 is used up"):
        await context.session()
    await context.aclose()
    assert list(tmp_path.iterdir()) == []                              # a dry run keeps no journal and no audio


@pytest.mark.virtual_time
@pytest.mark.parametrize("dry_run", [True, False])
async def test_context_passes_every_option_to_a_session_that_is_not_started(tmp_path: Path, dry_run: bool) -> None:
    context = runner.RunContext(LIVE, dry_run=dry_run, folder=tmp_path)
    line, limits, own = MemoryTransport(), Limits(idle_close_s=7.0), GeminiLive(api_key="test")     # a VoiceModel, not a name

    async def agent(request: str) -> str:
        return "done"
    session = await context.session(model=own, transport=line, limits=limits, agent=agent, behaviour={"vad_prefix_ms": 300},
                                    stages=[Stage("talk", "Be brief.")])
    assert session._transport is line and session._core.shell.limits is limits and session._agent_info is not None
    assert session.row.behaviour.vad_prefix_ms.value == 300 and [stage.name for stage in session._core.shell.stages] == ["talk"]
    assert context.measured_model == own.name == "gemini/gemini-live-1"
    assert (session.journal_path is None) is dry_run and (session._resolved.model is own) is not dry_run
    if dry_run:
        await session.start()                                          # E408 if the context had started it
    await session.stop()
    await context.aclose()


@pytest.mark.virtual_time
async def test_caller_audio_is_pcm16_at_24_khz(tmp_path: Path) -> None:
    text = "Is Friday afternoon free?"
    dry, live = (runner.RunContext(LIVE, dry_run=dry, folder=tmp_path) for dry in (True, False))
    live._speech = CallerSpeech(tmp_path, "a voice", lambda line: Session(
        model=ScriptedVoiceModel(), transport=line, instructions=READER, journal=False))
    for context in (dry, live):
        assert vox.decode(await context.caller_audio(text), AudioFormat("pcm16", 24_000)) == vox.decode(vox.encode(text, PCM24), PCM24)
        await context.aclose()


async def test_live_sessions_keep_their_journals(tmp_path: Path) -> None:
    context = runner.RunContext(LIVE, dry_run=False, folder=tmp_path)
    session = await context.session(model=ScriptedVoiceModel())
    assert session.journal_path is not None and session.journal_path.parent == tmp_path / "journals"


def _silence() -> CallerAudio:
    return CallerAudio(bytes(PCM24.bytes_for(20)))


# ---- the caller's voice -----------------------------------------------------------------------------------------

@pytest.mark.virtual_time
async def test_caller_lines_are_read_once_and_kept(tmp_path: Path) -> None:
    opened: list[Session] = []

    def reader(line: MemoryTransport) -> Session:
        opened.append(Session(model=ScriptedVoiceModel(), transport=line, instructions=READER, journal=False))
        return opened[-1]
    lines = ("Is Friday afternoon free?", "Sorry, make it Thursday.")
    speech = CallerSpeech(tmp_path, "a voice", reader)
    first, second = [await speech.line(text) for text in lines]
    assert speech.read == 2 and len(opened) == 1                       # one session reads them all
    assert vox.decode(first, PCM24) == vox.decode(trimmed(vox.encode(lines[0], PCM24)), PCM24)
    assert vox.decode(second, PCM24) == vox.decode(trimmed(vox.encode(lines[1], PCM24)), PCM24)
    await speech.aclose()
    later = CallerSpeech(tmp_path, "a voice", reader)
    assert await later.line(lines[0]) == first and later.read == 0 and len(opened) == 1
    assert later.path(lines[0]) != CallerSpeech(tmp_path, "another voice", reader).path(lines[0])


@pytest.mark.virtual_time
async def test_a_line_that_is_not_read_word_for_word_is_not_kept(tmp_path: Path) -> None:
    def reader(line: MemoryTransport) -> Session:
        return Session(model=ScriptedVoiceModel([on_start()], obedience=0.0, strict=False), transport=line, journal=False)
    speech = CallerSpeech(tmp_path, "a voice", reader)
    with pytest.raises(EasyV2VError, match="E409"):
        await speech.line("Is Friday afternoon free?")
    await speech.aclose()
    assert list(tmp_path.iterdir()) == []
