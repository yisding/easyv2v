"""The probes gem-1 to gem-11 over the fake servers. This shows that they run and count, and nothing about a real model."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import fields
from typing import Any

import pytest

from easyv2v.errors import EasyV2VError, error
from easyv2v.models.capabilities import Behaviour
from easyv2v.models.gemini_bidi import GeminiLive
from easyv2v.models.gemini_li import GeminiDuplex
from easyv2v.session.session import Session
from easyv2v.testing.script import Reaction, Rule, Trigger
from probes import gemini
from probes.api import Probe
from tests.fakes.gemini_bidi_server import FakeBidiServer, GeminiFake
from tests.fakes.gemini_li_server import FakeLiveInteractionsServer
from tests.fakes.memory_socket import socket_pair
from tests.support import FakeProbeContext

BY_ID = {probe.id: probe for probe in gemini.PROBES}
Fakes = list[GeminiFake]


@pytest.fixture
async def fakes() -> AsyncIterator[Fakes]:
    opened: Fakes = []
    yield opened
    for fake in opened:
        await fake.connector.aclose()


def context(fakes: Fakes, rules: Callable[[Mapping[str, Any]], Sequence[Rule]] = lambda options: (), *, spoken: Sequence[bool] = (),
            dry_run: bool = True) -> FakeProbeContext:
    """Real sessions, each over a fake server of its own."""
    def make_session(*, model: Any, **options: Any) -> Session:
        assert model in (gemini.BIDI, gemini.DUPLEX)
        fake: GeminiFake = FakeBidiServer(rules(options)) if model == gemini.BIDI else FakeLiveInteractionsServer(rules(options))
        fakes.append(fake)
        adapter = (GeminiLive if model == gemini.BIDI else GeminiDuplex)(api_key="test", connector=fake.connector)
        return Session(model=adapter, journal=False, **options)

    return FakeProbeContext(make_session=make_session, spoken=spoken, dry_run=dry_run)


def says(text: str, contains: str = "", kind: Any = "caller") -> Rule:
    return Rule(Trigger(kind, contains), (Reaction("say", text, 100),), repeat=True)


CALLS_BOTH = Rule(Trigger("caller", "which times"), (Reaction("call", "free_slots"), Reaction("call", "opening_hours")))
WORDY = " ".join(["then the dentist looks at every tooth"] * 6)
PLAYS: Mapping[str, Sequence[Rule]] = {                   # what the server does where the default would show nothing
    "gem-2": [says("Nothing, pineapple.", "bring"), Rule(Trigger("caller", "when are"), (Reaction("call", "opening_hours"),)),
              says("Hello.", "clinic"), says("We are open, pineapple.", kind="tell")],
    "gem-3": [says(WORDY, "in detail")], "gem-6": [says(WORDY, "in detail")], "gem-8": [says("Go on, please.")],
    "gem-9": [says("Welcome to Bright Dental.", kind="start")], "gem-11": [CALLS_BOTH]}
SHOWS = {"gem-1": ("thinking_level", "low 1/1"), "gem-2": ("stage_via", "stage 1/1; tool set 1/1"),
         "gem-3": ("rule_cuts_speech", "0/1"), "gem-4": ("unbound_answer_slot", "accepted 1/1"),
         "gem-5": ("inline_answer_s", "total silence median"), "gem-6": ("on_untranscribed", "0/1"),
         "gem-7": ("allow_writes", "called 3/3"), "gem-8": ("end_silence_ms", "500 ms: cut in 1/1"),
         "gem-9": ("greeting_deadline_s", "setup median"), "gem-10": ("recover_handoffs", "after an okay 1/1"),
         "gem-11": ("join_results_ms", "both tools called 2/2")}


SETTLES = {                                                # the Settles column of 8.8, and the session counts
    "gem-1": ("thinking_level", 60), "gem-2": ("stage_via speech_after_replace_s", 80),
    "gem-3": ("note_slot guide_slot rule_cuts_speech note_spoke_window_s transcript_tail_s", 80),
    "gem-4": ("unbound_answer_slot", 20), "gem-5": ("inline_answer_s", 80), "gem-6": ("untranscribed_alarm_s on_untranscribed", 30),
    "gem-7": ("work_from_transcript allow_writes duplex_style thinking_level", 90),
    "gem-8": ("end_silence_ms vad_prefix_ms vad_sensitivity", 100), "gem-9": ("greeting_via greeting_deadline_s spoken_window_s", 40),
    "gem-10": ("recover_handoffs reply_grace_s handoff_grace_s settle_ms reoffer_unheard spoken_window_s tell_slot "
               "unbound_answer_slot", 80),
    "gem-11": ("join_results_ms repair_tool_names no_reply_s", 40)}


@pytest.mark.virtual_time
@pytest.mark.parametrize("probe", gemini.PROBES, ids=lambda probe: probe.id)
async def test_probes_are_declared_and_dry_runnable(probe: Probe, fakes: Fakes) -> None:
    assert list(BY_ID) == [f"gem-{number}" for number in range(1, 12)]
    assert (set(probe.settles), probe.sessions) == (set(SETTLES[probe.id][0].split()), SETTLES[probe.id][1])
    assert probe.question.endswith("?") and probe.settles and set(probe.settles) <= {field.name for field in fields(Behaviour)}
    assert probe.arms and sum(int(arm.rsplit(": ", 1)[1].split()[0]) for arm in probe.arms) == probe.sessions
    assert 0 < probe.est_usd < 10

    ctx = context(fakes, lambda options: PLAYS.get(probe.id, ()), spoken=[True] * 20)
    result = await probe.run(ctx)
    assert result.sessions == len(ctx.sessions) == len(fakes) > 0
    assert set(result.measured) == set(result.verdict) == set(probe.settles)
    assert set(result.verdict.values()) == {"inconclusive"}                  # one session per arm settles nothing
    assert all(result.measured.values()) and not any("failed" in note for note in result.notes), result.notes
    key, text = SHOWS[probe.id]
    assert text in result.measured[key], ctx.lines
    assert len(ctx.lines) == result.sessions
    assert all(fake.received and not fake.unknown for fake in fakes)


@pytest.mark.virtual_time
async def test_probe_1_counts_calls_and_gives_a_verdict(fakes: Fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    """A server that calls the tool only at low thinking: the verdict follows from the counts."""
    def rules(options: Mapping[str, Any]) -> Sequence[Rule]:
        silent = options["behaviour"]["thinking_level"] != "low"
        return [Rule(Trigger("caller"), (Reaction("say", "Yes, it is."),))] if silent else []

    whole = gemini.study
    monkeypatch.setattr(gemini, "study", lambda ctx, arms: whole(ctx, {arm: (6, trial) for arm, (_, trial) in arms.items()}))
    result = await BY_ID["gem-1"].run(context(fakes, rules, dry_run=False))
    assert result.sessions == 18 and result.verdict == {"thinking_level": "change to low"}
    assert "unset 0/6" in result.measured["thinking_level"] and "low 6/6" in result.measured["thinking_level"]


@pytest.mark.virtual_time
async def test_probe_8_varies_the_vad_on_the_wire(fakes: Fakes) -> None:
    await BY_ID["gem-8"].run(context(fakes, lambda options: PLAYS["gem-8"]))
    sent = [fake.received[0]["setup"]["realtimeInputConfig"]["automaticActivityDetection"] for fake in fakes]
    assert sorted((vad["silenceDurationMs"], vad["prefixPaddingMs"], vad["startOfSpeechSensitivity"].rsplit("_", 1)[1],
                   vad["endOfSpeechSensitivity"].rsplit("_", 1)[1]) for vad in sent) == [
        (500, 100, "HIGH", "HIGH"), (800, 100, "HIGH", "HIGH"), (800, 100, "LOW", "LOW"), (800, 300, "HIGH", "HIGH"),
        (1_200, 100, "HIGH", "HIGH")]


async def test_study_order_is_random_and_repeatable() -> None:
    async def run() -> list[str]:
        order: list[str] = []

        async def one(arm: str) -> gemini.Sample:
            order.append(arm)
            if arm == "b" and order.count("b") == 1:
                raise error("E301", model="m", message="no answer")
            return {"x": True}

        ctx = FakeProbeContext(dry_run=False)
        study = await gemini.study(ctx, {"a": (10, lambda: one("a")), "b": (10, lambda: one("b"))})
        assert (study.sessions, study.lost, len(study.samples["b"])) == (20, 1, 9) and any("EASYV2V_E301" in line for line in ctx.lines)
        assert "1 sessions failed" in study.result({}, {}).notes[0]          # a lost session is never silent
        return order

    first = await run()
    assert first == await run() and first not in (sorted(first), sorted(first, reverse=True))


@pytest.mark.parametrize("code", ["E201", "E302"])
async def test_a_refusal_ends_a_study(code: str) -> None:
    """No other session would do better with this key, account or model."""
    tried = 0

    async def one() -> gemini.Sample:
        nonlocal tried
        tried += 1
        raise error(code)
    with pytest.raises(EasyV2VError):
        await gemini.study(FakeProbeContext(dry_run=False), {"a": (20, one)})
    assert tried == 1


async def test_a_limit_leaves_equal_arms_and_decides_only_with_enough_sessions() -> None:
    async def one() -> gemini.Sample:
        return {"x": True}

    for limit, each, verdict in ((30, 10, "keep"), (27, 9, "keep"), (6, 2, "inconclusive")):
        study = await gemini.study(FakeProbeContext(dry_run=False, limit=limit), {arm: (20, one) for arm in "abc"})
        assert [len(samples) for samples in study.samples.values()] == [each] * 3 and study.lost == 0
        assert (study.sessions, study.verdict(False, "")) == (limit, verdict)


async def test_probe_4_puts_scheduling_in_either_place() -> None:
    for inside in (True, False):
        client, server = socket_pair()

        async def connect(url: str, headers: Mapping[str, str], client: Any = client) -> Any:
            return client

        sock = await gemini.rescheduling(inside=inside, connect=connect)("wss://x", {})
        await sock.send({"setup": {}})
        await sock.send({"toolResponse": {"functionResponses": [{"id": "c1", "name": "a", "response": {"status": "done"}}]}})
        assert await server.recv() == {"setup": {}}
        [answer] = (await server.recv())["toolResponse"]["functionResponses"]
        assert answer == ({"id": "c1", "name": "a", "response": {"status": "done", "scheduling": "WHEN_IDLE"}} if inside else
                          {"id": "c1", "name": "a", "response": {"status": "done"}, "scheduling": "WHEN_IDLE"})
        await server.send({"setupComplete": {}})
        assert await sock.recv() == {"setupComplete": {}}
        await sock.close()


def test_probe_statistics() -> None:
    assert str(gemini.Count(20, 20)) == "20/20"                                          # the runner adds the one interval of 8.8
    assert not gemini.Count(20, 20).beats(gemini.Count(0, 0)) and not gemini.Count(0, 0).beats(gemini.Count(0, 20))
    assert gemini.Count(20, 20).beats(gemini.Count(10, 20)) and not gemini.Count(20, 20).beats(gemini.Count(18, 20))
    study = gemini.Study(False, {"a": [{"x": True, "t": 1.0}, {"x": None, "t": 3.0}], "b": [{"x": False}]}, 0)
    assert study.count("x") == gemini.Count(1, 2) and study.count("x", "a") == gemini.Count(1, 1)
    assert study.at(0.95, "t") == 3.0 and study.times("t", "b") == "never"
    assert (study.verdict(True, "1"), study.verdict(False, "1"), study.verdict(False, "1", unsure=True)) == (
        "change to 1", "keep", "inconclusive")
    assert gemini.Study(False, {"a": [{}]}, 1).verdict(True, "1") == "inconclusive"      # too many sessions were lost
