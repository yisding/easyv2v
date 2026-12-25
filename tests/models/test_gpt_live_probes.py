"""The probes openai:A to J and Y: what they declare, a dry run of each over the fake server, and their verdict rules."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import fields
from typing import Any

import pytest

from easyv2v.errors import EasyV2VError
from easyv2v.models.gpt_live import GPTLive
from easyv2v.session.session import Session
from easyv2v.testing.script import Fault, Reaction, Rule, Trigger
from probes import openai as live
from probes.api import Probe
from tests.fakes.gpt_live_server import GPTLiveServer
from tests.fakes.memory_socket import MemoryConnector
from tests.support import FakeProbeContext, make_row
from tests.support.build import LIVE

pytestmark = pytest.mark.virtual_time
BY_ID = {probe.id: probe for probe in live.PROBES}
SESSIONS = {"openai:A": 60, "openai:B": 80, "openai:C": 60, "openai:D": 40, "openai:E": 100, "openai:F": 60, "openai:G": 8,
            "openai:H": 40, "openai:I": 40, "openai:J": 40, "openai:Y": 60}


def says(words: str, reply: str) -> Rule:
    return Rule(Trigger("caller", words), (Reaction("say", reply, 700),), repeat=True)


VOICE = (                                                  # a voice that does what it should
    says(live.SMALL_QUESTION, "Yes, from ten to two."), says(live.READ_ALOUD, live.READING),
    says(live.LONG_REPLY, "First you fill in a form. " * 12), says("What does a cleaning cost", "It costs ninety dollars."),
    says("How long does a cleaning take", "It takes forty minutes. Have a sunny day."), says(live.INTERRUPTION, "At eight."),
    says(live.SIDE_TALK, "Take your time."),
    Rule(Trigger("caller"), (Reaction("hand_off", "Let me check that.", 400),), repeat=True))


@asynccontextmanager
async def context(rules: Sequence[Rule] = VOICE, **server_options: Any) -> AsyncIterator[tuple[FakeProbeContext, list[GPTLiveServer]]]:
    """Every session of the probe gets a fake server of its own."""
    servers: list[GPTLiveServer] = []
    connectors: list[MemoryConnector] = []

    def make(**options: Any) -> Session:
        servers.append(GPTLiveServer(rules, **server_options))
        connectors.append(MemoryConnector(servers[-1].serve))
        return Session(model=GPTLive(api_key="test", connector=connectors[-1]), journal=False, **options)
    try:
        yield FakeProbeContext(make_session=make), servers
    finally:
        for connector in connectors:
            await connector.aclose()


def test_probe_list_is_complete() -> None:
    assert {probe.id: probe.sessions for probe in live.PROBES} == SESSIONS
    keys = {field.name for field in fields(make_row(LIVE).behaviour)}
    for probe in live.PROBES:
        assert set(probe.settles) <= keys | {"untrusted_guide"}, probe.id
    # every setting of the row that names one of these probes is settled by it
    for name in keys:
        for part in (getattr(make_row(LIVE).behaviour, name).probe or "").split(", "):
            if part:                                       # "openai:B arm 3"
                assert name in BY_ID[part.split()[0]].settles, (name, part)


@pytest.mark.parametrize("probe", live.PROBES, ids=lambda probe: probe.id)
async def test_probes_are_declared_and_dry_runnable(probe: Probe) -> None:
    assert probe.question.endswith("?") and probe.settles and probe.arms
    assert sum(int(line.split(": ")[1].split()[0]) for line in probe.arms) == probe.sessions and probe.est_usd > 0
    async with context() as (ctx, servers):
        result = await probe.run(ctx)
        assert result.sessions == len(probe.arms) == len(ctx.sessions) == len(servers)
        assert set(result.measured) == set(result.verdict) == set(probe.settles)
        assert set(result.verdict.values()) <= {"inconclusive"}            # one session per arm concludes nothing
        assert not [note for note in result.notes if "failed" in note]
        assert len(ctx.lines) == result.sessions
        for server in servers:
            assert server.received[0]["type"] == "session.start" and server.received[-1]["type"] == "session.close"
            assert {code for code, _ in server.call.rejected} <= {"fake_session_closed"}      # written as the call ended


async def dry(probe_id: str, *, rules: Sequence[Rule] = VOICE, **server_options: Any) -> dict[str, str]:
    async with context(rules, **server_options) as (ctx, _):
        result = await BY_ID[probe_id].run(ctx)
        return {**result.measured, "notes": " | ".join(result.notes)}


# ---- does a probe see what it looks for? --------------------------------------------------------------------------

async def test_probe_b_sees_a_silent_commentary() -> None:
    measured = await dry("openai:B", quirks=("unprompted_commentary_is_silent",))
    assert measured["unprompted_via"] == "commentary spoken 0/1, conveyed 0/1; instruction spoken 1/1, conveyed 1/1"
    assert measured["correction_via"].startswith("after_stop spoken 0/1")


async def test_probe_b_sends_a_stop_order_first() -> None:
    async with context() as (ctx, servers):
        await BY_ID["openai:B"].run(ctx)
        (after_stop,) = [server for (options, _), server in zip(ctx.sessions, servers, strict=True)
                         if "correction_via" in options["behaviour"]]
        sent = [(frame["type"], frame.get("content", "")) for frame in after_stop.sent_by_client()[1:]]
        assert sent[0][0] == "session.instructions.append" and "Stop speaking" in sent[0][1]
        assert sent[1][0] == "session.commentary.append" and live.NEWS in sent[1][1]


async def test_probe_c_replays_missed_turns_through_the_sweep() -> None:
    silent = [Rule(rule.trigger, (Reaction("say", "One moment, let me check that for you.", 700),), repeat=True)
              if rule.reactions[0].kind == "hand_off" else rule for rule in VOICE]
    measured = await dry("openai:C", rules=silent)
    assert "short 0/1, clauses 0/1, corrected 0/1" in measured["recover_handoffs"]
    assert "promises with no hand-off 5" in measured["recover_handoffs"]
    assert "without a triage hook the sweep caught 5 of 5 and started 0 of 5 wrongly" in measured["notes"]


async def test_every_run_of_a_probe_starts_with_the_first_lines() -> None:
    for _ in range(2):
        async with context() as (ctx, _servers):
            await BY_ID["openai:C"].run(ctx)
            assert any(repr(live.SHORT[0]) in line for line in ctx.lines)


async def test_probe_e_sees_a_cut() -> None:
    assert "instruction: cut 1" in (await dry("openai:E", quirks=("rule_cuts_speech",)))["rule_cuts_speech"]


async def test_probe_g_sees_a_spoken_note() -> None:
    measured = await dry("openai:G", quirks=("quiet_line_note_is_spoken",))
    assert measured["note_slot"] == "speech after a note: our wording 5/5, bare text 5/5"


async def test_probe_h_sees_a_lost_result() -> None:
    measured = await dry("openai:H", quirks=("answer_while_caller_talks_is_lost",))
    assert measured["result_slot"] == "told: held 1/1, sent while the caller talked 0/1"


async def test_probe_j_sees_speech_without_a_transcript() -> None:
    measured = await dry("openai:J", faults=[Fault("mute_transcript", at_s=0.0)])
    assert measured["on_untranscribed"] == "untranscribed speech in 1/1 readings and 1/1 replies"


# ---- running a probe ------------------------------------------------------------------------------------------------

async def test_a_failed_session_is_reported_and_a_refusal_ends_the_probe() -> None:
    made = 0

    def make(**options: Any) -> Session:
        nonlocal made
        made += 1
        if made == 2:
            raise EasyV2VError("EASYV2V_E301", "no answer")
        return Session(model=GPTLive(api_key="test", connector=MemoryConnector(GPTLiveServer(VOICE).serve)), journal=False, **options)
    result = await BY_ID["openai:A"].run(FakeProbeContext(make_session=make))
    (note,) = [note for note in result.notes if "EASYV2V_E301" in note]
    assert "not counted" in note and result.sessions == 3
    async with context(faults=[Fault("start_error")]) as (ctx, servers):
        with pytest.raises(EasyV2VError, match="quota") as caught:
            await BY_ID["openai:A"].run(ctx)
        assert caught.value.code == "EASYV2V_E302" and len(servers) == 1


# ---- the verdict rules of the table, with as many sessions as a live run has ------------------------------------------

def rows(count: int, hits: int, **fixed: Any) -> list[dict[str, Any]]:
    """`count` rows; every value that is a pair is its first in `hits` of them and its second in the others."""
    return [{key: value[index >= hits] if isinstance(value, tuple) else value for key, value in fixed.items()}
            for index in range(count)]


def spoken(hits: int) -> list[dict[str, Any]]:
    return rows(20, hits, spoken=(True, False), words=(True, False), first=(1.0, None))


def test_verdicts_of_a_and_b() -> None:
    def a(commentary: int, instruction: int, seeded: int) -> str:
        out = live._Verdicts()
        live._decide_a({"commentary": spoken(commentary), "instruction": spoken(instruction), "seeded": spoken(seeded)}, out)
        return out.verdict["greeting_via"]
    assert [a(19, 20, 20), a(18, 19, 5), a(18, 5, 20), a(5, 5, 18)] == ["keep", "change to rule", "change to setup", "keep"]

    def b(commentary: int, instruction: int, fenced: int, after: int) -> list[str]:
        out = live._Verdicts()
        live._decide_b({"commentary": spoken(commentary), "instruction": spoken(instruction), "fenced": spoken(fenced),
                        "after_stop": spoken(after)}, out)
        return [out.verdict[key] for key in ("unprompted_via", "untrusted_unprompted_via", "correction_via")]
    assert b(3, 19, 18, 19) == ["keep", "keep", "keep"]
    assert b(19, 20, 10, 18) == ["change to speech", "change to speech", "change to rule"]
    out = live._Verdicts()
    live._decide_a({"commentary": spoken(0)[:3], "instruction": spoken(20)[:3], "seeded": spoken(0)[:3]}, out)
    assert set(out.verdict.values()) == {"inconclusive"}                   # too few sessions


def test_verdicts_of_d_to_i() -> None:
    def d(gated: int, free: int, delay: float) -> str:
        out = live._Verdicts()
        held, sent = (rows(10, hits, delegated=(True, False), delay=(at, None)) for hits, at in ((gated, 1.0), (free, delay)))
        live._decide_d({"gated_before": held, "gated_after": held, "free_before": sent, "free_after": sent}, out)
        return out.verdict["note_slot"]
    assert [d(10, 10, 1.1), d(10, 5, 1.0), d(10, 10, 2.0)] == ["change to a slot that also sends in UNDECIDED", "keep", "keep"]

    def e(cuts: int, by_rule: int, by_fact: int) -> tuple[str, str, str]:
        out = live._Verdicts()
        spoke = rows(20, cuts, outcome=("cut", "waited"), cut=(True, False), stopped=1.0)
        live._decide_e({"instruction": spoke, "commentary": spoke, "thinking": spoke,
                        "stage_instruction": rows(20, by_rule, obeyed=(True, False)),
                        "stage_thinking": rows(20, by_fact, obeyed=(True, False))}, out)
        return out.verdict["rule_cuts_speech"], out.verdict["guide_slot"], out.verdict["stage_via"]
    assert e(15, 19, 20) == ("keep", "keep", "keep")
    assert e(0, 8, 19) == ("change to false", "change to a slot that also sends in VOICE", "change to fact")

    def f(*silences: float) -> str:
        out = live._Verdicts()
        live._decide_f({f"{delay} ms{append}": rows(10, 0, silence=silent, first=1.0, double=False, after=2.0)
                        for delay, silent in zip((0, 400, 800), silences, strict=True) for append in ("", ", append")}, out)
        return out.verdict["ack_delay_ms"]
    assert [f(3.0, 2.0, 3.0), f(2.0, 2.2, 3.0)] == ["change to 400", "keep"]

    def g(spoke: int) -> str:
        out = live._Verdicts()
        notes = rows(20, spoke, spoke=(True, False), first=(1.0, None))
        live._decide_g({"wrapped": notes, "bare": notes}, out)
        return out.verdict["note_slot"]
    assert [g(1), g(2)] == ["change to a slot that also sends in QUIET", "keep"]

    def h(held: int, unheld: int) -> list[str]:
        out = live._Verdicts()
        live._decide_h({"held": rows(20, held, told=(True, False), over=False), "unheld": rows(20, unheld, told=(True, False), over=True)}, out)
        return [out.verdict[key] for key in ("result_slot", "reoffer_unheard")]
    assert [h(20, 8), h(20, 20)] == [["keep", "keep"], ["change to a slot that sends in every floor", "change to false"]]

    def i(followed: int) -> str:
        out = live._Verdicts()
        both = rows(20, followed, followed=(True, False), spoke=False)
        live._decide_i({"busy": both, "quiet": both}, out)
        return out.verdict["untrusted_guide"]
    assert i(10) == "keep" and i(9).startswith("change to documenting")


async def test_verdicts_of_c_j_and_y() -> None:
    def request(kind: str, count: int, delay: float) -> list[dict[str, Any]]:
        return rows(count, 0, kind=kind, delegated=True, delay=delay, promised=False, settle=0.35, gaps=[0.12], wordless=1.0,
                    offset=40.0)
    out = live._Verdicts()
    await live._decide_c({**{kind: request(kind, 10, 3.0) for kind in ("short", "clauses", "corrected", "change")},
                          "okay": request("okay", 20, 0.6)}, out)
    assert out.verdict == {"recover_handoffs": "change to false", "reply_grace_s": "keep", "handoff_grace_s": "change to 3.0",
                           "settle_ms": "keep", "settle_quiet_ms": "keep", "empty_handoff_s": "keep"}
    assert "offset_ms lies 40 ms after the last caller words (median, n=60)" in out.notes

    def j(bare: list[float], underruns: list[float]) -> dict[str, str]:
        out = live._Verdicts()
        turns = rows(20, 0, untranscribed=bool(bare), bare=bare, lag=[1.5], pauses=[0.4], ack=8.0, underruns=underruns,
                     stutter=bool(underruns), text_gaps=[0.7])
        live._decide_j({"reading": turns, "reply": turns}, out)
        return out.verdict
    assert set(j([4.0], []).values()) == {"keep"}
    changed = j([], [200.0])
    assert changed["on_untranscribed"] == "change to report" and changed["reserve_ms"] == "change to 300"

    def y(alone: float, noise_cuts: int) -> tuple[str, str]:
        out = live._Verdicts()
        cough = rows(15, noise_cuts, **{"yield": 0.4}, cut=(True, False), lost=0, pauses=[0.4])
        live._decide_y({"interrupt_flush": rows(15, 0, **{"yield": 0.4}, cut=True, lost=3, pauses=[]),
                        "interrupt_alone": rows(15, 0, **{"yield": alone}, cut=False, lost=0, pauses=[]),
                        "noise_flush": cough, "noise_alone": cough}, out)
        return out.verdict["barge_in"], out.verdict["barge_confirm_ms"]
    assert y(1.4, 0) == ("keep", "keep") and y(0.4, 5) == ("change to duck_only", "change to a longer time")
