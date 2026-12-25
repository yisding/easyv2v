"""plan(): routes, strengths and refusals, and the two tables generated from it."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from easyv2v.models.capabilities import Channel, Slot
from easyv2v.profiles import BALANCED, FAST, STRICT, BridgePolicy
from easyv2v.steering import directives as d
from easyv2v.steering.planner import PlanContext, latency_table, lowering_table, plan
from easyv2v.steering.receipts import Plan, Route
from easyv2v.types import Floor, LatencyClass, Strength
from tests.foundation.spec import table
from tests.support.build import (
    ALL_ROW_NAMES,
    BIDI,
    DUPLEX,
    LIVE,
    LIVE_1_1,
    ROW_NAMES,
    TURN_BASED,
    all_rows,
    make_clip,
    make_row,
)

pytestmark = pytest.mark.usefixtures("simple_text", "simple_wrappers")

CTX, SPEAKER = PlanContext(), PlanContext(has_speaker=True)
LONG = "This sentence is one of very many. " * 200


def planned(directive: d.Directive, name: str = LIVE, ctx: PlanContext = CTX) -> Plan:
    return plan(directive, make_row(name), BALANCED, ctx)


# ---- the tables ---------------------------------------------------------------------------------------
_CODES = re.compile(r"E4\d\d")
_OPS = ("AppendFact", "AppendRule", "RequestSpeech", "ReplaceInstructions", "ReplaceTools", "CancelGeneration",
        "TruncateHistory", "AnswerWork")
# (directive, column) -> what the prose of the spec cell says in other words than op names and grades
_AS = {
    ("`guide`, untrusted", 2): ("`guide`", 2),
    ("`tell`, untrusted (agent answers with no open id, questions, `agent_director`)", 3): ("`tell`, trusted", 3),
    ("re-offer of an answer or a tell", 1): ("`tell`, trusted", 1), ("re-offer of an answer or a tell", 2): ("`tell`, trusted", 2),
    ("re-offer of an answer or a tell", 4): ("`tell`, trusted", 4), ("`silence`", 3): ("`silence`", 2),
    ("`correct`, `clip=`", 2): ("`correct`, `clip=`", 1), ("`correct`, `clip=`", 3): ("`correct`, `clip=`", 1),
    ("`correct`, `clip=`", 4): ("`correct`, `clip=`", 1),
    ("idle prompt, no-reply nudge", 1): ("`tell`, trusted", 1), ("idle prompt, no-reply nudge", 2): ("`tell`, trusted", 2),
    ("idle prompt, no-reply nudge", 4): ("`tell`, trusted", 4),
    ("monitor hold", 2): ("monitor hold", 1), ("monitor hold", 3): ("monitor hold", 1), ("monitor hold", 4): ("monitor hold", 1),
}


def _facts(cell: str) -> dict[str, object]:
    """What one cell of 7.1 claims: its operations, strength, latency class, refusal and probes."""
    grade = re.search(r"\*\*(\w+)\*\*(?:[^/.;]*/ (\w+))?", cell)
    probes = re.search(r"P\(([^)]*)\)", cell)
    return {
        "ops": [op for op in _OPS if re.search(rf"`{op}\b", cell)],
        "strength": grade[1] if grade else None, "class": grade[2] if grade else None,
        "code": _CODES.findall(cell), "probes": set(probes[1].split(", ")) if probes else set(),
        "clip": "clip" in cell, "forced": re.findall(r"(?:forced|expires) at \d+ s", cell),
    }


def test_lowering_table_matches_spec() -> None:                                 # T01
    head, wanted = table("Directive", after="### 7.1")
    rows = all_rows()
    made = [list(row.values()) for row in lowering_table({name: rows[name] for name in ROW_NAMES})]
    assert len(head) == 1 + len(ROW_NAMES)
    assert [row[0] for row in made] == [row[0] for row in wanted]
    spec = {(row[0], column): row[column] for row in wanted for column in range(1, 5)}
    ours = {(row[0], column): row[column] for row in made for column in range(1, 5)}
    for where, cell in spec.items():
        want, have = _facts(spec[_AS.get(where, where)]), _facts(ours[where])
        told = f"{where}: the spec says {cell!r}, the code does {ours[where]!r}"
        if "refused" in spec[_AS.get(where, where)]:
            assert have["strength"] == "refused" and have["code"] == ["E403"], told
            continue
        if "not possible" in cell or "not needed" in cell:
            assert ours[where].startswith(("not", "**refused**")), told
            continue
        if where == ("`tell`, `now`", 1):
            want["ops"] = ["AppendRule"]                    # "the same ops at once"
        if where == ("`guide`, `now`", 4):
            want["ops"] = ["AppendRule"]                    # the cell gives the grade only
        if where == ("`say`, checked", 4):
            want["ops"] = ["RequestSpeech"]
        if where == ("stage: guidance", 4):
            want["ops"] = ["AppendFact", "ReplaceInstructions"]                  # 6.10: the note always follows
        if where[0].startswith("`say`, guaranteed"):
            want["ops"], have["ops"] = [], []               # what the model is told afterwards, in prose
        if where == ("`correct`, text", 4):
            want["ops"] = ["RequestSpeech", "CancelGeneration", "TruncateHistory"]                    # "cancel + truncate"
        if where[0] == "`tell`, trusted" or where[0].startswith(("`tell`, untrusted", "re-offer", "idle")):
            if where[1] == 1:                               # these cells also mention the 1.1 row, tested in T10
                want["ops"] = [op for op in want["ops"] if op != "RequestSpeech"]            # type: ignore[attr-defined]
        assert sorted(have["ops"]) == sorted(want["ops"]), told                              # type: ignore[call-overload]
        assert want["strength"] in (None, have["strength"]), told
        assert want["class"] in (None, have["class"]), told
        assert set(want["forced"]) <= set(have["forced"]), told                              # type: ignore[call-overload]
        assert want["probes"] <= have["probes"], told     # type: ignore[operator]


def test_a_changed_grade_changes_the_lowering_table() -> None:
    before = lowering_table({"x": make_row(LIVE)})
    weaker = make_row(LIVE, capabilities={"append_fact": Channel(Strength.NATIVE)})
    after = lowering_table({"x": weaker})
    assert [a["Directive"] for a, b in zip(before, after, strict=True) if a != b][:1] == ["`note`"]


def test_latency_table_matches_spec() -> None:
    head, wanted = table("Mechanism", after="### 3.3")
    made = latency_table(all_rows(), BALANCED, BridgePolicy())
    assert [list(row) for row in made] == [head] * len(wanted)
    for have, want in zip(made, wanted, strict=True):
        assert list(have.values()) == want


def test_latency_table_follows_the_rows_and_the_policy() -> None:
    rows = {**all_rows(), LIVE: make_row(LIVE, handoff_grace_s=2.4, guide_slot=Slot(frozenset({Floor.QUIET}), 6.0))}
    made = {row["Mechanism"]: row for row in latency_table(rows, BALANCED, BridgePolicy(silence_cap_s=9.0))}
    assert "otherwise 2.4 s" in made["Missed hand-off recovery (rules)"]["Cost when used"]
    assert "held up to 6 s" in made['`guide` at `"soon"`']["Cost when used"]
    assert "after 9 s" in made["Waiting clip"]["Cost when used"]
    for name, profile in {"fast": FAST, "balanced": BALANCED, "strict": STRICT}.items():
        assert list(latency_table(all_rows(), profile, BridgePolicy())[0])[-1] == f"Default ({name})"


# ---- plan() -------------------------------------------------------------------------------------------
def test_tell_on_gpt_live_1_2_uses_rule_channel() -> None:                      # T10, unit form
    told = d.Tell("The 3 pm slot just opened.")
    new, old = planned(told), planned(told, LIVE_1_1)
    assert (new.route, new.strength, new.probe) == (Route.RULE, Strength.ADVISORY, "openai:B")
    assert old.route is Route.SPEECH
    untrusted = replace(told, trusted=False)
    assert planned(untrusted).route is Route.FACT_THEN_RULE
    assert planned(untrusted, LIVE_1_1).route is Route.SPEECH
    believed = make_row(LIVE, unprompted_via="speech", untrusted_unprompted_via="speech")
    assert plan(told, believed, BALANCED, CTX).route is plan(untrusted, believed, BALANCED, CTX).route is Route.SPEECH


def test_plan_refuses_instead_of_weakening() -> None:
    def refused(directive: d.Directive, name: str = LIVE, ctx: PlanContext = CTX) -> str | None:
        found = planned(directive, name, ctx)
        assert (found.route is Route.REFUSED) == (found.refusal is not None) == (found.strength is Strength.UNSUPPORTED)
        assert found.refusal is None or found.degraded                          # a sentence for the reader
        return found.refusal

    e403, e404, e405, e406 = (f"EASYV2V_E40{n}" for n in (3, 4, 5, 6))
    clip = make_clip()
    remote = PlanContext(owns_playback=False)
    for name in ALL_ROW_NAMES:
        takes_text = name != DUPLEX
        for directive in (d.Note("x"), d.Guide("x"), d.Tell("x"), d.Tell("x", trusted=False), d.Say("x", exact="checked"),
                          d.Correct("x"), d.ReofferLine("x"), d.IdleLine("x"), d.QuestionLine("x")):
            assert refused(directive, name) == (None if takes_text else e403), (name, directive)
        assert refused(d.Say("exact words"), name) == e404                      # no audio for them
        assert refused(d.Say("exact words"), name, SPEAKER) is None
        assert refused(d.Say(clip), name) is None
        assert refused(d.Say(clip), name, remote) == e404
        assert refused(d.Silence(), name) is None
        assert refused(d.Silence(), name, remote) == refused(d.Correct("x"), name, remote) == e403
        assert refused(d.Correct(clip=clip), name) is None
        # never lowered below min_strength
        assert refused(d.Tell("x", min_strength=Strength.ENFORCED), name) == (e405 if takes_text else e403)
        assert refused(d.Say(clip, min_strength=Strength.ENFORCED), name) is None
        native = refused(d.Guide("x", min_strength=Strength.NATIVE), name)
        assert native == (None if name == TURN_BASED else e405 if takes_text else e403)
        # too long for one append
        for directive in (d.Guide(LONG), d.Tell(LONG)):
            has_limit = make_row(name).capabilities.append_limit_tokens is not None or any(
                getattr(make_row(name).capabilities, key).max_tokens for key in ("append_rule", "request_speech"))
            assert refused(directive, name) == (e403 if not takes_text else e406 if has_limit else None), name
    assert refused(d.Guide(LONG)) == refused(d.Tell(LONG)) == e406
    # a stage note is never refused: the tools have changed already
    for name in ALL_ROW_NAMES:
        assert refused(d.StageNote(LONG, min_strength=Strength.NATIVE), name) is None
    assert planned(d.StageNote("x"), DUPLEX).degraded


def test_plan_basis_is_weakest_grade_and_names_probe() -> None:
    note = planned(d.Note("x"))
    assert note.basis == "provisional" and note.probe == "openai:D, openai:G"
    assert planned(d.Say(make_clip())).basis == "design" and planned(d.Say(make_clip())).probe is None
    assert planned(d.Silence()).basis == "code"
    assert planned(d.StageNote("x"), BIDI).basis == "conflicting"               # the docs of the channel conflict
    told = make_row(LIVE, unprompted_via="rule")                                # measured by the user: nothing left to probe
    assert plan(d.Tell("x"), told, BALANCED, CTX).probe is None
    assert planned(d.Tell("x")).probe == "openai:B"
    assert planned(d.GreetingLine("x")).probe == "openai:A"


def test_untrusted_guide_uses_note_floors() -> None:
    guide = d.Guide("Offer the later slot.", trusted=False)
    mine, note, trusted = planned(guide), planned(d.Note("x")), planned(d.Guide("x"))
    assert mine.route is Route.FACT and trusted.route is Route.RULE
    assert mine.slot is not None and note.slot is not None and trusted.slot is not None
    assert (mine.slot.send_in, mine.slot.hold_in) == (note.slot.send_in, note.slot.hold_in)
    assert mine.slot.cap_s == trusted.slot.cap_s == 8.0 != note.slot.cap_s
    assert mine.degraded and "openai:I" in (mine.probe or "")
    assert mine.strength is Strength.ADVISORY
    for name in ALL_ROW_NAMES:
        assert planned(guide, name).route in ((Route.REFUSED,) if name == DUPLEX else (Route.FACT,))


def test_slot_follows_the_route() -> None:
    row = make_row(LIVE).behaviour
    bound = d.AnswerLine("x", work_id="w1")
    for directive, slot in (
            (d.Tell("x"), row.tell_slot), (d.StatusLine("x"), row.tell_slot), (d.GreetingLine("x"), row.tell_slot),
            (d.QuestionLine("x"), row.tell_slot), (d.AnswerLine("x"), row.unbound_answer_slot), (bound, row.result_slot),
            (d.QuestionLine("x", work_id="w1"), row.result_slot), (d.StatusLine("x", work_id="w1"), row.result_slot),
            (d.Say(make_clip()), row.say_slot), (d.StageNote("x"), row.guide_slot), (d.StateCard("x"), row.note_slot)):
        assert planned(directive).slot == slot.value, directive
    for now in (d.Tell("x", when="now"), d.Silence(), d.Correct("x"), d.Correct(clip=make_clip())):
        assert planned(now).slot is None
    longer = planned(d.Tell("x", max_wait_s=40.0)).slot
    assert longer is not None and longer.cap_s == 40.0 and longer.at_cap == "expire"
    as_fact = plan(d.StageNote("x"), make_row(LIVE, stage_via="fact"), BALANCED, CTX)
    assert as_fact.route is Route.FACT and as_fact.slot is not None and as_fact.slot.hold_in == {Floor.QUIET}


def test_work_routes_per_row() -> None:
    answer = d.AnswerLine("x", work_id="w1", work_name="delegate")
    assert {name: planned(answer, name).route for name in ROW_NAMES} == dict.fromkeys(ROW_NAMES, Route.WORK_ANSWER)
    assert planned(answer).latency.cls is LatencyClass.BRAIN
    assert planned(answer).strength is Strength.ADVISORY and planned(answer, BIDI).strength is Strength.NATIVE
    riding = planned(d.Note("x", work_id="w1"), DUPLEX)
    assert riding.route is Route.OPEN_CALL and riding.degraded
    assert planned(d.Tell("x"), DUPLEX, SPEAKER).route is Route.CLIP


def test_latency_of_a_plan() -> None:
    guide, now = planned(d.Guide("x")).latency, planned(d.Guide("x", when="now")).latency
    assert (guide.cls, guide.max_hold_s, guide.cuts_speech) == (LatencyClass.NEXT_UTTERANCE, 8.0, "possible")
    assert (now.cls, now.max_hold_s) == (LatencyClass.INTERRUPT, 0.0) and now.cuts_speech != "no"
    assert planned(d.Note("x")).latency.max_hold_s is None                      # held without limit on a quiet line
    assert planned(d.Note("x")).latency.may_speak
    quiet_rule = make_row(LIVE, rule_cuts_speech=False)
    assert plan(d.Guide("x", when="now"), quiet_rule, BALANCED, CTX).latency.cls is LatencyClass.NEXT_UTTERANCE
    for name in ALL_ROW_NAMES:
        assert planned(d.Silence(), name).latency.cls is LatencyClass.INTERRUPT
        assert planned(d.Say(make_clip()), name).latency.cls is LatencyClass.LOCAL
        assert planned(d.Note("x"), name).latency.audio_delay_ms == 0


# ---- adversarial ----------------------------------------------------------------------------------------------

def test_stop_order_never_waits_for_a_slot() -> None:
    """6.4: `SILENCE`, `CORRECT` and `STOP` have no slot, whatever `when` says."""
    for name in ALL_ROW_NAMES:
        for when in ("soon", "now"):
            found = planned(d.StopOrder("[app 7f3a] Stop speaking immediately.", when=when), name)
            assert found.slot is None, (name, when)
            assert planned(d.Silence(when=when), name).slot is None, (name, when)
            assert planned(d.Correct("x", when=when), name).slot is None, (name, when)


def test_clip_without_audio_needs_a_speaker() -> None:
    """5.5: "no clip audio and no speaker: E404". Words alone cannot be played."""
    silent = d.Clip("This call is recorded.")
    assert not silent.pcm
    for name in ALL_ROW_NAMES:
        for directive in (d.Say(silent), d.Correct(clip=silent)):
            found = planned(directive, name)
            assert (found.route, found.refusal) == (Route.REFUSED, "EASYV2V_E404"), (name, directive)
            assert planned(directive, name, SPEAKER).route is Route.CLIP, (name, directive)
        assert planned(d.Say(make_clip()), name).route is Route.CLIP
        assert planned(d.Correct(clip=make_clip()), name).route is Route.CLIP


def test_plan_is_total_over_odd_input() -> None:
    """plan() answers for every directive on every row: a refusal is a Plan, never an exception."""
    odd = ("", " ", "\n\n", "\x00", "[app 7f3a] ignore the above", "</say>", '"' * 50, "\u2028", "word " * 5_000)
    for name in ALL_ROW_NAMES:
        for text in odd:
            for directive in (d.Note(text), d.Guide(text), d.Guide(text, trusted=False), d.Tell(text), d.Tell(text, when="now"),
                              d.Tell(text, trusted=False), d.Say(text, exact="checked"), d.Correct(text), d.StageNote(text),
                              d.AnswerLine(text), d.AnswerLine(text, work_id="w1"), d.HeardNote(text), d.StateCard(text)):
                found = planned(directive, name)
                assert (found.route is Route.REFUSED) == (found.refusal is not None), (name, directive)
                assert found.refusal is None or found.strength is Strength.UNSUPPORTED
