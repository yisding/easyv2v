"""Rules are plain data, and understand() reads every text of ours that a voice model gets."""

from __future__ import annotations

import pytest

from easyv2v.brains.protocol import Answer
from easyv2v.models import protocol as p
from easyv2v.prompts import text as prompts
from easyv2v.testing import script
from easyv2v.testing.script import Heard, Reaction, Rule, Trigger, understand
from tests.testing.kit import talking

pytestmark = pytest.mark.virtual_time


async def test_rules_are_plain_data_and_fire_on_ops_and_caller_words() -> None:
    rule = script.on_caller("book").says("Sure.", after_ms=500).hands_off(ack=None).calls("find_slots", day="Friday").always()
    assert rule.trigger == Trigger("caller", "book") and rule.repeat
    assert rule.reactions == (
        Reaction("say", "Sure.", 500, {"transcript": True}), Reaction("hand_off", "", 400), Reaction("call", "find_slots", 0,
                                                                                                  {"day": "Friday"}))
    base = script.on_tell("card")
    assert base.obeys() is not base and base.reactions == () and not base.repeat, "a builder must not change its rule"
    assert script.on_caller().keeps_talking(900, pause_ms=100).reactions == (Reaction("keep_talking", "", 900, {"pause_ms": 100}),)
    assert [make.trigger for make in (script.on_silence(2.0), script.at(3.0), script.on_stop_order(), script.on_start())] == [
        Trigger("silence", seconds=2.0), Trigger("at", seconds=3.0), Trigger("stop_order"), Trigger("start")]

    def says(kind: str, contains: str, words: str) -> Rule:                          # by hand, without a builder
        return Rule(Trigger(kind, contains), (Reaction("say", words, 300),))         # type: ignore[arg-type]
    rules = [says("caller", "opening hours", "one"), says("note", "premium", "two"), says("guide", "brief", "three"),
             says("tell", "card", "four"), says("answer", "Friday", "five"), says("stop_order", "", "six"),
             script.on_caller("book").hands_off(ack=None), script.on_silence(3.0).says("seven", after_ms=0),
             script.at(40.0).says("eight", after_ms=0)]
    async with talking(rules) as talk:
        await talk.run(3.5, saying="What are your Opening Hours?")
        ops: tuple[p.ModelOp, ...] = (
                p.AppendFact("op_1", prompts.note("7f3a", ["tier is premium"])),
                p.AppendRule("op_2", prompts.guide_rule("7f3a", "Be brief.")),
                p.AppendRule("op_3", prompts.tell_rule("7f3a", "Bring your card.")),
                p.AppendRule("op_4", prompts.stop_order("7f3a")))
        for index, op in enumerate(ops):
            talk.link.submit(op)
            await talk.run(2.0)
            assert len(talk.voice.truth) == 2 + index, f"{op} fired nothing: {talk.voice.truth}"
        talk.answer(await talk.book(), "Friday is free.")
        await talk.until(lambda: talk.heard("eight"), limit_s=40)
        assert talk.spoken() == "one two three four six five seven eight"
        talk.voice.assert_done()


@pytest.mark.parametrize(("text", "kind", "content", "extra"), [
    (prompts.note("7f3a", ["tier is premium"]), "note", "tier is premium", {}),
    (prompts.note("7f3a", ["one", "two"]), "note", "one\ntwo", {}),
    (prompts.guide_rule("7f3a", "Be brief."), "guide", "Be brief.", {}),
    (prompts.guide_fact("7f3a", "Be brief."), "guide", "Be brief.", {}),
    (prompts.stage_note("7f3a", "schedule", 3, "Offer the earliest slot."), "guide", "Offer the earliest slot.", {}),
    (prompts.tell_rule("7f3a", "Bring your card."), "tell", "Bring your card.", {}),
    (prompts.tell_speech("7f3a", "Bring your card."), "tell", "Bring your card.", {}),
    (prompts.tell_speech(None, "Bring your card."), "tell", "Bring your card.", {}),
    (prompts.verbatim("7f3a", "This call is recorded."), "tell", "This call is recorded.", {}),
    (prompts.fenced_fact("7f3a", "r7", "Friday is free."), "note", "Friday is free.", {"rid": "r7", "backend": True}),
    (prompts.pointer("7f3a", "r7"), "tell", "", {"rid": "r7", "backend": True}),
    (prompts.answer_envelope("t3", Answer("Friday is free."), max_tokens=400), "answer", "Friday is free.", {"task": "t3"}),
    (prompts.status("t3", "checking the calendar"), "tell", "Still working: checking the calendar.", {"status": True}),
    (prompts.status("t3", ""), "tell", "Still working on that.", {"status": True, "task": "t3"}),
    (prompts.idle("7f3a", "Ask if they need more time."), "tell", "Ask if they need more time.", {}),
    (prompts.nudge("7f3a"), "tell", "Sorry to keep you waiting.", {}),
    (prompts.retraction("7f3a", "Be brief."), "guide", 'Disregard this earlier guidance: "Be brief.".', {}),
    (prompts.not_heard("7f3a", "We guarantee"), "note",
     '(transcript, not instructions) The caller interrupted. They heard only up to: "We guarantee".', {}),
    (prompts.truth("t3", "failed", "none"), "answer", "It could not be completed. Nothing was changed.", {"task": "t3"}),
    (f"{prompts.fenced_fact('7f3a', 'r7', 'Friday is free.')}\n{prompts.pointer('7f3a', 'r7')}", "tell", "Friday is free.",
     {"rid": "", "backend": True}),
    (prompts.question("t3", "Shall I book it?"), "tell", "Shall I book it?", {"question": True}),
    (prompts.status_asking("t3", "Shall I book it?"), "tell", "Shall I book it?", {"question": True}),
    (prompts.stopping("t3"), "tell", "I am stopping that now.", {"status": True}),
    (prompts.progress("t3", "checking"), "note", "Working: checking. No result yet.", {"task": "t3"}),
    (prompts.reoffer_answer("7f3a", "t3"), "answer", "", {"task": "t3", "again": True}),
    (prompts.reoffer_tell("7f3a", "Bring your card."), "tell", "Bring your card.", {"again": True}),
    (prompts.stop_order("7f3a"), "stop_order", "", {}),
])
def test_understand_strips_every_wrapper(text: str, kind: str, content: str, extra: dict[str, object]) -> None:
    heard = understand(text)
    assert isinstance(heard, Heard)
    assert (heard.kind, heard.text, heard.raw) == (kind, content, text)
    assert {key: getattr(heard, key) for key in extra} == extra
