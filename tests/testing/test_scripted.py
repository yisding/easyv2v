"""The scripted voice: its clock, its default manners, its delivery and its strict checks."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from easyv2v.errors import EasyV2VError
from easyv2v.models import protocol as p
from easyv2v.models.table import model_row
from easyv2v.prompts import text as prompts
from easyv2v.testing import vox
from easyv2v.testing.script import Fault, on_caller, on_silence, on_start, on_tell
from easyv2v.testing.scripted import ScriptedVoiceModel
from tests.support.build import BIDI, DUPLEX, LIVE, TURN_BASED
from tests.testing.kit import Talk, talking, voice_setup

pytestmark = pytest.mark.virtual_time
TAG = "7f3a"
GREET = {"instructions": "You are a receptionist.\nBegin by greeting the caller: Welcome to Bright Dental."}
LONG = "one two three four five six seven eight nine ten eleven twelve"


async def test_timeline_advances_only_with_input_audio() -> None:
    async with talking([on_start().says("Good morning.", after_ms=1_000)]) as talk:
        await asyncio.sleep(4.0)
        assert not talk.of(p.AudioOut), "the session clock moved without input audio"
        await talk.run(0.9)
        assert not talk.at(p.AudioOut)
        await talk.run(0.9)
        assert talk.spoken() == "Good morning."


async def test_missing_pacer_fails_strict() -> None:
    for strict in (True, False):
        async with talking(strict=strict) as talk:
            await talk.run(0.5)
            await asyncio.sleep(5.5)
            await talk.run(0.1)
        if strict:
            with pytest.raises(AssertionError, match=r"no input audio for 5\.\d s"):
                talk.voice.assert_done()
        else:
            talk.voice.assert_done()
    async with talking() as talk:                            # audio that stops for good is found at the end of the call
        await asyncio.sleep(6.0)
    with pytest.raises(AssertionError, match="no input audio"):
        talk.voice.assert_done()


@pytest.mark.parametrize("like", [LIVE, BIDI, DUPLEX, TURN_BASED])
async def test_cooperative_default_behaviour(like: str) -> None:
    async with talking(like=like, setup=GREET) as talk:
        await talk.run(3.0)
        assert talk.spoken() == "Welcome to Bright Dental.", "it greets when it is told to"
        await talk.run(3.5, saying="hello")
        assert not talk.of(p.WorkCall) and talk.heard("how can I help?"), "small talk needs no backend"
        work = await talk.book()
        assert work.kind == "handoff" and (work.request == "please book me") is talk.caps.work_has_text
        await talk.run(3.0)
        assert talk.heard("Let me check that."), "it says that it hands off"
        await talk.run(3.5, saying="are you still there")
        assert len(talk.of(p.WorkCall)) == 1 and talk.heard("Still working on that one."), "a status question is not new work"
        talk.answer(work)
        await talk.run(3.0)
        assert talk.heard("Friday at three."), "it speaks the answer"
        assert not talk.of(p.OpRejected)
        talk.voice.assert_done()


async def test_cooperative_voice_obeys_directives() -> None:
    async with talking([on_start().says(LONG, after_ms=0)]) as talk:
        await talk.run(1.5)
        talk.link.submit(p.AppendRule("op_1", prompts.stop_order(TAG)))
        await talk.run(1.0)
        cut = talk.voice.truth[0]
        assert cut.interrupted and "seven" not in cut.text
        talk.link.submit(p.AppendFact("op_2", prompts.note(TAG, ["tier is premium"])))
        talk.link.submit(p.AppendRule("op_3", prompts.guide_rule(TAG, "Be brief.")))
        await talk.run(3.0)
        assert len(list(talk.voice.truth)) == 1, "a note and guidance are silent"
        talk.link.submit(p.AppendFact("op_4", prompts.fenced_fact(TAG, "r7", "The slot is open.")))
        talk.link.submit(p.AppendRule("op_5", prompts.pointer(TAG, "r7")))
        await talk.run(3.0)
        talk.link.submit(p.AppendRule("op_6", prompts.reoffer_tell(TAG, "The slot is open.")))
        await talk.run(3.0)
        told = [turn.text for turn in talk.voice.truth[1:]]
        assert told == ["The slot is open."], "said once: the re-offer was not needed"


async def test_obedience_zero_acks_and_ignores() -> None:
    async with talking([on_start().says(LONG, after_ms=0)], obedience=0.0) as talk:
        await talk.run(1.0)
        talk.link.submit(p.AppendRule("op_1", prompts.stop_order(TAG)))
        talk.link.submit(p.AppendRule("op_2", prompts.tell_rule(TAG, "Bring your card.")))
        talk.link.submit(p.RequestSpeech("op_3", "Bring your passport."))
        await talk.run(8.0)
        assert talk.acked == ["op_1", "op_2", "op_3"]
        assert [(turn.text, turn.interrupted) for turn in talk.voice.truth] == [(LONG, False)]
        talk.answer(await talk.book())
        await talk.run(3.0)
        assert talk.heard("Friday at three."), "the result of its own hand-off is no instruction"


async def test_obeys_speaks_directive_text_without_wrapper() -> None:
    texts = {"op_1": prompts.tell_rule(TAG, "Bring your card."), "op_2": prompts.verbatim(TAG, "This call is recorded."),
             "op_3": prompts.reoffer_tell(TAG, "The slot is open.")}
    async with talking([on_tell().obeys(after_ms=100).always()], obedience=0.0) as talk:
        for op_id, text in texts.items():
            talk.link.submit(p.AppendRule(op_id, text))
            await talk.run(3.0)
        assert talk.spoken() == "Bring your card. This call is recorded. The slot is open."


async def test_single_failures_can_be_scripted() -> None:
    rules = [on_caller("book").promises("Sure, one moment."), on_caller("cancel").claims("I have cancelled it."),
             on_tell("card").ignores(), on_silence(4.0).says("Hello?", after_ms=0)]
    async with talking(rules) as talk:
        await talk.run(3.0, saying="please book me")
        await talk.run(3.0, saying="and cancel it")
        talk.link.submit(p.AppendRule("op_1", prompts.tell_rule(TAG, "Bring your card.")))
        await talk.run(5.0)
        assert talk.spoken() == "Sure, one moment. I have cancelled it. Hello?" and not talk.of(p.WorkCall)
        assert talk.acked == ["op_1"]
        talk.voice.assert_done()


async def test_keeps_talking_is_slow_to_yield_with_a_breath() -> None:
    lasted = {}
    for name, rule in (("plain", on_caller("wait").ignores()), ("stubborn", on_caller("wait").keeps_talking(2_000, pause_ms=400))):
        async with talking([on_start().says(LONG, after_ms=0), rule]) as talk:
            await talk.run(0.8)
            start = asyncio.get_running_loop().time()
            await talk.run(5.0, saying="wait please stop")
            sound = [time for time in talk.at(p.AudioOut) if start <= time <= (talk.voice.truth[0].ended_at or 0) + 0.1]
            lasted[name] = sound[-1] - start
            breaths = [b - a for a, b in zip(sound, sound[1:], strict=False) if b - a > 0.1]
            assert [round(breath, 1) for breath in breaths] == ([0.4] if name == "stubborn" else [])
    assert lasted["plain"] < 1.0 < 2.0 <= lasted["stubborn"] < 3.5, f"{lasted}"


async def test_a_backchannel_and_a_cough_do_not_stop_the_voice() -> None:
    async with talking([on_start().says(LONG, after_ms=0)]) as talk:
        await talk.run(1.0)
        await talk.run(1.0, saying="mm-hm")
        fmt = talk.setup.input_format
        for _ in range(20):
            talk.link.push_audio((b"\x70\x17" * fmt.rate + b"")[:fmt.bytes_for(20)])
            await asyncio.sleep(0.02)
        await talk.run(3.0)
        assert [(turn.text, turn.interrupted) for turn in talk.voice.truth] == [(LONG, False)]
        assert not talk.of(p.WorkCall)


async def test_like_is_belief_acts_is_behaviour() -> None:
    request = p.RequestSpeech("op_1", "Bring your card.")
    spoken = {}
    cases: dict[str, dict[str, Any]] = {"reported": {}, "acts": {"acts": {"unprompted_via": "speech"}}}
    for name, options in cases.items():
        async with talking([on_start().says("Hello.", after_ms=0)], quirks="reported", **options) as talk:
            assert talk.voice.row() == model_row("openai", "gpt-live-1.2"), "acts= must not change what the session believes"
            assert talk.voice.row().behaviour.unprompted_via.value == "rule"
            assert talk.link.capabilities == talk.voice.row().capabilities
            await talk.run(2.0)
            talk.link.submit(request)
            await talk.run(4.0)
            assert talk.acked == ["op_1"]
            spoken[name] = talk.heard("Bring your card.")
    assert spoken == {"reported": False, "acts": True}
    for like in (LIVE, BIDI, DUPLEX, TURN_BASED):
        assert ScriptedVoiceModel(like=like).name == like
    assert ScriptedVoiceModel(like="turn-based").name == TURN_BASED
    with pytest.raises(EasyV2VError):
        ScriptedVoiceModel(acts={"unprompted_by": "speech"})
    with pytest.raises(EasyV2VError):
        ScriptedVoiceModel(quirks=["no_such_quirk"])         # type: ignore[list-item]


async def test_strict_fails_on_illegal_op_double_answer_response_to_withdrawn_id_and_speaking_seed() -> None:
    async with talking() as talk:                            # an op that the row does not have
        with pytest.raises(EasyV2VError) as caught:
            talk.link.submit(p.CancelGeneration("op_1"))
        assert caught.value.code == "EASYV2V_E402"
    with pytest.raises(AssertionError, match="CancelGeneration is illegal"):
        talk.voice.assert_done()

    async with talking() as talk:                            # two final answers for one id
        work = await talk.book()
        talk.answer(work)
        with pytest.raises(AssertionError, match="second final answer"):
            talk.answer(work, "Thursday.")
    with pytest.raises(AssertionError, match="second final answer"):
        talk.voice.assert_done()

    async with talking(like=BIDI, faults=[Fault("withdraw_work", ms=500)]) as talk:
        work = await talk.book()
        await talk.run(1.0)
        assert talk.of(p.WorkWithdrawn) == [p.WorkWithdrawn((work.work_id,))]
        with pytest.raises(AssertionError, match="withdrawn id"):
            talk.answer(work)

    model = ScriptedVoiceModel()
    asks = voice_setup(model, seed=(p.SeedTurn("caller", "I need to move it"), p.SeedTurn("app", "Tell the caller hello.")))
    with pytest.raises(EasyV2VError) as caught:
        await model.connect(asks, tap=lambda direction, frame: None, conn=1)
    assert caught.value.code == "EASYV2V_E302"
    with pytest.raises(AssertionError, match="seed ends in a prompt to speak"):
        model.assert_done()


async def test_strict_fails_on_long_appends_unused_rules_and_open_hand_offs() -> None:
    async with talking() as talk:
        with pytest.raises(AssertionError, match="over the limit of 500 tokens"):
            talk.link.submit(p.AppendFact("op_1", "a long word " * 400))
    async with talking([on_caller("never said").says("x")]) as talk:
        await talk.book()
    with pytest.raises(AssertionError) as caught:
        talk.voice.assert_done()
    assert "never used: <Rule caller(never said)" in str(caught.value) and "del_1 was never answered" in str(caught.value)
    async with talking(strict=False) as talk:                # not strict: a real server's reply instead of a failed test
        talk.link.submit(p.AppendFact("op_1", "a long word " * 400))
        await talk.run(1.0)
        assert [event.op_id for event in talk.of(p.OpRejected)] == ["op_1"]


@pytest.mark.parametrize("like", [LIVE, BIDI, DUPLEX, TURN_BASED])
async def test_truth_matches_generated_audio(like: str) -> None:
    rules = [on_start().says(LONG, after_ms=0), on_caller("stop").ignores(), on_caller("hours").says("We open at nine.")]
    async with talking(rules, like=like) as talk:
        await talk.run(1.0)
        await talk.run(2.0, saying="please stop")            # cuts the first utterance
        await talk.run(4.0, saying="your hours")
        first, second = talk.voice.truth
        assert (first.interrupted, second.interrupted) == (True, False)
        assert first.text and LONG.startswith(first.text) and second.text == "We open at nine."
        assert talk.spoken() == f"{first.text} {second.text}"
        assert first.started_at < (first.ended_at or 0) <= second.started_at


async def test_turn_based_row_cancel_and_truncate() -> None:
    async with talking([on_start().says(LONG, after_ms=0)], like=TURN_BASED) as talk:
        await talk.run(0.5)
        generation = talk.of(p.AudioOut)[0].generation
        assert generation is not None
        talk.link.submit(p.CancelGeneration("op_1"))
        talk.link.submit(p.TruncateHistory("op_2", generation, 400))
        await talk.run(2.0)
        assert talk.of(p.GenerationEnded) == [p.GenerationEnded(generation, "interrupted")]
        assert talk.voice.truth[0].interrupted and not talk.heard("twelve")
        assert not talk.of(p.OpRejected) and talk.of(p.ModelIdle)[-1].idle
        talk.link.submit(p.RequestSpeech("op_3", "Bring your card."))
        await talk.run(3.0)
        after = {event.generation for event in talk.of(p.AudioOut)} - {generation}
        assert talk.heard("Bring your card.") and len(after) == 1
        with pytest.raises(AssertionError, match="unknown generation"):
            talk.link.submit(p.TruncateHistory("op_4", "gen_99", 100))


async def test_truncated_text_counts_as_not_told() -> None:
    """The voice forgets what we say was not heard, so a re-offer is spoken."""
    spoken = {}
    for truncated in (True, False):
        async with talking(like=TURN_BASED) as talk:
            talk.link.submit(p.RequestSpeech("op_1", "Bring your card."))
            await talk.run(3.0)
            generation = next(event.generation for event in talk.of(p.AudioOut) if event.generation)
            if truncated:
                talk.link.submit(p.TruncateHistory("op_2", generation, 100))
            talk.link.submit(p.RequestSpeech("op_3", prompts.reoffer_tell(TAG, "Bring your card.")))
            await talk.run(3.0)
            spoken[truncated] = len(talk.voice.truth)
    assert spoken == {True: 2, False: 1}


async def test_burst_and_ahead_delivery_speed() -> None:
    """3.6 s of speech: BURST rows send it burst_x times faster, AHEAD rows up to ahead_ms early, LIVE in real time."""
    async def delivery(**options: Any) -> tuple[float, float]:
        async with talking([on_start().says(LONG, after_ms=0)], **options) as talk:
            await talk.run(6.0)
            assert talk.spoken() == LONG
            sound, text = talk.at(p.AudioOut), talk.at(p.Transcript, who="assistant")
            return sound[-1] - sound[0], text[-1] - sound[0]
    realtime, _ = await delivery(like=LIVE)
    burst, text = await delivery(like=BIDI)
    fast, _ = await delivery(like=BIDI, burst_x=20.0)
    assert 3.5 <= realtime <= 3.7
    assert 0.6 <= burst <= 0.8 and fast <= 0.25, f"{burst} and {fast} s"
    assert text >= 3.3, "the transcript keeps the pace of the speech"
    ahead, text = await delivery(like=DUPLEX)
    little, _ = await delivery(like=DUPLEX, ahead_ms=500)
    assert 0.9 <= ahead <= 1.3 and 2.9 <= little <= 3.3, f"{ahead} and {little} s"
    assert text >= 3.3


async def test_generation_ms_is_the_time_to_the_first_sound() -> None:
    async with talking(generation_ms=1_500) as talk:
        await talk.run(1.0)
        asked = asyncio.get_running_loop().time()
        talk.link.submit(p.AppendRule("op_1", prompts.tell_rule(TAG, "Bring your card.")))
        await talk.run(4.0)
        assert 1.45 <= talk.at(p.AudioOut)[0] - asked <= 1.6


async def test_a_resumed_session_remembers() -> None:
    model = ScriptedVoiceModel(like=DUPLEX, quirks="none", faults=[Fault("drop_link", at_s=5.0)])
    setup = voice_setup(model)
    link = await model.connect(setup, tap=lambda direction, frame: None, conn=1)
    talk = Talk(model, link, setup)
    talk.answer(await talk.book())
    await talk.until(talk.reader.done, limit_s=8.0)
    token = talk.of(p.ResumeToken)[-1].token
    assert model._links[0].lost and vox.decode(b"".join(event.pcm for event in talk.of(p.AudioOut)), setup.output_format)
    again = await model.connect(voice_setup(model, resume_token=token), tap=lambda direction, frame: None, conn=2)
    await again.close()
    with pytest.raises(EasyV2VError):
        await model.connect(voice_setup(model, resume_token="nobody"), tap=lambda direction, frame: None, conn=3)
