"""The scripted voice under pressure: odd audio, repeated words, ended links, late starts, and random calls."""

from __future__ import annotations

import asyncio
import random
from typing import Any

import pytest

from easyv2v.brains.protocol import Answer
from easyv2v.errors import EasyV2VError
from easyv2v.models import protocol as p
from easyv2v.models.capabilities import OutputTiming
from easyv2v.prompts import text as prompts
from easyv2v.testing import vox
from easyv2v.testing.script import Fault, on_caller, on_start, understand
from easyv2v.testing.scripted import ScriptedVoiceModel
from tests.support.build import BIDI, DUPLEX, LIVE, TURN_BASED
from tests.testing.kit import Talk, talking, voice_setup

pytestmark = pytest.mark.virtual_time
TAG = "7f3a"
ROWS = (LIVE, BIDI, DUPLEX, TURN_BASED)
WORDS = "yes no maybe book cancel friday three card please hello wait stop".split()


@pytest.mark.parametrize("like", [LIVE, BIDI])
@pytest.mark.parametrize("chunk_ms", [20, 7, 33])
@pytest.mark.parametrize("offset_ms", [0, 5, 16, 19])
async def test_caller_words_are_heard_wherever_their_frames_lie(like: str, chunk_ms: int, offset_ms: int) -> None:
    """The uplink need not cut its audio where the speech's own 20 ms frames begin."""
    async with talking([on_caller("hours").says("We open at nine.")], like=like) as talk:
        fmt = talk.setup.input_format
        pcm = bytes(fmt.bytes_for(offset_ms)) + vox.encode("what are your hours hours", fmt) + bytes(fmt.bytes_for(4_000))
        size = fmt.bytes_for(chunk_ms)
        for at in range(0, len(pcm), size):
            talk.link.push_audio(pcm[at:at + size])
            await asyncio.sleep(chunk_ms / 1000)
        assert talk.said("caller") == "what are your hours hours", "each word once, a repeated word twice"
        assert talk.spoken() == "We open at nine."


async def test_the_same_word_in_two_utterances_is_two_words() -> None:
    rules = [on_start().says("Yes.", after_ms=0), on_caller("sure").says("Yes.").always()]
    async with talking(rules) as talk:
        await talk.run(1.5)
        await talk.run(4.0, saying="are you sure")
        await talk.run(4.0, saying="really sure")
        assert [turn.text for turn in talk.voice.truth] == ["Yes.", "Yes.", "Yes."]
        assert talk.spoken() == "Yes. Yes. Yes.", "the audio must hold what truth says was generated"


async def test_audio_and_ops_for_an_ended_link_are_dropped() -> None:
    async with talking(faults=[Fault("drop_link", at_s=0.5)]) as talk:
        await talk.run(1.0)
        assert talk.reader.done()
        link: Any = talk.link
        clock, events = link.ms, len(talk.events)
        for _ in range(200):
            talk.link.push_audio(bytes(talk.setup.input_format.bytes_for(20)))
        talk.link.submit(p.AppendFact("op_1", "x"))
        await asyncio.sleep(1.0)
        await talk.link.close()
        assert (link.ms, len(talk.events), talk.voice.ops) == (clock, events, ()), "an ended link does nothing more"
        assert len(link._input) + sum(map(len, link._lane)) < talk.setup.input_format.bytes_for(40), "and keeps no audio"
    talk.voice.assert_done()


async def test_a_start_ack_past_the_timeout_is_e301() -> None:
    model = ScriptedVoiceModel(faults=[Fault("slow_start", ms=20_000)])
    began = asyncio.get_running_loop().time()
    with pytest.raises(EasyV2VError) as caught:
        await model.connect(voice_setup(model), tap=lambda direction, frame: None, conn=1)
    assert caught.value.code == "EASYV2V_E301" and asyncio.get_running_loop().time() - began == pytest.approx(12.0)
    link = await model.connect(voice_setup(model), tap=lambda direction, frame: None, conn=2)       # the fault is spent
    await link.close()


async def test_a_cancelled_connect_leaves_no_link() -> None:
    model = ScriptedVoiceModel(faults=[Fault("slow_start", ms=5_000)])
    connecting = asyncio.create_task(model.connect(voice_setup(model), tap=lambda direction, frame: None, conn=1))
    await asyncio.sleep(1.0)
    connecting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await connecting
    model.assert_done()
    assert model.truth == () and model.ops == ()


@pytest.mark.parametrize("like", [BIDI, TURN_BASED])
async def test_a_fenced_note_and_its_pointer_in_one_message_are_spoken(like: str) -> None:
    """What lower() sends for untrusted words on a wire whose requests share the caller's role."""
    text = f"{prompts.fenced_fact(TAG, 'r7', 'The slot is open.')}\n{prompts.pointer(TAG, 'r7')}"
    heard = understand(text)
    assert (heard.kind, heard.text, heard.backend, heard.raw) == ("tell", "The slot is open.", True, text)
    answer = prompts.answer_envelope("t3", Answer("Friday is free."), max_tokens=400)
    both = understand(f"{prompts.fenced_fact(TAG, 'r8', answer)}\n{prompts.pointer(TAG, 'r8')}")
    assert (both.kind, both.text, both.task) == ("answer", "Friday is free.", "t3")
    other = understand(f"{prompts.fenced_fact(TAG, 'r7', 'The slot is open.')}\n{prompts.pointer(TAG, 'r9')}")
    assert (other.kind, other.text, other.rid) == ("tell", "", "r9"), "a pointer to another note is only a pointer"
    async with talking(like=like) as talk:
        await talk.run(0.5)
        talk.link.submit(p.RequestSpeech("op_1", text))
        await talk.run(4.0)
        assert talk.spoken() == "The slot is open."


async def test_a_spoken_update_is_a_sentence_of_three_words_or_more() -> None:
    """The session checks it with any_speech(), which wants three words."""
    async with talking([on_caller("book").hands_off(ack=None)]) as talk:
        work = await talk.book()
        talk.link.submit(p.RequestSpeech("op_1", prompts.status("t1", ""), work_id=work.work_id))
        await talk.run(4.0)
        talk.link.submit(p.RequestSpeech("op_2", prompts.status("t1", "checking the calendar"), work_id=work.work_id))
        await talk.run(4.0)
        said = [turn.text for turn in talk.voice.truth]
        assert said == ["Still working on that.", "Still working: checking the calendar."]
        assert all(len(text.split()) >= 3 for text in said)


def test_a_script_that_the_row_cannot_play_is_refused() -> None:
    with pytest.raises(ValueError, match="calls no tools"):
        ScriptedVoiceModel([on_caller("book").calls("find_slots")], like=LIVE)
    ScriptedVoiceModel([on_caller("book").calls("find_slots")], like=BIDI)
    for share in (-0.1, 1.5):
        with pytest.raises(ValueError, match="obedience"):
            ScriptedVoiceModel(obedience=share)


async def test_a_failure_inside_the_voice_fails_the_test() -> None:
    """Its clock runs in loop callbacks, where an exception is only logged."""
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: None)
    async with talking(strict=False) as talk:
        link: Any = talk.link
        link._watch = lambda: 1 / 0
        await talk.run(0.1)
    with pytest.raises(AssertionError, match="the scripted voice broke at 0.02 s: ZeroDivisionError"):
        talk.voice.assert_done()


def _words(rng: random.Random) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 6)))


async def _random_call(talk: Talk, rng: random.Random) -> list[str]:
    """A call in which caller, session and agent do legal and illegal things in any order. Returns the ops to be acked."""
    owed: list[str] = []
    answered: set[str] = set()
    for number in range(rng.randint(5, 25)):
        act = rng.choice(["say", "say", "quiet", "op", "op", "answer"])
        if act == "quiet":
            await talk.run(rng.choice([0.1, 0.5, 2.0, 4.0]))
        elif act == "say":
            await talk.run(rng.choice([0.3, 1.0, 2.5]), saying=_words(rng) + rng.choice(["", " book", " hello"]))
        elif act == "answer":
            gone = {work_id for event in talk.of(p.WorkWithdrawn) for work_id in event.work_ids}
            waiting = [work for work in talk.of(p.WorkCall) if work.work_id not in answered | gone]
            if waiting:
                work = rng.choice(waiting)
                answered.add(work.work_id)
                form: Any = rng.choice(["spoken", "spoken", "silent"])
                talk.link.submit(p.AnswerWork(f"op_{number}", work.work_id, _words(rng), form, name=work.tool))
        else:
            text, op_id = _words(rng), f"op_{number}"
            generations = [event.generation for event in talk.of(p.AudioOut) if event.generation]
            ops: list[p.ModelOp] = [
                p.AppendRule(op_id, prompts.tell_rule(TAG, text)), p.AppendRule(op_id, prompts.stop_order(TAG)),
                p.AppendFact(op_id, prompts.note(TAG, [text])), p.RequestSpeech(op_id, text),
                p.RequestSpeech(op_id, text, interrupt=True), p.CancelGeneration(op_id), p.ReplaceInstructions(op_id, text),
                p.TruncateHistory(op_id, generations[-1] if generations else "gen_0", 100)]
            op = rng.choice(ops)
            channel = {p.AppendRule: talk.caps.append_rule, p.AppendFact: talk.caps.append_fact,
                       p.RequestSpeech: talk.caps.request_speech}.get(type(op))
            try:
                talk.link.submit(op)
            except EasyV2VError as refused:
                assert refused.code == "EASYV2V_E402", f"{op}: {refused.code}"
                assert op not in talk.voice.ops, "an op that raised E402 was taken all the same"
            else:
                owed += [op_id] if channel is not None and channel.acked else []
    await talk.run(12.0)
    return owed


@pytest.mark.parametrize("like", ROWS)
async def test_random_calls_keep_the_protocol(like: str) -> None:
    """25 seeded calls per row. Whatever happens, the link keeps the rules of 5.2 and truth equals the audio."""
    for seed in range(25):
        rng = random.Random(f"{like}-{seed}")
        rules = [on_caller("book").hands_off(ack=rng.choice([None, "Let me check that."])).always(),
                 on_caller("hello").says(_words(rng)).always()]
        options: dict[str, Any] = {"quirks": rng.choice(["none", "reported"]), "obedience": rng.choice([1.0, 1.0, 0.5, 0.0]),
                                   "seed": seed, "strict": False}
        async with talking(rules, like=like, **options) as talk:
            owed = await _random_call(talk, rng)
            caps, events, where = talk.caps, talk.events, f"{like}, seed {seed}"
            truth = talk.voice.truth
            assert talk.spoken() == " ".join(turn.text for turn in truth if turn.text), where
            assert all(turn.started_at <= (turn.ended_at or 0) for turn in truth), where
            assert all(a.started_at <= b.started_at for a, b in zip(truth, truth[1:], strict=False)), where
            idle = [event.idle for event in talk.of(p.ModelIdle)]
            if caps.reports_idle:
                assert all(a != b for a, b in zip(idle, idle[1:], strict=False)) and not (idle and idle[0]), f"{where}: {idle}"
            else:
                assert idle == [], where
            acks = [event.op_id for event in events if isinstance(event, p.OpAcked | p.OpRejected)]
            assert len(acks) == len(set(acks)) and set(owed) <= set(acks), f"{where}: owed {owed}, came {acks}"
            calls = [event.work_id for event in talk.of(p.WorkCall)]
            assert len(calls) == len(set(calls)), where
            loud = [(index, event.generation) for index, event in enumerate(events)
                    if isinstance(event, p.AudioOut) and event.rms > 0.01]
            if not caps.provider_segments:
                assert not talk.of(p.GenerationEnded) and all(event.generation is None for event in talk.of(p.AudioOut)), where
            else:
                order = [generation for _, generation in loud]
                seen = list(dict.fromkeys(order))
                assert None not in seen and order == sorted(order, key=seen.index), f"{where}: generations {seen}"
                assert [int(str(name).rpartition("_")[2]) for name in seen] == sorted(
                    int(str(name).rpartition("_")[2]) for name in seen), where
                ends = {event.generation: index for index, event in enumerate(events)
                        if isinstance(event, p.GenerationEnded) and event.reason == "interrupted"}
                assert set(seen) <= {event.generation for event in talk.of(p.GenerationEnded)}, f"{where}: no end reported"
                assert not [1 for index, generation in loud if generation in ends and index > ends[generation]], (
                    f"{where}: audio of a generation after it was reported interrupted")
            if caps.output_timing is not OutputTiming.BURST:                 # a continuous stream: as long as the input
                sent = sum(event.samples for event in talk.of(p.AudioOut)) * 1000 / talk.setup.output_format.rate
                link: Any = talk.link
                assert 0 <= sent - link.ms <= 2_500 + 20, f"{where}: {sent} ms out for {link.ms} ms in"
        assert len(talk.of(p.Disconnected)) == 1 and isinstance(events[-1], p.Disconnected), where


@pytest.mark.parametrize(("asked", "answered"), [("is it done yet", True), ("please book me", False)])
async def test_a_spoken_line_answers_only_a_hand_off_that_asks_for_the_status(asked: str, answered: bool) -> None:
    """A status question is closed with a status line (6.6 step 4). Any other hand-off still waits for its final answer."""
    async with talking([on_caller("").hands_off(ack=None).always()]) as talk:
        work = await talk.book()
        await talk.run(3.0, saying=asked)
        await talk.until(lambda: len(talk.of(p.WorkCall)) == 2, what="the second hand-off")
        second = talk.of(p.WorkCall)[1]
        talk.link.submit(p.RequestSpeech("op_1", prompts.status("t1", "booking"), work_id=second.work_id))
        await talk.run(4.0)
        assert talk.heard("Still working: booking.")
        talk.answer(work)
        await talk.run(4.0)
    if answered:
        talk.voice.assert_done()
    else:
        with pytest.raises(AssertionError, match=f"hand-off {second.work_id} was never answered"):
            talk.voice.assert_done()


async def test_a_rejected_status_line_answers_nothing() -> None:
    rules = [on_caller("done").hands_off(ack=None)]
    async with talking(rules, faults=[Fault("reject_op")]) as talk:
        await talk.run(3.0, saying="is it done yet")
        work = talk.of(p.WorkCall)[0]
        talk.link.submit(p.RequestSpeech("op_1", prompts.status("t1", "booking"), work_id=work.work_id))
        await talk.run(2.0)
        assert [event.op_id for event in talk.of(p.OpRejected)] == ["op_1"]
        with pytest.raises(AssertionError, match="never answered"):
            talk.voice.assert_done()
        talk.answer(work)                                    # its one close is still possible
        await talk.run(2.0)
    talk.voice.assert_done()
