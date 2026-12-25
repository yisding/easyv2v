"""What a check proves and what it costs when it fails, in whole calls."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from easyv2v import Answer, Guide, Monitor, Note, tool
from easyv2v.events import Problem
from easyv2v.profiles import STRICT
from easyv2v.steering.receipts import ReceiptState
from easyv2v.testing import Call as Use, Fault, ScriptedBrain, ScriptedVoiceModel, on_caller, on_tell
from tests.e2e._kit2 import BIDI, LIVE, TURN_BASED, calling

pytestmark = pytest.mark.virtual_time


@pytest.mark.parametrize("like", [LIVE, BIDI, TURN_BASED])
@pytest.mark.parametrize("reply, runs", [("yes, cancel it", True), ("okay, cancel it", True), ("yes, please cancel the order", True),
                                         ("cancel it", False), ("no, don't cancel it", False), ("never mind", False)])
async def test_a_yes_may_name_what_is_cancelled(like: str, reply: str, runs: bool, tmp_path: Path) -> None:
    done: list[int] = []

    @tool(effect="irreversible", confirm="Shall I cancel order {order}?")
    async def cancel_order(order: int) -> str:
        """Cancel an order."""
        done.append(order)
        return "cancelled"

    brain = ScriptedBrain(Use("cancel_order", order=7), Answer("That request is closed."))
    async with calling(tmp_path, ScriptedVoiceModel(like=like), agent=brain, tools=[cancel_order], checked=False) as call:
        await call.caller.says("please close my order")
        await call.caller.hears("order 7")
        await call.caller.quiet(for_s=0.5)
        await call.caller.says(reply)
        await call.caller.quiet(for_s=8.0)
    assert done == ([7] if runs else [])


@pytest.mark.parametrize("like", [LIVE, BIDI])
async def test_a_wrong_value_is_not_observed(like: str, tmp_path: Path) -> None:
    said = "Your order 215 for Dana was approved today."
    async with calling(tmp_path, ScriptedVoiceModel([on_tell("512").says(said).always()], like=like)) as call:
        receipt = call.session.steer.tell("Your order 512 for Dana was approved today.", retry=0)
        await call.until(lambda: receipt.settled, "the end of the receipt")
    assert receipt.state is ReceiptState.FAILED and said in receipt.why


async def _slow(said: object) -> None:
    await asyncio.sleep(5)


def _broken(said: object) -> None:
    raise ValueError("the judge is down")


@pytest.mark.parametrize("like", [LIVE, BIDI])
@pytest.mark.parametrize("check", [_slow, _broken, lambda said: None], ids=["slow", "broken", "works"])
async def test_audio_of_a_failed_check_counts_as_unchecked(like: str, check: Callable[[object], Any], tmp_path: Path) -> None:
    model = ScriptedVoiceModel([on_caller("hello").says("We guarantee delivery on Friday, no question about it.")], like=like)
    async with calling(tmp_path, model, profile=STRICT.with_(hold_timeout="play"),
                       monitors=[Monitor(check, mode="hold", timeout_ms=100, name="judge")]) as call:
        await call.caller.says("hello")
        await call.caller.hears("about it")
        await call.caller.quiet(for_s=2.0)
        unchecked = call.report.latency.released_unchecked_ms
    assert (unchecked > 1_000) == (check in (_slow, _broken)), unchecked


async def test_a_wrong_argument_of_one_action_does_not_cost_the_others(tmp_path: Path) -> None:
    wrong: Any = "stages"

    def watch(said: object) -> list[Guide | Note]:
        return [Guide("Be brief.", lifetime=wrong), Note("the caller said hello")]

    async with calling(tmp_path, ScriptedVoiceModel(), checked=False, monitors=[Monitor(watch, hears="caller")]) as call:
        await call.caller.says("hello")
        await call.caller.quiet(for_s=2.0)
        [problem] = call.events(Problem)
        assert "'stages'" in problem.message
        assert [receipt.text for receipt in call.report.receipts if receipt.verb == "note"] == ["the caller said hello"]


async def test_a_rejected_rule_is_not_in_force(tmp_path: Path) -> None:
    model = ScriptedVoiceModel(faults=[Fault("reject_op", nth=1)])
    async with calling(tmp_path, model) as call:
        first = call.session.steer.guide("Offer no refunds today.", lifetime="session")
        await call.caller.quiet(for_s=3.0)
        assert first.state is ReceiptState.REFUSED and not first.in_force and call.session.view.in_force == ()
        again = call.session.steer.guide("Offer no refunds today.", lifetime="session")
        await call.caller.quiet(for_s=3.0)
        assert again.in_force and again.state is ReceiptState.DELIVERED
    assert not call.sent(text="no longer")                       # nothing to take back: the model never had it
