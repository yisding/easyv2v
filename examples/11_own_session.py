"""Own the Session: your event loop, your transport, and every event of the call.

    export OPENAI_API_KEY=... && python examples/11_own_session.py      # needs easyv2v[local] and a headset
    python examples/11_own_session.py --scripted                        # no key: a scripted voice and caller
"""

import asyncio
import sys

from easyv2v import Session
from easyv2v.events import AnswerTold, TaskChanged
from easyv2v.models.protocol import VoiceModel
from easyv2v.transports import LocalTransport
from easyv2v.transports.protocol import Transport


async def support(request: str) -> str:
    """Your agent: text in, text out."""
    return "Order seven was delivered on Tuesday."


async def run_call(model: VoiceModel | str, transport: Transport, journal: bool = True) -> None:
    async with Session(model=model, transport=transport, instructions="You are the voice of Acme support.", agent=support,
                       agent_can=["look up orders"], conversation_id="customer-81",      # the agent's memory key
                       journal=journal) as s:
        s.on(caller_said=lambda text: print("caller:", text))
        s.subscribe(TaskChanged, lambda e: print("task:", e.task.id, e.task.status))
        s.subscribe(AnswerTold, lambda e: print("told:", e.task_id, e.told))
        s.facts.set("tier", "premium", share=True)         # share=True: the voice and the agent see it
        report = await s.wait_closed()
    print("ended:", report.reason)
    if report.latency.answer.p50_ms is not None:           # None: there was no answer to measure
        print(f"answer p50: {report.latency.answer.p50_ms:.0f} ms, handed over: {report.handoffs.delegated}")


async def scripted() -> None:
    from easyv2v.testing import Caller, ScriptedVoiceModel

    async def talk() -> None:
        await caller.says("Where is order seven?")
        await caller.hears("delivered on Tuesday")
        await caller.quiet(for_s=2.0)
        await caller.hangs_up()

    caller = Caller()
    await asyncio.gather(run_call(ScriptedVoiceModel(), caller.transport, journal=False), talk())


if __name__ == "__main__":
    if "--scripted" in sys.argv:
        from easyv2v.testing.loop import VirtualTimeLoop

        with asyncio.Runner(loop_factory=VirtualTimeLoop) as runner:       # its clock jumps, so the call takes no time
            runner.run(scripted())
    else:
        asyncio.run(run_call("openai/gpt-live-1.2", LocalTransport(echo="headset")))
