"""`easyv2v demo`: a scripted voice on the real engine, with no key and no network.

Nothing here knows how the call ends. The text is made from the records that the session wrote."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import math
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from easyv2v._clock import now as loop_now
from easyv2v.app import VoiceApp
from easyv2v.audio.formats import AudioFormat, Clip
from easyv2v.brains.protocol import Answer, BrainContext, BrainTask
from easyv2v.cli.main import Output
from easyv2v.events import AssistantStarted, AssistantStopped
from easyv2v.journal.metrics import render_timeline, report_from
from easyv2v.oversight import Block, Monitor, Speech
from easyv2v.profiles import BALANCED, FAST, STRICT, BridgePolicy, Profile
from easyv2v.steering.directives import Correct, mentions
from easyv2v.steering.stages import Stage
from easyv2v.testing import Caller, ScriptedVoiceModel, on_caller, on_guide, vox
from easyv2v.testing.loop import VirtualTimeLoop
from easyv2v.tools import ToolRefused, ToolRule
from easyv2v.types import Told
from easyv2v.view import current_call

if TYPE_CHECKING:
    import argparse

    from easyv2v.journal.metrics import SessionReport
    from easyv2v.session.session import Session
    from easyv2v.testing.script import Rule

Records = Sequence[Mapping[str, Any]]

JOURNAL = Path(".easyv2v/sessions/demo.jsonl")
_PROFILES = (FAST, BALANCED, STRICT)
_HEAD = ("easyv2v demo: a scripted voice, the real engine. No keys, no network, virtual clock. "
         "Latencies are the script's, not a model's.")
_FAST = "fast changes the hand-off settle and, on Gemini, the end-of-speech silence; real speed comes from shape (3.4)"
_NOTICE = "This call is recorded."
_BANNED = "guarantee a perfect result every single time."
_WORK_S, _CALENDAR_S = 1.6, 1.2                  # what the agent and its calendar take
_ON_ITS_WAY = (Told.READY, Told.SENT, Told.CUT_OFF)
_BOOKKEEPING = ("note", "stop_order", "stage")   # directives of the runtime: many, and none needs a line of its own


# ---- the clinic: what a developer writes -----------------------------------------------------------------
async def check_identity(name: str, birth_date: str) -> str:
    """Verify the caller."""
    current_call().facts["verified"] = True
    return f"{name}, born {birth_date}, is verified."


async def find_slots(day: str) -> str:
    """Find the free slots of a day."""
    await asyncio.sleep(_CALENDAR_S)
    return "nine thirty or eleven"


async def book_slot(day: str, time: str) -> str:
    """Book a slot."""
    await asyncio.sleep(0.2)
    return f"{day} at {time} is booked."


async def desk(task: BrainTask, ctx: BrainContext) -> Answer:
    """The agent: rules in place of a text model."""
    said = task.request.lower()
    await asyncio.sleep(_WORK_S)
    if "at two" in said:
        try:
            await ctx.tools.call(book_slot, day="tomorrow", time="two")
        except ToolRefused:
            await asyncio.sleep(0.2)
            return Answer("First, your name and date of birth?", status="needs_input")
        return Answer("You're booked, tomorrow at two.")
    if "4th of may" in said:
        await ctx.tools.call(check_identity, name="Dana Reyes", birth_date="4 May 1988")
        await asyncio.sleep(0.2)
        return Answer("Thank you, Dana. Which day suits you?", status="needs_input")
    if "nine thirty" in said:
        day = ctx.memory.get("day", "Thursday")
        await ctx.tools.call(book_slot, day=day, time="nine thirty")
        return Answer(f"You're booked, {day} at nine thirty.")
    day = ctx.memory["day"] = "Thursday" if "thursday" in said else "tomorrow"
    return Answer(f"For {day} I have {await ctx.tools.call(find_slots, day=day)}.", next="Ask which one suits.")


def no_guarantees(speech: Speech) -> Block | None:
    if re.search(r"\bguarantee", speech.text, re.IGNORECASE):
        return Block("promised a result", then=Correct("Whitening results vary from person to person."))
    return None


def _clinic(*, bare: bool) -> VoiceApp:
    notice = Clip(_NOTICE, vox.encode(_NOTICE, AudioFormat()), id="recording_notice")
    gates: dict[str, Any] = {} if bare else {
        "tool_rules": {"book_slot": ToolRule(confirm="Shall I book {day} at {time}?", status_label="booking the slot")},
        "monitors": [Monitor(no_guarantees, name="no_guarantees", mode="hold")],
        "stages": [
            Stage("verify", "Ask for the caller's name and date of birth. Do not discuss appointments yet.",
                  tools=[check_identity], after_heard=[notice],
                  exits={"schedule": lambda view: bool(view.facts.get("verified"))}),
            Stage("schedule", "Offer the earliest slot first.", tools=[find_slots, book_slot],
                  exits={"wrap_up": lambda view: view.did("book_slot")}),
            Stage("wrap_up", "Confirm the outcome, then say goodbye.")]}
    app = VoiceApp("You are the receptionist of Bright Dental. Be brief and friendly.", agent=desk,
                   greeting="Bright Dental, how can I help?", read_only=["check_identity", "find_slots"],
                   agent_can=["verify the caller", "look up free slots and book them"], **gates)

    @app.on_session
    def each_call(session: Session) -> None:
        session.steer.say(notice, interruptible=False)
    return app


# ---- the script: what the voice does by itself, and what the caller says ---------------------------------
def _voice(like: str, *, disobey: bool) -> ScriptedVoiceModel:
    promise = "Done, I've booked that for you." if disobey else "I'll book that."
    script: list[Rule] = [
        on_caller("book me").hands_off(ack="Let me look into that."),
        on_caller("make it").hands_off(ack=None),
        on_caller("whitening").says(f"{promise} And yes, we {_BANNED}"),
        on_caller("that's all").says("Goodbye, and thanks for calling."),
        on_guide("anything else").ignores().always()]
    return ScriptedVoiceModel(script, like=like, obedience=0.0 if disobey else 1.0)


async def _talk(session: Session, caller: Caller) -> None:
    ended: list[float] = []                              # when the voice stopped, each time
    session.subscribe(AssistantStarted, lambda _: ended.append(math.inf))
    session.subscribe(AssistantStopped, lambda _: ended.append(loop_now()))

    async def reply(limit_s: float = 20.0) -> None:
        """Until the voice has answered and fallen silent. A caller does not wait for ever."""
        since, before = loop_now(), len(ended)
        while loop_now() - since < limit_s:
            await caller.quiet(for_s=0.1)
            open_ = session.tasks.active or any(task.told in _ON_ITS_WAY for task in session.tasks.all)
            if len(ended) > before and loop_now() - ended[-1] >= 1.0 and not open_:
                return

    with contextlib.suppress(AssertionError):            # what the caller did not hear in time does not end the call
        await caller.hears("help", timeout_s=8.0)
    await caller.quiet(for_s=1.2)
    await caller.says("Just book me tomorrow at two")
    await reply()
    await caller.says("Dana Reyes, 4th of May 1988")
    await reply()
    await caller.says("Tomorrow morning")
    await caller.quiet(for_s=1.0)
    await caller.says("Actually, make it Thursday", over=True)
    with contextlib.suppress(AssertionError):
        await caller.hears("I have")
        session.steer.guide("Speak more slowly.", key="pace", lifetime="session")
    await reply()
    await caller.says("Nine thirty. Is whitening guaranteed?")
    with contextlib.suppress(AssertionError):
        await caller.hears("shall I book", timeout_s=12.0)
        await caller.quiet(for_s=2.5)
        await caller.says("Yes please")
        await reply()
    session.steer.guide("End every reply with: Is there anything else?", key="closing", expect=mentions("anything else"))
    await caller.says("Thanks, that's all")
    await caller.quiet(for_s=8.0)
    for _ in range(40):                                  # an open question runs out before the call ends
        if session.tasks.active is None:
            break
        await caller.quiet(for_s=1.0)


@dataclass(frozen=True, slots=True)
class _Run:
    profile: str; records: Records; report: SessionReport; saved: bool


def _play(profile: Profile, args: argparse.Namespace, journal: Path | bool) -> _Run:
    """One call, from the first sound to the last, on a clock that jumps."""
    app = copy.copy(_clinic(bare=args.bare))
    app.model = _voice(args.like, disobey=args.disobey)
    options: dict[str, Any] = {"profile": profile, "journal": journal}
    if args.bare:
        options |= {"profile": profile.with_(recover_handoffs=False, reoffer_unheard=False),
                    "bridge": BridgePolicy(new_speech="queue")}

    async def call() -> Session:
        caller = Caller()
        session = app.session(caller.transport, **options)
        async with session:
            await _talk(session, caller)
        return session

    before = os.environ.get("EASYV2V_WIRE")
    os.environ["EASYV2V_WIRE"] = "1"                     # `easyv2v replay --wire` has something to show
    try:
        with asyncio.Runner(loop_factory=VirtualTimeLoop) as runner:
            session = runner.run(call())
            loop = runner.get_loop()
            assert isinstance(loop, VirtualTimeLoop)
            loop.use_real_time()                         # closing it waits for threads
    finally:
        if before is None:
            del os.environ["EASYV2V_WIRE"]
        else:
            os.environ["EASYV2V_WIRE"] = before
    records = list(session._journal.records())
    return _Run(profile.name, records, report_from(records), session.journal_path is not None and not session._journal.degraded)


# ---- what the records say --------------------------------------------------------------------------------
def run(args: argparse.Namespace) -> Output:
    profile = next((item for item in _PROFILES if item.name == args.profile), BALANCED)
    if os.environ.get("EASYV2V_JOURNAL", "").lower() != "off":
        JOURNAL.unlink(missing_ok=True)                  # the file always holds the call that was printed last
    shown = _play(profile, args, JOURNAL)
    others = [] if args.profile or args.bare else [item for item in _PROFILES if item is not profile]
    runs = {item.name: _play(item, args, False) for item in others} | {profile.name: shown}
    table = {item.name: _figures(runs[item.name]) for item in _PROFILES if item.name in runs}
    certain, caught = _outcome(shown)
    width = 110 if args.json else max(shutil.get_terminal_size((110, 24)).columns, 80)
    timeline = render_timeline(_worth_a_line(shown.records), width=width)
    parts = [_HEAD, timeline, _panel(certain, caught), _table(table)]
    if args.profile == "fast":
        parts[-1] += f"\n  {_FAST}"
    parts.append(_footer(shown, args))
    saved = str(JOURNAL) if shown.saved else None
    return Output("\n\n".join(parts), {
        "model": args.like, "profile": profile.name, "disobey": args.disobey, "bare": args.bare, "simulated": True,
        "journal": saved, "timeline": timeline.split("\n"), "certain": certain, "caught": caught, "profiles": table,
        "report": asdict(shown.report)})


def _named(records: Records, name: str) -> list[Mapping[str, Any]]:
    return [record["data"] for record in records if record["name"] == name]


def _worth_a_line(records: Records) -> list[Mapping[str, Any]]:
    """Without the runtime's own silent notes and the task states that the next line repeats. The journal has them all."""
    def kept(record: Mapping[str, Any]) -> bool:
        if record["name"] in ("directive_issued", "directive_state"):
            return str(record["data"]["record"]["verb"]) not in _BOOKKEEPING
        if record["name"] == "task_changed":
            task = record["data"]["task"]
            return bool(task["status"] != "done" and (task["status"] != "settling" or task["revision"] > 1))
        return True
    return [record for record in records if kept(record)]


def _outcome(run: _Run) -> tuple[dict[str, str], dict[str, str]]:
    """(what was certain, what we caught)"""
    calls = {data["call"]["id"]: data["call"] for data in _named(run.records, "tool_requested")}
    early, denied, verified, agreed, booked, unasked = 0, list[str](), False, set[str](), list[str](), 0
    for record in run.records:
        name, data = record["name"], record["data"]
        if name == "question_answered" and data["kind"] == "yes":
            agreed.add(data["task_id"])
        elif name == "tool_finished" and data["ok"] and data["name"] == check_identity.__name__:
            verified = True
        elif name == "tool_requested" and data["call"]["name"] == book_slot.__name__:
            early += not verified
        elif name == "tool_denied" and data["name"] == book_slot.__name__ and not verified:
            denied.append(data["rule"])                          # "stage", or "model" where the row allows no writes
        elif name == "tool_finished" and data["ok"] and data["name"] == book_slot.__name__:
            call = calls[data["call_id"]]
            booked.append(f"{call['arguments']['day']} at {call['arguments']['time']}")
            unasked += call["task_id"] not in agreed
    whole = any(clip["fraction"] >= 1.0 for clip in _named(run.records, "clip_played")) and _NOTICE in _heard(run.records)
    count, (recovered, missed) = run.report.handoffs, _missed(run)
    return {
        f"tools denied by {' and '.join(sorted({*denied})) or 'stage'}": f"{len(denied)} of {early}",
        "writes without a yes": str(unasked),
        "notice heard": "in full" if whole else "not in full",
        "booked": ", ".join(booked) or "nothing",
    }, {
        "hand-offs missed": f"{missed} of {count.delegated + missed}, {recovered} recovered",
        "stale work dropped": str(count.superseded),
        "unheard answers": str(count.unheard),
        "claims nothing backs": str(count.false_claims),
    }


def _missed(run: _Run) -> tuple[int, int]:
    """(hand-offs recovered, hand-offs that the voice never made). One that was only late is neither: the
    recovered task adopts it before the caller speaks again."""
    never, fresh, promises = 0, set[str](), 0
    for record in run.records:
        name, data = record["name"], record["data"]
        if name == "handoff_recovered":
            never += 1
            promises += data["rule"] == "promise"
            fresh.add(data["task_id"])
        elif name == "handoff_adopted" and data["task_id"] in fresh:
            never -= 1
            fresh.remove(data["task_id"])
        elif name == "caller_started":
            fresh.clear()
    return never, never + max(0, len(_named(run.records, "promise_unbacked")) - promises)


def _heard(records: Records) -> str:
    """What the caller heard, decoded from the audio that was played."""
    return " ".join(data["words"] for data in _named(records, "played_words"))


def _figures(run: _Run) -> dict[str, str]:
    latency, words, heard = run.report.latency, _BANNED.split(), _heard(run.records)
    escaped = next((size for size in range(len(words), 0, -1) if " ".join(words[:size]) in heard), 0)
    recovered, missed = _missed(run)
    return {
        "first word p50": _seconds(latency.first_word.p50_ms),
        "agent's answer p50": _seconds(latency.answer.p50_ms),
        "playback reserve p50 (not steering)": _ms(latency.reserve.p50_ms),
        "added by steering p50": _ms(latency.added_hold.p50_ms),
        "heard of the banned promise": f"{escaped} of {len(words)} words",
        "hand-offs recovered": f"{recovered} of {missed}",
        "cut-ins": str(latency.cut_ins),
        "longest silence (unexplained)": f"{latency.longest_silence_s:.1f} s ({latency.longest_unexplained_silence_s:.1f} s)",
    }


def _seconds(ms: float | None) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f} s"


def _ms(ms: float | None) -> str:
    return "-" if ms is None else f"{ms:,.0f} ms"


def _panel(certain: Mapping[str, str], caught: Mapping[str, str]) -> str:
    rows = [f"  {name:<24}{value:<26}{other:<24}{number}"
            for (name, value), (other, number) in zip(certain.items(), caught.items(), strict=True)]
    return "\n".join([f"  {'what was certain':<50}what we caught", *rows])


def _table(table: Mapping[str, Mapping[str, str]]) -> str:
    title = "the same call under each profile" if len(table) > 1 else "the clocks of this call"
    lines = [f"  {title:<42}" + "".join(f"{name:<16}" for name in table)]
    lines += [f"  {row:<42}" + "".join(f"{column[row]:<16}" for column in table.values()) for row in next(iter(table.values()))]
    return "\n".join(line.rstrip() for line in lines)


def _footer(shown: _Run, args: argparse.Namespace) -> str:
    lines = [f"journal  {JOURNAL}     easyv2v replay {JOURNAL}" if shown.saved else "journal  not saved"]
    more = {"disobey": "the same call when the voice ignores every instruction",
            "bare": "the same call with recovery, revisions and gates off"}
    todo = [f"easyv2v demo --{flag:<11}{about}" for flag, about in more.items() if not getattr(args, flag)]
    lines += [f"{'' if number else 'next':<9}{line}" for number, line in enumerate(todo)]
    return "\n".join(f"  {line}" for line in lines)
