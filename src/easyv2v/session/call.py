"""The call lifecycle: greeting, idle prompts, limits, clip replay and goodbye (6.11)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from easyv2v import text as words
from easyv2v.audio.formats import Clip
from easyv2v.events import ClipReplayed, GreetingMissed
from easyv2v.prompts import text as wrap
from easyv2v.steering.directives import GreetingLine, IdleLine, Kind, Say, Tell, any_speech, kind_of
from easyv2v.steering.receipts import ReceiptState, Route

if TYPE_CHECKING:
    from easyv2v.events import ToolDenied
    from easyv2v.session.core import Core
    from easyv2v.steering.receipts import Receipt

AFTER_GOODBYE_S = 0.3                              # between the last word of the goodbye and the hang-up
GOODBYE_CAP_S = 12.0                               # a goodbye that is not heard by then is not waited for
FAREWELL_S = 4.0                                   # phones: both said goodbye, and then nothing for this long
MAX_REPLAYS = 2
GOODBYE = "Goodbye!"
_EPS = 1e-9


@dataclass(slots=True)
class _Ending:
    reason: str
    deadline: float
    goodbye: Receipt | None                        # None: only the sentence that is being said is waited for
    quiet_from: float | None = None
    late: bool = False                             # the voice spoke after the goodbye had been given up


class Call:
    def __init__(self, core: Core) -> None:
        self._core = core
        self._over = True                          # nothing is timed before begin()
        # the greeting
        self._greeting: Receipt | None = None      # while nobody has heard anything of it
        self._attempts = 0
        # silence on the line
        self._used_at = 0.0                        # the last time anybody spoke or an agent worked
        self._prompted_at = 0.0
        self._prompts = 0
        # the end
        self._ending: _Ending | None = None
        self._said_bye = {"caller": False, "voice": False}
        self._replays: dict[str, int] = {}

    # ---- the greeting ----
    def begin(self, now: float) -> None:
        core, greeting = self._core, self._core.shell.greeting
        self._over = core.closing
        self._used_at = self._prompted_at = now
        core.arm("call:limit", core.shell.limits.call_s)
        if greeting is None:
            return
        self._attempts = 1
        if isinstance(greeting, str):              # what to say, in the voice's own words
            enough = any_speech(min_words=min(3, max(1, len(greeting.split()))))
            self._greeting = core.issue(GreetingLine(greeting, key="greeting", expect=enough, source="runtime"))
            core.arm("call:greeting", core.parts.row.behaviour.greeting_deadline_s.value)
        else:
            line = Say(greeting) if isinstance(greeting, Clip) else greeting
            self._greeting = core.issue(replace(line, key=line.key or "greeting", source="runtime"))

    def _greet_again(self, now: float) -> None:
        """No sound within the deadline: once more, then our own audio, then the event."""
        core, receipt, greeting = self._core, self._greeting, self._core.shell.greeting
        if receipt is None or not isinstance(greeting, str):
            return
        wait: float = core.parts.row.behaviour.greeting_deadline_s.value
        if receipt.state is ReceiptState.HELD:     # it has not even left
            core.arm("call:greeting", wait)
            return
        if self._attempts == 1 and receipt.plan.route is not Route.LOCAL:
            self._attempts = 2
            if receipt.settled:
                self._greeting = core.issue(replace(receipt.directive, when="now"))
            else:
                core.parts.verifier.cancel(receipt.id)
                core.parts.receipts.retry(receipt.id, now)
                core.offer(receipt, now, at_once=True)
            core.arm("call:greeting", wait)
            return
        self._greeting = None
        if not receipt.settled:
            core.parts.receipts.close(receipt.id, ReceiptState.EXPIRED, "the voice did not greet the caller in time", now)
        if core.has_speaker:
            core.issue(Say(greeting, key="greeting", source="runtime"))
        else:
            core.emit(GreetingMissed(attempts=self._attempts, cause=receipt.id))

    def _greeting_over(self, *, cancel: bool = False) -> None:
        receipt, self._greeting = self._greeting, None
        if receipt is not None:
            self._core.disarm("call:greeting")
            if cancel and receipt.state is ReceiptState.HELD:
                receipt.withdraw("the caller spoke first")

    # ---- what is heard ----
    def on_voice(self, now: float) -> None:
        greeting = self._greeting
        if greeting is None or isinstance(greeting.directive, Say):
            return
        if greeting.timing.sent is not None or greeting.plan.route is Route.LOCAL:       # else this is something else
            self._greeting_over()

    def on_caller_voice(self, speaking: bool, now: float) -> None:
        self._used_at = now

    def on_caller_text(self, so_far: str, small: bool, now: float) -> None:
        self._used_at = now
        if small:
            return
        self._prompts = 0
        self._greeting_over(cancel=True)
        if self._ending is not None and not words.farewell(so_far, self._core.shell.language):
            ending, self._ending = self._ending, None        # they have something else to say
            if ending.goodbye is not None and ending.goodbye.state is ReceiptState.HELD:
                ending.goodbye.withdraw("the caller went on talking")

    def on_caller_said(self, text: str, now: float) -> None:
        self._said_bye["caller"] = words.farewell(text, self._core.shell.language)

    def on_assistant_said(self, text: str, now: float) -> None:
        self._said_bye["voice"] = words.farewell(text, self._core.shell.language)

    def on_receipt(self, receipt: Receipt, now: float) -> None:
        if receipt is self._greeting and receipt.state is ReceiptState.SENT and isinstance(receipt.directive, GreetingLine):
            self._core.arm("call:greeting", self._core.parts.row.behaviour.greeting_deadline_s.value)      # from when it left
        if receipt is self._greeting and receipt.settled and receipt.plan.route is not Route.LOCAL and (
                kind_of(receipt.directive) is Kind.SAY or receipt.proven or receipt.state in (
                    ReceiptState.CANCELLED, ReceiptState.LOST)):
            self._greeting_over()

    def on_link(self, up: bool, now: float) -> None:
        if not up and self._greeting is not None and not isinstance(self._greeting.directive, Say):
            self._greeting_over(cancel=True)       # never replayed: the seed says not to greet

    # ---- time ----
    def on_timer(self, name: str, now: float) -> None:
        if name == "call:greeting":
            self._greet_again(now)
        elif name == "call:limit" and not self._over:
            self._over = True
            self._core.shell.leave("call_limit")

    def on_tick(self, now: float) -> None:
        core = self._core
        if self._over:
            return
        floor = core.floor()
        busy = floor.caller_talking or floor.voice_audible or floor.work_open
        if busy:
            self._used_at = now
        if self._ending is not None:
            goodbye = self._ending.goodbye
            if goodbye is not None and goodbye.state is ReceiptState.FAILED and floor.voice_audible:
                self._ending.late = True
            self._watch_goodbye(self._ending, busy=floor.caller_talking or floor.voice_audible, now=now)
            return
        if core.parts.approvals.open_question is not None:
            self._used_at = now
        quiet = now - self._used_at
        open_ = floor.speech_owed or floor.gate != "open" or self._greeting is not None or core.caller_left
        idle, limit = core.shell.idle, core.shell.limits.idle_close_s
        if core.shell.info.phone and not open_ and all(self._said_bye.values()) and quiet >= FAREWELL_S - _EPS:
            self._hang_up("farewell")
        elif idle is not None and not open_ and now - max(self._used_at, self._prompted_at) >= idle.after_s - _EPS:
            self._line_is_idle(now)
        elif limit is not None and quiet >= limit - _EPS:
            self._over = True
            core.shell.leave("idle")

    def _line_is_idle(self, now: float) -> None:
        core, policy, stage = self._core, self._core.shell.idle, self._core.parts.stages.current
        assert policy is not None
        self._prompted_at = now
        if self._prompts < policy.max_prompts:
            self._prompts += 1
            prompt = stage.idle_prompt if stage is not None else ""
            core.issue(IdleLine(wrap.idle(core.tag, prompt), key="idle", source="runtime"))
        elif policy.then == "end_call":
            self.end_call(policy.goodbye or GOODBYE, "idle", now)

    # ---- goodbye ----
    def end_call(self, after: Clip | str | None, reason: str, now: float) -> None:
        """Say the goodbye, wait until it was heard, then hang up. A caller who goes on talking stops this."""
        core = self._core
        if self._over or self._ending is not None:
            return
        goodbye = None
        if isinstance(after, Clip):
            goodbye = core.issue(Say(after, key="goodbye", source="runtime"))
        elif after:
            goodbye = core.issue(Tell(after, key="goodbye", expect=any_speech(min_words=1), retry=0, source="runtime"))
        self._ending = _Ending(reason or "end_call", now + GOODBYE_CAP_S, goodbye)

    def _watch_goodbye(self, ending: _Ending, *, busy: bool, now: float) -> None:
        if busy:
            ending.quiet_from = None
        elif ending.quiet_from is None:
            ending.quiet_from = now
        goodbye = ending.goodbye
        said = goodbye is None or goodbye.settled and (goodbye.state is not ReceiptState.FAILED or ending.late)
        quiet = ending.quiet_from is not None and now - ending.quiet_from >= AFTER_GOODBYE_S - _EPS
        if (said and quiet) or now >= ending.deadline - _EPS:
            self._hang_up(ending.reason)

    def _hang_up(self, reason: str) -> None:
        self._over = True
        self._core.shell.hang_up(reason)

    def end(self) -> None:
        """The session is stopping, whoever asked for it."""
        self._over = True
        self._core.disarm("call:limit")
        self._core.disarm("call:greeting")

    # ---- a recording that unlocks a stage ----
    def on_tool_denied(self, event: ToolDenied) -> None:
        """A tool was refused only because the caller has not heard a recording of this stage: play it again."""
        core, stage = self._core, self._core.parts.stages.current
        if event.rule != "stage" or stage is None or core.closing or core.parts.stages.allows(event.name) is not None:
            return
        waiting = {self._clip_id(receipt) for receipt in core.parts.receipts.open_receipts()}
        for item in stage.after_heard:
            clip = core.speech.clips.get(item) if isinstance(item, str) else item
            if clip is None or clip.id in core.clips_heard or clip.id in waiting:
                continue
            attempt = self._replays.get(clip.id, 0) + 1
            if attempt <= MAX_REPLAYS:
                self._replays[clip.id] = attempt
                receipt = core.issue(Say(clip, replay_of=clip.id, interruptible=attempt < MAX_REPLAYS, source="runtime"))
                core.emit(ClipReplayed(clip_id=clip.id, attempt=attempt, cause=receipt.id))

    @staticmethod
    def _clip_id(receipt: Receipt) -> str | None:
        line = receipt.directive.line if isinstance(receipt.directive, Say) else None
        return line.id if isinstance(line, Clip) else None
