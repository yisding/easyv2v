"""`session.steer`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from easyv2v.errors import error
from easyv2v.session.ports import AppCommand, Issued
from easyv2v.steering import planner
from easyv2v.steering.directives import Correct, Guide, Note, Say, Silence, Tell
from easyv2v.steering.receipts import Plan, Receipt, Route
from easyv2v.types import LatencyClass, LatencyCost, Strength

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.profiles import Profile
    from easyv2v.session.ports import Runtime
    from easyv2v.steering.directives import Directive, Expect, Lifetime, When
    from easyv2v.steering.planner import PlanContext
    from easyv2v.steering.receipts import ReceiptBook

_CLOSED = Plan(Route.REFUSED, Strength.UNSUPPORTED, LatencyCost(LatencyClass.LOCAL), refusal="EASYV2V_E408")


class Steering:
    """session.steer. Verbs are synchronous, never block audio, and are safe inside any handler, tool or thread.
    Every verb takes the same common keywords; verb-specific ones follow them."""
    def __init__(self, receipts: ReceiptBook, row: ModelRow, profile: Profile, runtime: Runtime,
                 context: Callable[[], PlanContext]) -> None:
        self._receipts = receipts
        self._row = row
        self._profile = profile
        self._session = runtime
        self._context = context
        self.closed = False                                # set by the session when it stops: every verb is refused (E408)

    def note(self, text: str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
             expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
             min_strength: Strength = Strength.ADVISORY, lifetime: Lifetime = "session") -> Receipt:
        return self._ask(Note(text, key=key, when=when, max_wait_s=max_wait_s, expect=expect, retry=retry,
                              otherwise=otherwise, min_strength=min_strength, lifetime=lifetime))

    def guide(self, text: str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
              expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
              min_strength: Strength = Strength.ADVISORY, lifetime: Lifetime | None = None) -> Receipt:
        return self._ask(Guide(text, key=key, when=when, max_wait_s=max_wait_s, expect=expect, retry=retry,
                               otherwise=otherwise, min_strength=min_strength, lifetime=lifetime or "stage"))

    def tell(self, text: str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
             expect: Expect | None = None, retry: int = 1, otherwise: Directive | None = None,
             min_strength: Strength = Strength.ADVISORY) -> Receipt:
        if isinstance(retry, _DefaultRetry):
            retry = 1 if self._profile.reoffer_unheard else 0
        return self._ask(Tell(text, key=key, when=when, max_wait_s=max_wait_s, expect=expect, retry=retry,
                              otherwise=otherwise, min_strength=min_strength))

    def say(self, line: Clip | str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
            expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
            min_strength: Strength = Strength.ADVISORY, exact: Literal["guaranteed", "checked"] = "guaranteed",
            interruptible: bool = True) -> Receipt:
        # raises EASYV2V_E404 for a guaranteed str with no speaker
        if exact == "guaranteed" and (isinstance(line, str) or not line.pcm) and not self._context().has_speaker:
            raise error("E404", message="say() was given words without audio, and there is no speaker= to make it",
                        fix='pass a Clip with audio, configure speaker=, or ask the model to read it with exact="checked"')
        return self._ask(Say(line, key=key, when=when, max_wait_s=max_wait_s, expect=expect, retry=retry,
                             otherwise=otherwise, min_strength=min_strength, exact=exact, interruptible=interruptible))

    def silence(self, reason: str = "app", *, key: str | None = None, max_wait_s: float | None = None,
                otherwise: Directive | None = None, until: Literal["next_onset", "resume"] = "next_onset") -> Receipt:
        return self._ask(Silence(reason, key=key, max_wait_s=max_wait_s, otherwise=otherwise, until=until))

    def resume(self) -> None:
        self._session.post(AppCommand(at=self._session.now, name="resume_gate"))

    def correct(self, text: str, *, key: str | None = None, max_wait_s: float | None = None,
                expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
                min_strength: Strength = Strength.ADVISORY, clip: Clip | None = None) -> Receipt:
        return self._ask(Correct(text, key=key, max_wait_s=max_wait_s, expect=expect, retry=retry, otherwise=otherwise,
                                 min_strength=min_strength, clip=clip))

    def issue(self, directive: Directive) -> Receipt:
        """What every verb above calls. A problem that depends on the situation never raises: the receipt is REFUSED."""
        directive = self._with_lifetime(directive)
        plan = _CLOSED if self.closed and directive.work_id is None else self.plan(directive)   # an owed answer passes
        runtime, now = self._session, self._session.now
        if not runtime.on_loop:
            return self._hand_over(directive, plan, now)
        receipt = self._receipts.open(directive, plan, now)
        if plan.route is not Route.REFUSED:                # a refused receipt has ended already
            runtime.post(Issued(at=now, receipt_id=receipt.id))
        return receipt

    def plan(self, directive: Directive) -> Plan:
        """A dry run: route, strength, latency. Nothing is sent."""
        return planner.plan(self._with_lifetime(directive), self._row, self._profile, self._context())

    @property
    def in_force(self) -> tuple[Directive, ...]:
        return self._session.view().in_force

    @property
    def pending(self) -> tuple[Receipt, ...]:
        return self._receipts.open_receipts()

    def _ask(self, directive: Directive) -> Receipt:
        """A verb. A min_strength that nothing on this model could ever reach is a programming error, so it raises."""
        if directive.min_strength > Strength.ADVISORY:
            directive = self._with_lifetime(directive)
            best = planner.plan(directive, self._row, self._profile,
                                replace(self._context(), has_speaker=True, owns_playback=True))
            if best.route is Route.REFUSED and (best.refusal or "").endswith("E405"):
                raise error("E405", message=f"min_strength={directive.min_strength.name} is above what "
                                            f"{type(directive).__name__.lower()} can reach on this voice model",
                            fix="lower min_strength, or use a clip for words that must be exact")
        return self.issue(directive)

    def _with_lifetime(self, directive: Directive) -> Directive:
        """A stage-lifetime guide lasts for the session in an app that has no stages."""
        if type(directive) is Guide and directive.lifetime == "stage" and not self._context().has_stages:
            return replace(directive, lifetime="session")
        return directive

    def _hand_over(self, directive: Directive, plan: Plan, now: float) -> Receipt:
        """Off the loop's thread: make the receipt here, let the loop register it and offer the directive."""
        receipt = Receipt(self._session.new_id("r"), directive, plan, issued=now)
        if plan is not _CLOSED:
            self._session.post(AppCommand(at=now, name="adopt_receipt", args={"receipt": receipt}))
        return receipt


class _DefaultRetry(int):
    """Marks the default of tell(retry=1), which Profile.reoffer_unheard=False turns off. An explicit 1 stays 1."""


Steering.tell.__kwdefaults__ = {**(Steering.tell.__kwdefaults__ or {}), "retry": _DefaultRetry(1)}
