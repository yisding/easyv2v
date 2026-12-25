"""`session.steer`."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

from easyv2v.types import Strength

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.profiles import Profile
    from easyv2v.session.ports import Runtime
    from easyv2v.steering.directives import Directive, Expect, Lifetime, When
    from easyv2v.steering.planner import PlanContext
    from easyv2v.steering.receipts import Plan, Receipt, ReceiptBook


class Steering:
    """session.steer. Verbs are synchronous, never block audio, and are safe inside any handler, tool or thread.
    Every verb takes the same common keywords; verb-specific ones follow them."""
    def __init__(self, receipts: ReceiptBook, row: ModelRow, profile: Profile, runtime: Runtime,
                 context: Callable[[], PlanContext]) -> None:
        raise NotImplementedError("WP2")

    def note(self, text: str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
             expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
             min_strength: Strength = Strength.ADVISORY, lifetime: Lifetime = "session") -> Receipt:
        raise NotImplementedError("WP2")

    def guide(self, text: str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
              expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
              min_strength: Strength = Strength.ADVISORY, lifetime: Lifetime | None = None) -> Receipt:
        raise NotImplementedError("WP2")

    def tell(self, text: str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
             expect: Expect | None = None, retry: int = 1, otherwise: Directive | None = None,
             min_strength: Strength = Strength.ADVISORY) -> Receipt:
        raise NotImplementedError("WP2")

    def say(self, line: Clip | str, *, key: str | None = None, when: When = "soon", max_wait_s: float | None = None,
            expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
            min_strength: Strength = Strength.ADVISORY, exact: Literal["guaranteed", "checked"] = "guaranteed",
            interruptible: bool = True) -> Receipt:
        # raises EASYV2V_E404 for a guaranteed str with no speaker
        raise NotImplementedError("WP2")

    def silence(self, reason: str = "app", *, key: str | None = None, max_wait_s: float | None = None,
                otherwise: Directive | None = None, until: Literal["next_onset", "resume"] = "next_onset") -> Receipt:
        raise NotImplementedError("WP2")

    def resume(self) -> None:
        raise NotImplementedError("WP2")

    def correct(self, text: str, *, key: str | None = None, max_wait_s: float | None = None,
                expect: Expect | None = None, retry: int = 0, otherwise: Directive | None = None,
                min_strength: Strength = Strength.ADVISORY, clip: Clip | None = None) -> Receipt:
        raise NotImplementedError("WP2")

    def issue(self, directive: Directive) -> Receipt:
        # what every verb above calls
        raise NotImplementedError("WP2")

    def plan(self, directive: Directive) -> Plan:
        # dry run: route, strength, latency; nothing sent
        raise NotImplementedError("WP2")

    @property
    def in_force(self) -> tuple[Directive, ...]:
        raise NotImplementedError("WP2")

    @property
    def pending(self) -> tuple[Receipt, ...]:
        raise NotImplementedError("WP2")
