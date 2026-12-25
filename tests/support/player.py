"""A Player that records what it is told and answers with what the test set."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from easyv2v.playback.gate import Claim, ClaimKind, Gate
from easyv2v.playback.ledger import Fate, Heard, PlaybackLedger
from easyv2v.playback.player import Cut, Edge, Player, PumpReport
from easyv2v.transports.protocol import Playhead
from easyv2v.types import Confidence

if TYPE_CHECKING:
    from easyv2v.audio.formats import Clip
    from easyv2v.models.protocol import AudioOut, GenerationEnded, Transcript
    from easyv2v.types import Turn

NOTHING_HEARD = Heard("", "", 0, Confidence.HIGH)


class FakeGate(Gate):
    """The claims of a gate: the strongest live CLOSED or EXCLUSIVE one decides, and only EXCLUSIVE admits its owner."""
    def __init__(self) -> None:
        self.stale_through = -1
        self.claims: list[Claim] = []
        self._last = 0

    def claim(self, kind: ClaimKind, owner: str, *, now: float, ttl_s: float, gain_db: float = 0.0) -> Claim:
        self._last += 1
        self.claims.append(Claim(self._last, kind, owner, now, now + ttl_s, gain_db))
        return self.claims[-1]

    def release(self, claim: Claim) -> None:
        self.claims = [live for live in self.claims if live.id != claim.id]

    def expire(self, now: float) -> tuple[Claim, ...]:
        gone = tuple(claim for claim in self.claims if claim.deadline <= now)
        for claim in gone:
            self.release(claim)
        return gone

    def fence(self, segment: int) -> bool:
        moved = segment > self.stale_through
        self.stale_through = max(self.stale_through, segment)
        return moved

    def admits(self, segment: int, owner: str = "model") -> bool:
        claim = self.effective()
        if claim is not None:
            return claim.kind is ClaimKind.EXCLUSIVE and claim.owner == owner
        return segment > self.stale_through

    def effective(self) -> Claim | None:
        shut = [claim for claim in self.claims if claim.kind is not ClaimKind.DUCK]
        return max(shut, key=lambda claim: claim.kind, default=None)

    def gain_db(self) -> float:
        return min((claim.gain_db for claim in self.claims if claim.kind is ClaimKind.DUCK), default=0.0)

    def state(self) -> Literal["open", "closed", "exclusive"]:
        claim = self.effective()
        if claim is None:
            return "open"
        return "closed" if claim.kind is ClaimKind.CLOSED else "exclusive"


class FakeLedger(PlaybackLedger):
    """A ledger that answers with what the test set, and records what it is told in `calls`."""
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.heard_now = NOTHING_HEARD                     # heard(), cut()
        self.amended: Heard | None = None                  # amend()
        self.played_times: dict[tuple[int, int], float] = {}       # (segment, piece index) -> played_at()
        self.clips_heard: dict[str, float] = {}            # clip id -> clip_heard()
        self.confirmed: set[str] = set()                   # clip ids for clip_confirmed()
        self.untranscribed = 0
        self.spoken: tuple[Turn, ...] = ()                 # turns()

    def received(self, segment: int, samples: int, voiced: bool) -> None:
        self.calls.append(("received", (segment, samples, voiced)))

    def written(self, segment: int, samples: int, cursor: int, fate: Fate) -> None:
        self.calls.append(("written", (segment, samples, cursor, fate)))

    def dropped(self, segment: int, samples: int, fate: Fate) -> None:
        self.calls.append(("dropped", (segment, samples, fate)))

    def clip_written(self, clip_id: str, samples: int, cursor: int, total: int) -> None:
        self.calls.append(("clip_written", (clip_id, samples, cursor, total)))

    def transcript(self, segment: int, piece: Transcript, rx_ms: int) -> None:
        self.calls.append(("transcript", (segment, piece, rx_ms)))

    def advance(self, head: Playhead) -> None:
        self.calls.append(("advance", (head,)))

    def cut(self, head: Playhead) -> Heard:
        self.calls.append(("cut", (head,)))
        return self.heard_now

    def amend(self, head: Playhead) -> Heard | None:
        self.calls.append(("amend", (head,)))
        return self.amended

    def clip_confirmed(self, clip_id: str) -> bool:
        return clip_id in self.confirmed

    def heard(self, segment: int | None = None) -> Heard:
        return self.heard_now

    def clip_heard(self, clip_id: str) -> float:
        return self.clips_heard.get(clip_id, 0.0)

    def played_at(self, segment: int, piece_index: int) -> float | None:
        return self.played_times.get((segment, piece_index))

    def untranscribed_ms(self, segment: int, *, played_only: bool = False) -> int:
        return self.untranscribed

    def turns(self) -> tuple[Turn, ...]:
        return self.spoken


class FakePlayer(Player):
    """`calls` holds (method, arguments) in order. Pass `log=runtime.log` to get one order across player and runtime.

    Set `heard_now`, `edge`, `report` and the four flags to script the answers. `gate` works; `ledger` is a FakeLedger
    with answers of its own."""
    gate: FakeGate
    ledger: FakeLedger

    def __init__(self, *, log: list[tuple[str, Any]] | None = None) -> None:
        self.gate = FakeGate()
        self.ledger = FakeLedger()
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.log = log
        self.heard_now = NOTHING_HEARD
        self.edge: Edge | None = None                      # returned by on_audio and on_generation_ended
        self.amended: Cut | None = None                    # returned by the next on_played
        self.report = PumpReport(0, False, 0)
        self.segment_now = 0
        self.producing_now = self.speaking_now = self.audible_now = False
        self.untranscribed = 0
        self.epoch = 0
        self.holds: set[str] = set()

    def called(self, name: str) -> list[tuple[Any, ...]]:
        return [arguments for method, arguments in self.calls if method == name]

    # ---- inputs ----
    def on_audio(self, ev: AudioOut, now: float) -> Edge | None:
        self._record("on_audio", ev, now)
        return self.edge

    def on_generation_ended(self, ev: GenerationEnded, now: float) -> Edge | None:
        self._record("on_generation_ended", ev, now)
        return self.edge

    def on_transcript(self, ev: Transcript, now: float) -> int:
        self._record("on_transcript", ev, now)
        return self.segment_now

    def on_played(self, head: Playhead) -> Cut | None:
        self._record("on_played", head)
        amended, self.amended = self.amended, None
        return amended

    def tick(self, now: float) -> PumpReport:
        self._record("tick", now)
        return self.report

    # ---- control ----
    def duck(self, owner: str, now: float, *, db: float = -15.0, ttl_s: float = 2.0) -> Claim:
        self._record("duck", owner, now)
        return self.gate.claim(ClaimKind.DUCK, owner, now=now, ttl_s=ttl_s, gain_db=db)

    def cut(self, owner: str, now: float) -> Cut:
        self._record("cut", owner, now)
        return self._cut(now)

    def close(self, owner: str, now: float, *, ttl_s: float) -> tuple[Claim, Cut]:
        self._record("close", owner, now)
        return self.gate.claim(ClaimKind.CLOSED, owner, now=now, ttl_s=ttl_s), self._cut(now)

    def release(self, claim: Claim) -> None:
        self._record("release", claim)
        self.gate.release(claim)

    def play_clip(self, clip: Clip, owner: str, now: float) -> Claim:
        self._record("play_clip", clip, owner, now)
        self.audible_now = True
        return self.gate.claim(ClaimKind.EXCLUSIVE, owner, now=now, ttl_s=clip.seconds + 5.0)

    def stop_clip(self, owner: str, now: float) -> Cut:
        self._record("stop_clip", owner, now)
        for claim in [claim for claim in self.gate.claims if claim.owner == owner]:
            self.gate.release(claim)
        return self._cut(now)

    def arm_hold(self, owner: str) -> None:
        self._record("arm_hold", owner)
        self.holds.add(owner)

    def disarm_hold(self, owner: str) -> None:
        self._record("disarm_hold", owner)
        self.holds.discard(owner)

    def pass_text(self, segment: int, chars: int, *, checked: int | None = None) -> None:
        self._record("pass_text", segment, chars)

    def resume_at_next_dip(self) -> None:
        self._record("resume_at_next_dip")

    def fence_before(self, segment: int) -> bool:
        self._record("fence_before", segment)
        return self.gate.fence(segment - 1)

    # ---- read ----
    @property
    def segment(self) -> int:
        return self.segment_now

    @property
    def producing(self) -> bool:
        return self.producing_now

    @property
    def speaking(self) -> bool:
        return self.speaking_now

    @property
    def audible(self) -> bool:
        return self.audible_now

    @property
    def hold_armed(self) -> bool:
        return bool(self.holds)

    def heard(self, segment: int | None = None) -> Heard:
        return self.heard_now

    def untranscribed_ms(self) -> int:
        return self.untranscribed

    def _record(self, method: str, *arguments: Any) -> None:
        self.calls.append((method, arguments))
        if self.log is not None:
            self.log.append((f"player.{method}", arguments))

    def _cut(self, now: float) -> Cut:
        self.gate.fence(self.segment_now)
        self.speaking_now = self.audible_now = False
        head = Playhead(0, now, "device", self.epoch)
        self.epoch += 1
        return Cut(now, self.segment_now, self.heard_now, 0, head)
