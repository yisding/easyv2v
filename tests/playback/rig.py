"""A Player over a FakeTransport, driven in 20 ms steps. The caller's side plays in real time unless `stalled`."""

from __future__ import annotations

from typing import Any, Literal

from easyv2v.audio.formats import AudioFormat
from easyv2v.models.protocol import AudioOut, GenerationEnded, Transcript
from easyv2v.playback.player import Cut, Edge, Player, PumpReport
from easyv2v.testing import vox
from tests.support import make_row, make_transport_info
from tests.support.build import LIVE, PCM24
from tests.support.transport import FakeTransport

LOUD = 0.25


class Rig:
    def __init__(self, row: str = LIVE, *, fmt: AudioFormat = PCM24, out: AudioFormat | None = None, lead_ms: int = 60,
                 hold_ms: int = 1_100, hold_timeout: Literal["play", "drop"] = "play",
                 capabilities: dict[str, Any] | None = None, **behaviour: Any) -> None:
        self.fmt, self.out = fmt, out or fmt
        info = make_transport_info(output_formats=(self.out,), lead_ms=lead_ms)
        self.transport = FakeTransport(info)
        self.player = Player(self.transport, make_row(row, capabilities=capabilities, **behaviour), model_format=fmt,
                             transport_format=self.out, hold_ms=hold_ms, hold_timeout=hold_timeout)
        self.now = 0.0
        self.stalled = False
        self.edges: list[tuple[int, Edge, int]] = []       # (ms, edge, segment)
        self.reports: list[tuple[int, PumpReport]] = []
        self.cuts: list[Cut] = []

    @property
    def ms(self) -> int:
        return round(self.now * 1000)

    # ---- the model ----
    def hear_model(self, pcm: bytes, rms: float, generation: str | None = None) -> Edge | None:
        edge = self.player.on_audio(AudioOut(pcm, len(pcm) // self.fmt.sample_width, rms, generation), self.now)
        if edge:
            self.edges.append((self.ms, edge, self.player.segment))
        return edge

    def text(self, text: str, start_ms: int | None = None, end_ms: int | None = None, generation: str | None = None,
             **fields: Any) -> None:
        self.player.on_transcript(Transcript("assistant", text, start_ms, end_ms, generation=generation, **fields),
                                  self.now)

    def end(self, generation: str, reason: Literal["complete", "interrupted"] = "complete") -> Edge | None:
        return self.player.on_generation_ended(GenerationEnded(generation, reason), self.now)

    # ---- time ----
    def step(self, pcm: bytes | None = None, rms: float = LOUD, generation: str | None = None) -> PumpReport:
        """20 ms: what was written plays, one frame of model audio arrives (if any), the player ticks."""
        self.now = round(self.now + 0.02, 6)
        self.transport.now = self.now
        if not self.stalled:
            head = self.transport.play(20, report=False)
            if cut := self.player.on_played(head):
                self.cuts.append(cut)
        if pcm is not None:
            self.hear_model(pcm, rms, generation)
        report = self.player.tick(self.now)
        self.reports.append((self.ms, report))
        return report

    def say(self, words: str, generation: str | None = None) -> None:
        """Speech in real time: 300 ms a word."""
        for frame in self.frames(words):
            self.step(frame, LOUD, generation)

    def quiet(self, ms: int) -> None:
        """Silence the model sends in real time."""
        for _ in range(ms // 20):
            self.step(bytes(self.fmt.bytes_for(20)), 0.0)

    def idle(self, ms: int) -> None:
        """Nothing arrives."""
        for _ in range(ms // 20):
            self.step()

    def burst(self, words: str, generation: str) -> None:
        """All of it at once."""
        for frame in self.frames(words):
            self.hear_model(frame, LOUD, generation)

    # ---- what came out ----
    def frames(self, words: str) -> list[bytes]:
        return cut_up(vox.encode(words, self.fmt), self.fmt.bytes_for(20))

    @property
    def truth(self) -> str:
        return self.transport.ground_truth()

    def first(self, field: str) -> int | None:
        """When a report field was first set, in ms."""
        return next((at for at, report in self.reports if getattr(report, field)), None)

    def total(self, field: str) -> int:
        return sum(int(getattr(report, field)) for _, report in self.reports)


def cut_up(pcm: bytes, size: int) -> list[bytes]:
    return [pcm[at:at + size] for at in range(0, len(pcm), size)]
