"""A scripted caller over the memory transport."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from easyv2v._clock import now as loop_now
from easyv2v.audio.formats import AudioFormat
from easyv2v.audio.pcm import from_pcm16, rms
from easyv2v.testing import vox
from easyv2v.text import normalise
from easyv2v.transports import MemoryTransport
from easyv2v.transports.protocol import CallerAudio, KeyPressed, TransportClosed

if TYPE_CHECKING:
    from easyv2v.transports.protocol import Echo, Precision, Transport

TransportFault = Literal["late_cleared", "stall_playhead", "old_epoch_report", "marks_burst"]

_FRAME_S = 0.02
_POLITE_S = 0.3                                            # quiet from the voice before the caller takes a turn
_LIMIT_S = 120.0                                           # longest wait for a quiet moment
_VOICE = 0.003                                             # linear RMS, above every model's silence floor
_COUGH = 6000                                              # amplitude


class Caller:
    """A scripted caller over the memory transport, with a virtual playout clock.

    network_ms: how long the caller's audio, keys and playback reports take to reach us. The voice is played as it is
    written. A wait that runs out raises AssertionError with what was heard."""
    transport: Transport
    def __init__(self, *, precision: Precision = "device", network_ms: int = 0, phone: bool = False,
                 echo: Echo = "headset", transport_faults: Sequence[TransportFault] = ()) -> None:
        self.transport = self._line = MemoryTransport(precision=precision, phone=phone, echo=echo, decoder=vox.decode,
                                                      faults=transport_faults, network_ms=network_ms)
        self._ear = _Ear(self._line)
        self._matched = 0                                  # words up to the end of the last hears()

    async def says(self, text: str, *, over: bool = False) -> None:
        # over=True: talk over the voice
        """Real time, 300 ms a word. Without `over`, it first waits for 300 ms without the voice."""
        if not over:
            await self._wait_for_a_pause()
        await self._speak(vox.encode(text, await self._format()))

    async def hums(self, text: str = "mm-hm") -> None:
        """A backchannel, over the voice."""
        await self.says(text, over=True)

    async def coughs(self, ms: int = 400) -> None:
        # voiced energy with no words
        fmt = await self._format()
        wave = _COUGH.to_bytes(2, "little", signed=True) + (-_COUGH).to_bytes(2, "little", signed=True)
        await self._speak(from_pcm16(wave * (fmt.rate * ms // 2000), fmt))

    async def hears(self, contains: str, *, timeout_s: float = 30.0) -> float:
        # loop time it was played
        """Waits for these words and returns when the last of them began. Looks only at what came after the words that the
        hears() before this one matched. Case and punctuation do not count."""
        wanted = f" {normalise(contains)} "
        deadline = loop_now() + timeout_s
        while True:
            self._ear.listen()
            said, ends = " ", []                           # ends: where each word stops in `said`
            for word, _ in self._ear.words[self._matched:]:
                said += f"{normalise(word)} "
                ends.append(len(said))
            if (found := said.find(wanted)) >= 0:
                last = next(index for index, end in enumerate(ends) if end >= found + len(wanted))
                self._matched += last + 1
                return self._ear.words[self._matched - 1][1]
            if self._line.closed or loop_now() >= deadline:
                why = "before the call ended" if self._line.closed else f"within {timeout_s:g} s"
                raise AssertionError(f"the caller did not hear {contains!r} {why}. Heard: {self.heard_text!r}")
            await asyncio.sleep(_FRAME_S)

    async def quiet(self, *, for_s: float = 1.0) -> None:
        """The caller says nothing for this long."""
        await asyncio.sleep(for_s)

    async def presses(self, key: str) -> None:
        await self._line.opened.wait()
        self._line.feed(KeyPressed(key))

    async def hangs_up(self) -> None:
        self._line.feed(TransportClosed("caller_left"))

    @property
    def heard_text(self) -> str:
        # decoded from played audio, not from our ledger
        return self._line.ground_truth() or ""

    async def _format(self) -> AudioFormat:
        """Nobody can speak into a transport that is not open yet."""
        await self._line.opened.wait()
        return self._line.input_format

    async def _wait_for_a_pause(self) -> None:
        deadline = loop_now() + _LIMIT_S
        while not self._line.closed:
            self._ear.listen()
            if loop_now() - self._ear.voiced_at >= _POLITE_S:
                return
            if loop_now() >= deadline:
                raise AssertionError(f"the voice left the caller no pause within {_LIMIT_S:g} s: use over=True. "
                                     f"Heard: {self.heard_text!r}")
            await asyncio.sleep(_FRAME_S)

    async def _speak(self, pcm: bytes) -> None:
        size, start = self._line.input_format.bytes_for(20), loop_now()
        for index, at in enumerate(range(0, len(pcm), size), 1):
            await asyncio.sleep(start + index * _FRAME_S - loop_now())     # a frame is sent when it has been spoken
            self._line.feed(CallerAudio(pcm[at:at + size]))


class _Ear:
    """Decodes what was played as it is played: each word, with the loop time at which it began."""
    def __init__(self, line: MemoryTransport) -> None:
        self.words: list[tuple[str, float]] = []
        self.voiced_at = float("-inf")
        self._line = line
        self._runs = self._bytes = 0                       # runs that are done, and what was read of the next
        self._rest: list[int] = []                         # samples that hold no whole frame yet
        self._skip = 0                                     # samples still to come of a frame that has been decoded
        self._last = -1

    def listen(self) -> None:
        fmt = self._line.output_format
        for index, (run, pcm, begins) in enumerate(self._line.played_runs(self._runs), self._runs):
            if index > self._runs:
                self._runs, self._bytes = index, 0
            if begins and not self._bytes:
                self._rest, self._skip, self._last = [], 0, -1
            size = fmt.bytes_for(20)
            for at in range(self._bytes, len(pcm), size):
                if rms(pcm[at:at + size], fmt) > _VOICE:
                    self.voiced_at = run.at + min(at + size, len(pcm)) / fmt.sample_width / fmt.rate
            self._rest += vox._samples(pcm[self._bytes:], fmt)
            self._bytes = len(pcm)
            self._decode(run.at + len(pcm) / fmt.sample_width / fmt.rate, fmt)

    def _decode(self, end: float, fmt: AudioFormat) -> None:
        """What vox.decode() does, resumable and with times. `end` is when the last sample was played."""
        at, samples, end_of = self._skip, self._rest, len(self._rest)
        while at + vox._CODED <= end_of:
            code = vox._read(samples, at)
            word = None if code is None else vox.VOCABULARY.word_of(code & ~vox._TOGGLE)
            if code is None or word is None:
                at += 1 if any(samples[at:at + vox._CODED]) else vox._CODED
                continue
            if code != self._last:
                self.words.append((word, end - (end_of - at) / fmt.rate))
            self._last = code
            at += fmt.rate * 20 // 1000
        del samples[:at]
        self._skip = max(0, at - end_of)
