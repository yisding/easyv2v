"""Microphone and speaker, with a fake audio device."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import os
import pty
import sys
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from easyv2v._clock import now as loop_now
from easyv2v.errors import EasyV2VError, add_extras
from easyv2v.transports.local import HALF_DUPLEX, LocalTransport
from easyv2v.transports.memory import PCM16, PCM24
from easyv2v.transports.protocol import CallerAudio, KeyPressed, Played, TransportClosed
from tests.support import make_transport_info
from tests.transports.rig import FakeDevice

BLOCK = 480                                                # bytes of 10 ms at 24 kHz


@pytest.fixture
def device(monkeypatch: pytest.MonkeyPatch) -> FakeDevice:
    device = FakeDevice()
    monkeypatch.setitem(sys.modules, "sounddevice", device)
    return device


@pytest.fixture
def no_aec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)


@pytest.mark.virtual_time
async def test_half_duplex_feeds_silence_flag(device: FakeDevice, no_aec: None, capsys: pytest.CaptureFixture[str]) -> None:
    """Without the `aec` extra the default is echo="open", the flag on which the uplink feeds the model silence while the
    voice is audible. One line says so, and Enter interrupts instead."""
    transport = LocalTransport()
    assert transport.info == make_transport_info("local") and transport.info.echo == "open"
    assert capsys.readouterr().err == ""
    await transport.open(PCM24, PCM24)
    printed = capsys.readouterr()
    assert printed.err == HALF_DUPLEX + add_extras("local", "aec") + "\n" and printed.out == ""
    transport._on_line("\n")
    transport._on_line(" 1#x\n")
    await transport.close()
    keys = [event async for event in transport.events() if not isinstance(event, CallerAudio)]
    assert keys == [KeyPressed("interrupt"), KeyPressed("1"), KeyPressed("#"), TransportClosed("closed")]


@pytest.mark.virtual_time
async def test_a_chosen_echo_profile_prints_nothing(device: FakeDevice, no_aec: None,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    transport = LocalTransport(echo="headset")
    await transport.open(PCM24, PCM24)
    assert transport.info.echo == "headset" and capsys.readouterr().err == ""
    assert LocalTransport(echo="open")._explain is False
    await transport.close()


@pytest.mark.virtual_time
async def test_the_microphone_arrives_in_order(device: FakeDevice) -> None:
    transport = LocalTransport(echo="headset")
    device.microphone.extend(bytes([n, 0]) * 160 for n in range(1, 4))
    await transport.open(PCM16, PCM24)
    assert [(stream.kind, stream.options["samplerate"], stream.options["blocksize"]) for stream in device.streams] == [
        ("output", 24_000, 240), ("input", 16_000, 160)]
    await asyncio.sleep(0.035)
    await transport.close()
    assert all(stream.stopped for stream in device.streams)
    audio = [event async for event in transport.events() if isinstance(event, CallerAudio)]
    assert [event.pcm for event in audio[:3]] == [bytes([n, 0]) * 160 for n in range(1, 4)]
    assert [event.at for event in audio[:3]] == pytest.approx([0.0, 0.01, 0.02])


@pytest.mark.virtual_time
async def test_playhead_is_what_the_ear_has_heard(device: FakeDevice) -> None:
    """Samples taken by the callback, minus the latency; silence after the last word pushes it out."""
    transport = LocalTransport(echo="headset")             # 20 ms of latency
    await transport.open(PCM24, PCM24)
    await asyncio.sleep(0.005)
    transport.write(b"\1\0" * 960, mark="end")             # 40 ms: taken at 10, 20, 30 and 40 ms
    cursors = []
    for _ in range(8):
        cursors.append(transport.playhead().cursor)
        await asyncio.sleep(0.01)
    assert cursors == [0, 0, 0, 240, 480, 720, 960, 960]
    head = transport.playhead()
    assert head.confirmed and head.precision == "device"
    await transport.close()
    played = [event async for event in transport.events() if isinstance(event, Played)]
    assert [(event.head.cursor, event.head.confirmed) for event in played] == [(960, True)]
    assert played[0].head.at == pytest.approx(0.06)


@pytest.mark.virtual_time
async def test_the_final_head_counts_what_the_device_has_taken(device: FakeDevice) -> None:
    transport = LocalTransport(echo="headset")
    await transport.open(PCM24, PCM24)
    await asyncio.sleep(0.005)
    transport.write(b"\1\0" * 2_400)
    await asyncio.sleep(0.03)
    assert transport.playhead().cursor == 240
    assert transport.clear().cursor == 720 == len(device.taken) // 2
    await asyncio.sleep(0.1)
    assert len(device.taken) // 2 == 720
    await transport.close()


async def test_callbacks_on_another_thread_do_not_race_a_clear() -> None:
    """Real threads: nothing of an old epoch is ever given to the device after clear() has returned."""
    transport = LocalTransport(echo="headset")
    transport._loop = asyncio.get_running_loop()
    current, wrong, stop = [1], [], threading.Event()

    def callbacks() -> None:
        while not stop.is_set():
            out, epoch = bytearray(BLOCK), current[0]
            transport._on_output(memoryview(out), BLOCK // 2, None, None)
            if any(out) and out[0] < epoch:
                wrong.append((epoch, out[0]))
    thread = threading.Thread(target=callbacks)
    thread.start()
    for epoch in range(1, 120):
        for _ in range(20):
            transport.write(bytes([epoch, 0]) * 240, mark="m")
        head = transport.clear()
        assert 0 <= head.cursor <= 4_800
        current[0] = epoch + 1
        await asyncio.sleep(0)
    stop.set()
    thread.join()
    await transport.close()
    assert wrong == []


# ---- echo cancellation -----------------------------------------------------------------------------------------------

class FakeCanceller:
    """AudioProcessingModule of livekit.rtc.apm: it works on frames in place."""
    made: list[FakeCanceller] = []

    def __init__(self, **options: bool) -> None:
        self.options = options
        self.reverse: list[int] = []
        self.delays: set[int] = set()
        self.fails = False
        self.made.append(self)

    def set_stream_delay_ms(self, delay: int) -> None:
        self.delays.add(delay)

    def process_reverse_stream(self, frame: Any) -> None:
        assert frame.samples * 100 == frame.rate           # exactly 10 ms
        self.reverse.append(len(frame.data))

    def process_stream(self, frame: Any) -> None:
        assert frame.samples * 100 == frame.rate
        if self.fails:
            raise RuntimeError("bad state")
        frame.data = bytes(value // 2 for value in frame.data)


@pytest.fixture
def aec(monkeypatch: pytest.MonkeyPatch) -> None:
    def frame(data: bytes, rate: int, channels: int, samples: int) -> SimpleNamespace:
        return SimpleNamespace(data=data, rate=rate, samples=samples)
    FakeCanceller.made.clear()
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setitem(sys.modules, "livekit", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "livekit.rtc", SimpleNamespace(AudioFrame=frame))
    monkeypatch.setitem(sys.modules, "livekit.rtc.apm", SimpleNamespace(AudioProcessingModule=FakeCanceller))


@pytest.mark.virtual_time
async def test_echo_cancellation_with_the_extra(device: FakeDevice, aec: None, capsys: pytest.CaptureFixture[str],
                                                caplog: pytest.LogCaptureFixture) -> None:
    transport = LocalTransport()
    assert transport.info.echo == "aec"
    device.microphone.extend([b"\x40\x20" * 160] * 2)
    await transport.open(PCM16, PCM24)
    await asyncio.sleep(0.005)
    [canceller] = FakeCanceller.made
    assert canceller.options["echo_cancellation"]
    canceller.fails = True
    await asyncio.sleep(0.02)
    await transport.close()
    audio = [event.pcm async for event in transport.events() if isinstance(event, CallerAudio)]
    assert audio[:2] == [b"\x20\x10" * 160, b"\x40\x20" * 160]              # cleaned; then as it is, with one log line
    assert caplog.text.count("echo cancellation failed;") == 1
    assert canceller.delays == {0, 40} or canceller.delays == {40}
    assert canceller.reverse[-1] == 480 and capsys.readouterr().err == ""


# ---- what can be missing -----------------------------------------------------------------------------------------------

@pytest.mark.virtual_time
@pytest.mark.parametrize("modules, options, code, fix", [
    ({"sounddevice": None}, {}, "E202", add_extras("local")),
    ({"sounddevice": FakeDevice(missing=True)}, {}, "E203", "browser"),
    ({"sounddevice": FakeDevice(), "livekit.rtc": None}, {"echo": "aec"}, "E202", add_extras("aec"))])
async def test_what_is_missing_is_named(modules: dict[str, Any], options: Any, code: str, fix: str,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    with pytest.raises(EasyV2VError) as raised:
        await LocalTransport(**options).open(PCM24, PCM24)
    assert raised.value.code == f"EASYV2V_{code}" and fix in raised.value.fix


@pytest.mark.virtual_time
async def test_portaudio_library_missing(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "sounddevice.py").write_text('raise OSError("PortAudio library not found")')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    with pytest.raises(EasyV2VError, match="PortAudio library not found") as raised:
        await LocalTransport(echo="headset").open(PCM24, PCM24)
    assert raised.value.code == "EASYV2V_E203"


# ---- the terminal --------------------------------------------------------------------------------------------------

async def test_enter_on_a_real_terminal_interrupts(device: FakeDevice, monkeypatch: pytest.MonkeyPatch) -> None:
    ours, theirs = pty.openpty()
    with os.fdopen(theirs, "r") as terminal:
        monkeypatch.setattr(sys, "stdin", terminal)
        transport = LocalTransport(echo="headset")
        await transport.open(PCM24, PCM24)
        os.write(ours, b"\n")
        async with asyncio.timeout(5):
            async for event in transport.events():
                if isinstance(event, KeyPressed):
                    break
        assert event == KeyPressed("interrupt")
        await transport.close()
    os.close(ours)


@pytest.mark.virtual_time
async def test_input_that_is_no_terminal_is_left_alone(device: FakeDevice, monkeypatch: pytest.MonkeyPatch) -> None:
    piped = io.StringIO("yes\n")
    monkeypatch.setattr(sys, "stdin", piped)
    transport = LocalTransport(echo="headset")
    await transport.open(PCM24, PCM24)
    await asyncio.sleep(0.1)
    await transport.close()
    assert piped.read() == "yes\n" and loop_now() == pytest.approx(0.1)
