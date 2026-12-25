"""The virtual loop, the id source, the synthetic speech, and the rules conftest.py applies to every test."""

from __future__ import annotations

import asyncio
import os
import socket
import threading
import time
from array import array

import pytest

from easyv2v import _clock
from easyv2v._clock import IdSource
from easyv2v.audio.formats import AudioFormat
from easyv2v.testing import vox
from easyv2v.testing.loop import VirtualTimeLoop
from tests.conftest import NetworkBlocked

PCM = [AudioFormat("pcm16", rate) for rate in (8_000, 16_000, 24_000, 48_000)]
G711 = [AudioFormat("mulaw", 8_000), AudioFormat("alaw", 8_000)]


# ---- ids ---------------------------------------------------------------------------------------------------

def test_idsource_is_thread_safe() -> None:
    ids = IdSource("s1")
    assert [ids.next("r"), ids.next("r"), ids.next("t"), ids.next("op_")] == ["r1", "r2", "t1", "op_1"]
    taken: list[list[str]] = [[] for _ in range(8)]
    start = threading.Barrier(len(taken))

    def take(mine: list[str]) -> None:
        start.wait()
        mine.extend(ids.next("x") for _ in range(2_000))

    threads = [threading.Thread(target=take, args=(mine,)) for mine in taken]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    everything = [one for mine in taken for one in mine]
    assert len(everything) == 16_000
    assert set(everything) == {f"x{n}" for n in range(1, 16_001)}       # none twice, none skipped


def test_perf_is_real_and_monotonic() -> None:
    first = _clock.perf()
    assert _clock.perf() >= first and abs(first - time.perf_counter()) < 5.0


# ---- the virtual loop --------------------------------------------------------------------------------------

@pytest.mark.virtual_time
async def test_virtual_loop_jumps_timers_and_inlines_executor() -> None:
    loop = asyncio.get_running_loop()
    assert isinstance(loop, VirtualTimeLoop)
    really = time.perf_counter()
    begin = _clock.now()
    order: list[tuple[str, float]] = []

    async def sleeper(name: str, seconds: float) -> None:
        await asyncio.sleep(seconds)
        order.append((name, _clock.now() - begin))

    await asyncio.gather(sleeper("hour", 3_600), sleeper("minute", 60), sleeper("blink", 0.02))
    assert [name for name, _ in order] == ["blink", "minute", "hour"]
    assert [at for _, at in order] == pytest.approx([0.02, 60, 3_600])
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(30):
            await asyncio.Event().wait()
    assert _clock.now() - begin == pytest.approx(3_630)

    ran_on = await asyncio.to_thread(threading.get_ident)   # executors run inline, so no thread can race the clock
    assert ran_on == threading.get_ident()
    with pytest.raises(ZeroDivisionError):
        await loop.run_in_executor(None, lambda: 1 // 0)
    assert _clock.now() - begin == pytest.approx(3_630)
    assert time.perf_counter() - really < 5


async def test_without_the_marker_time_is_real() -> None:
    assert not isinstance(asyncio.get_running_loop(), VirtualTimeLoop)


# ---- vox ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", PCM + G711, ids=lambda fmt: f"{fmt.encoding}-{fmt.rate}")
def test_vox_roundtrip_through_duck_and_slicing(fmt: AudioFormat) -> None:
    text = "your order is very very late, sorry"
    pcm = vox.encode(text, fmt, ms_per_word=200)
    assert fmt.ms_for(len(pcm)) == 200 * len(text.split())
    assert vox.decode(pcm, fmt) == text

    # cut anywhere on a sample, as a barge-in does: whole words before the cut, and at most the one it falls into
    word = fmt.bytes_for(200)
    for at_ms in (0, 7, 200, 333, 610, 1_001):
        at = fmt.bytes_for(at_ms)
        whole = at // word
        heard = vox.decode(pcm[:at], fmt).split()
        assert heard in (text.split()[:whole], text.split()[:whole + 1]), at_ms
    # a slice that starts inside a word, and silence around speech
    quiet = {"mulaw": b"\xff", "alaw": b"\xd5"}.get(fmt.encoding, b"\0") * fmt.bytes_for(130)
    middle = pcm[word + fmt.bytes_for(33): 3 * word]
    assert vox.decode(middle, fmt) == "order is"
    assert vox.decode(quiet + pcm + quiet, fmt) == text
    assert vox.decode(quiet, fmt) == ""

    # ducked by 18 dB (8.3), with the ramp a real duck has, and cut while ducked
    if fmt.encoding == "pcm16":
        samples = array("h", pcm)
        ramp = fmt.rate // 50
        floor = 10 ** (-18 / 20)
        ducked = array("h", (int(value * max(floor, 1 - (1 - floor) * at / ramp)) for at, value in enumerate(samples)))
        assert vox.decode(ducked.tobytes(), fmt) == text
        assert vox.decode(ducked.tobytes()[:2 * word + fmt.bytes_for(20)], fmt).split() == text.split()[:3]


# ---- the rules of conftest.py ------------------------------------------------------------------------------

def test_the_network_is_blocked() -> None:
    with pytest.raises(NetworkBlocked):
        socket.create_connection(("192.0.2.1", 443), timeout=1)
    with pytest.raises(NetworkBlocked):
        socket.getaddrinfo("example.com", 443)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, pytest.raises(NetworkBlocked):
        sock.sendto(b"x", ("192.0.2.1", 53))


async def test_the_network_is_blocked_for_asyncio() -> None:
    with pytest.raises(NetworkBlocked):
        await asyncio.open_connection("192.0.2.1", 443)


async def test_local_sockets_work() -> None:
    async def echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.write(await reader.readline())
        writer.close()

    async with await asyncio.start_server(echo, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"hi\n")
        assert await reader.readline() == b"hi\n"
        writer.close()


def test_provider_keys_are_hidden() -> None:
    assert not [name for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY") if name in os.environ]
    # a proxy on this machine would carry a connection past the block
    assert not [name for name in os.environ if name.upper() in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY")]
