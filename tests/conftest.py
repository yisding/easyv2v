"""Rules for every test: no network, no provider keys, and the `virtual_time` marker."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest

from easyv2v.testing import loop as virtual_loop
from tests.support import calls, simple_audio as audio_stand_ins, simple_parts, simple_text as text_stand_ins

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", "::", "", None})
_PROVIDER_KEYS = ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "AZURE_OPENAI_API_KEY", "ANTHROPIC_API_KEY")
# A proxy on this machine would carry a connection past the block below, so no test sees one.
_PROXIES = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "WS_PROXY", "WSS_PROXY")


class NetworkBlocked(BaseException):
    """A test tried to leave this machine. Not an Exception, so that retry code under test cannot swallow it."""


_real_connect, _real_connect_ex, _real_sendto = socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto
_real_getaddrinfo = socket.getaddrinfo


def _check(host: object) -> None:
    name = host.decode() if isinstance(host, bytes) else host
    if name not in _LOCAL_HOSTS:
        raise NetworkBlocked(f"tests must not use the network: {name!r}")


def _check_address(sock: socket.socket, address: Any) -> None:
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        _check(address[0])


def _connect(self: socket.socket, address: Any) -> None:
    _check_address(self, address)
    _real_connect(self, address)


def _connect_ex(self: socket.socket, address: Any) -> int:
    _check_address(self, address)
    return _real_connect_ex(self, address)


def _sendto(self: socket.socket, data: Any, *rest: Any) -> int:
    _check_address(self, rest[-1])
    return _real_sendto(self, data, *rest)


def _getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
    _check(host)
    return _real_getaddrinfo(host, *args, **kwargs)


def pytest_configure(config: pytest.Config) -> None:
    # The marker is a plugin of the installed package. A checkout that is only on the path has no entry point.
    if not config.pluginmanager.hasplugin("easyv2v"):
        virtual_loop.pytest_configure(config)
    for name, guarded in (("connect", _connect), ("connect_ex", _connect_ex), ("sendto", _sendto)):
        setattr(socket.socket, name, guarded)
    socket.getaddrinfo = _getaddrinfo


def pytest_unconfigure() -> None:
    for name in ("connect", "connect_ex", "sendto"):
        delattr(socket.socket, name)                       # the C implementation in the base class is found again
    socket.getaddrinfo = _real_getaddrinfo


@pytest.fixture(autouse=True)
def _no_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*_PROVIDER_KEYS, *_PROXIES, *map(str.lower, _PROXIES)):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def simple_text(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fill the functions of easyv2v.text that are still stubs with the stand-ins of tests/support/simple_text.py."""
    text_stand_ins.install(monkeypatch)
    yield


@pytest.fixture
def simple_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fill what easyv2v.view still has as stubs: current_call(), bind_call(), unbind_call(), Facts and the methods of
    ConversationView."""
    calls.install(monkeypatch)
    yield


@pytest.fixture
def simple_audio(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fill the stubs of easyv2v.audio (rms, silence, gain, Resampler, EnergyVad) with plain PCM16 stand-ins."""
    audio_stand_ins.install(monkeypatch)
    yield


@pytest.fixture
def simple_wrappers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fill the wrapper functions of easyv2v.prompts that are still stubs: each returns "<name> " and its arguments."""
    simple_parts.install_wrappers(monkeypatch)
    yield


@pytest.fixture
def simple_planner(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fill plan() and lower() while they are stubs: a plausible plan per kind, and one bare op per batch."""
    simple_parts.install_planner(monkeypatch)
    yield


@pytest.fixture
def simple_agents(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Make adapt_agent() accept a Brain or a registered adapter while brains/detect.py is a stub."""
    simple_parts.install_agents(monkeypatch)
    yield


@pytest.fixture
def simple_tools(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fill @tool, tool_spec() and ToolSpec.decl() while easyv2v.tools has stubs."""
    simple_parts.install_tools(monkeypatch)
    yield


@pytest.fixture
def stand_ins(simple_text: None, simple_calls: None, simple_audio: None, simple_wrappers: None, simple_planner: None,
              simple_agents: None, simple_tools: None) -> None:
    """Every stand-in at once. Each one steps aside as soon as the real function exists."""
