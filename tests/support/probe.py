"""What a live probe is tested with: sessions the test builds, vox caller audio, scripted answers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from easyv2v.testing import vox
from tests.support.build import PCM24

if TYPE_CHECKING:
    from easyv2v.audio.formats import AudioFormat
    from easyv2v.session.session import Session


class FakeProbeContext:
    """Implements ProbeContext. `make_session(**options)` builds each session; `spoken` answers spoken_within() in order."""
    def __init__(self, *, make_session: Callable[..., Session] | None = None, spoken: Sequence[bool] = (),
                 dry_run: bool = True, limit: int | None = None, fmt: AudioFormat = PCM24) -> None:
        self.dry_run, self.limit = dry_run, limit
        self.fmt = fmt
        self.spoken = list(spoken)
        self.sessions: list[tuple[dict[str, Any], Session]] = []       # (options, session), in order
        self.lines: list[str] = []
        self.asked: list[tuple[Session, float]] = []
        self._make_session = make_session

    async def session(self, **session_options: Any) -> Session:
        if self._make_session is None:
            raise AssertionError("this probe opens a session: pass make_session=")
        session = self._make_session(**session_options)
        self.sessions.append((session_options, session))
        return session

    async def caller_audio(self, text: str) -> bytes:
        return vox.encode(text, self.fmt)

    def spoken_within(self, session: Session, seconds: float) -> bool:
        self.asked.append((session, seconds))
        return self.spoken.pop(0) if self.spoken else False

    def log(self, line: str) -> None:
        self.lines.append(line)
