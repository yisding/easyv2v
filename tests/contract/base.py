"""The base classes of the shared contract suites. A subject implements the hook; the suite's owner writes the bodies.

A suite is a class of test bodies with the name of its base class, in the module of its owner:

    tests/contract/model_contract.py        class VoiceModelContract(base.VoiceModelContract)
    tests/contract/transport_contract.py    class TransportContract(base.TransportContract)
    tests/contract/brain_contract.py        class BrainContract(base.BrainContract)

Each subject derives a `Test...` class from the suite and implements the hook, so every subject runs the same tests.
A subject that is written before its suite imports it like this, and its class is skipped until the suite exists:

    contract = pytest.importorskip("tests.contract.model_contract")

    class TestGPTLive(contract.VoiceModelContract):
        row_names = ("openai/gpt-live-1.2",)
        async def make(self, row_name): ...
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

if TYPE_CHECKING:
    from easyv2v.brains.protocol import Brain
    from easyv2v.models.protocol import VoiceModel
    from easyv2v.testing.script import Fault, Rule
    from easyv2v.tools import ToolSpec
    from easyv2v.transports.protocol import Playhead, Transport


class ServerHandle(Protocol):
    """What a contract test may ask of whatever stands behind the model: the scripted model itself, or a fake server."""
    def rules(self, rules: Sequence[Rule]) -> None: ...
    def fault(self, fault: Fault) -> None: ...
    @property
    def received(self) -> Sequence[Mapping[str, Any]]: ...     # wire frames, or ops as dicts for the scripted model


class VoiceModelContract:
    row_names: ClassVar[tuple[str, ...]]
    async def make(self, row_name: str) -> tuple[VoiceModel, ServerHandle]:        # the hook each subject implements
        raise NotImplementedError(f"{type(self).__name__} must implement make()")


class TransportContract:
    async def make(self, *, faults: Sequence[str] = ()) -> tuple[Transport, Callable[[Playhead], None]]:
        # the transport plus a function that injects a remote playhead report
        raise NotImplementedError(f"{type(self).__name__} must implement make()")


class BrainContract:
    def make_brain(self, tools: Sequence[ToolSpec], *, needs_approval: Sequence[str] = (),
                   script: Sequence[Any] = ()) -> Brain:   # an agent of the subject's framework wired to its test model
        raise NotImplementedError(f"{type(self).__name__} must implement make_brain()")
