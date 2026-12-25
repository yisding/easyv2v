"""The support kit: fakes of what a component is given, and builders for the data it is handed.

Everything here works on the bare skeleton of the package, so no test waits for another package's implementation."""

from tests.support.brain import FakeBrainContext, FakeToolGateway
from tests.support.build import (
    ALL_ROW_NAMES,
    ROW_NAMES,
    all_rows,
    assistant,
    caller,
    make_action,
    make_brain_task,
    make_clip,
    make_floor,
    make_row,
    make_setup,
    make_task,
    make_tool,
    make_tool_call,
    make_transport_info,
    make_view,
)
from tests.support.calls import FakeCallHandle, FakeSteering, SimpleFacts
from tests.support.double import calls_to, double, make_parts, script
from tests.support.model import StubLink, StubModel
from tests.support.player import FakeGate, FakeLedger, FakePlayer
from tests.support.probe import FakeProbeContext
from tests.support.runtime import FakeReceipt, FakeRuntime
from tests.support.stand_in import fill, is_stub
from tests.support.transport import FakeTransport

__all__ = [
    "ALL_ROW_NAMES", "ROW_NAMES", "FakeBrainContext", "FakeCallHandle", "FakeGate", "FakeLedger", "FakePlayer",
    "FakeProbeContext", "FakeReceipt", "FakeRuntime", "FakeSteering", "FakeToolGateway", "FakeTransport", "SimpleFacts",
    "StubLink", "StubModel", "all_rows", "assistant", "caller", "calls_to", "double", "fill", "is_stub", "make_action",
    "make_brain_task", "make_clip", "make_floor", "make_parts", "make_row", "make_setup", "make_task", "make_tool",
    "make_tool_call", "make_transport_info", "make_view", "script",
]
