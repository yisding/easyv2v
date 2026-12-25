"""The test kit: a scripted voice, a scripted agent, a scripted caller and assertions, on a virtual clock."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from easyv2v.testing.asserts import (
        assert_event as assert_event,
        assert_every_answer_told as assert_every_answer_told,
        assert_every_handoff_answered as assert_every_handoff_answered,
        assert_heard as assert_heard,
        assert_longest_silence as assert_longest_silence,
        assert_no_added_delay as assert_no_added_delay,
        assert_not_heard as assert_not_heard,
        assert_receipt as assert_receipt,
        assert_steer_latency as assert_steer_latency,
        assert_task as assert_task,
        assert_tool_denied as assert_tool_denied,
        assert_tool_ran as assert_tool_ran,
        assert_wire as assert_wire,
    )
    from easyv2v.testing.brain import (
        Ask as Ask,
        Call as Call,
        ScriptedBrain as ScriptedBrain,
        Wait as Wait,
    )
    from easyv2v.testing.caller import Caller as Caller
    from easyv2v.testing.rehearse import rehearse as rehearse
    from easyv2v.testing.scenario import run_scenario as run_scenario
    from easyv2v.testing.script import (
        Fault as Fault,
        at as at,
        on_answer as on_answer,
        on_caller as on_caller,
        on_guide as on_guide,
        on_note as on_note,
        on_silence as on_silence,
        on_start as on_start,
        on_stop_order as on_stop_order,
        on_tell as on_tell,
    )
    from easyv2v.testing.scripted import ScriptedVoiceModel as ScriptedVoiceModel

# module -> the names it provides; nothing is imported before one of them is used
_EXPORTS: dict[str, str] = {
    "easyv2v.testing.scripted": "ScriptedVoiceModel",
    "easyv2v.testing.brain": "ScriptedBrain Wait Call Ask",
    "easyv2v.testing.caller": "Caller",
    "easyv2v.testing.script": (
        "Fault on_start on_caller on_note on_guide on_tell on_answer on_stop_order on_silence at"
    ),
    "easyv2v.testing.asserts": (
        "assert_heard assert_not_heard assert_receipt assert_event assert_task assert_tool_denied "
        "assert_tool_ran assert_wire assert_steer_latency assert_no_added_delay assert_every_handoff_answered "
        "assert_every_answer_told assert_longest_silence"
    ),
    "easyv2v.testing.rehearse": "rehearse",
    "easyv2v.testing.scenario": "run_scenario",
}
_HOME = {name: module for module, names in _EXPORTS.items() for name in names.split()}
__all__ = list(_HOME)


def __getattr__(name: str) -> Any:
    module = _HOME.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


class _Package(ModuleType):
    """`rehearse` is both a submodule and the function it exports. Importing the submodule must not hide the function."""
    def __setattr__(self, name: str, value: object) -> None:
        if isinstance(value, ModuleType) and name in _HOME:
            value = getattr(value, name)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package
