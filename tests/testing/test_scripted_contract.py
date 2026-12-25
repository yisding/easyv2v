"""The scripted model passes the suite that every real adapter passes, in all four rows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from easyv2v.testing.script import Fault, Rule
from easyv2v.testing.scripted import ScriptedVoiceModel
from tests.contract import model_contract as contract
from tests.support import ROW_NAMES


class Handle:
    """ServerHandle over the scripted model itself: `received` holds the ops as mappings."""
    def __init__(self, model: ScriptedVoiceModel) -> None:
        self.model = model

    def rules(self, rules: Sequence[Rule]) -> None:
        self.model._add_rules(rules)

    def fault(self, fault: Fault) -> None:
        self.model._inject(fault)

    @property
    def received(self) -> Sequence[Mapping[str, Any]]:
        return self.model._received


class TestScriptedVoiceModel(contract.VoiceModelContract):
    row_names = ROW_NAMES

    async def make(self, row_name: str) -> tuple[ScriptedVoiceModel, Handle]:
        model = ScriptedVoiceModel(like=row_name)
        return model, Handle(model)
