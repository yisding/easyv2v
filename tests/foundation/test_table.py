"""The model table against the two tables of the specification (5.3), and resolve() step by step."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import fields, replace
from typing import Any, NamedTuple

import pytest

from easyv2v.audio.formats import AudioFormat
from easyv2v.audio.resample import can_convert
from easyv2v.errors import EasyV2VError
from easyv2v.models import table
from easyv2v.models.capabilities import NO, Behaviour, Capabilities, Channel, ModelRow, OutputTiming, Setting, Slot
from easyv2v.models.table import model_row, register_model, resolve, resolve_model
from easyv2v.profiles import BALANCED, FAST, STRICT
from easyv2v.types import Floor, Strength
from tests.foundation import spec
from tests.support import ROW_NAMES, StubModel, make_row, make_transport_info
from tests.support.build import (
    ALL_ROW_NAMES,
    BIDI,
    DUPLEX,
    LIVE,
    LIVE_1_1,
    LIVE_AZURE,
    MULAW8,
    PCM16,
    PCM24,
    TURN_BASED,
)

PCM8, ALAW8 = AudioFormat("pcm16", 8_000), AudioFormat("alaw", 8_000)
MEMORY, TWILIO = make_transport_info("memory"), make_transport_info("twilio")


# ---- the capability table ------------------------------------------------------------------------------

LIVE_FORMATS = (PCM24, PCM16, MULAW8, ALAW8)
ADVISORY_ACKED = Channel(Strength.ADVISORY, acked=True, max_tokens=500)
NATIVE = Channel(Strength.NATIVE)
CONFLICTING = Channel(Strength.NATIVE, basis="conflicting")
EVERYONE = frozenset({"caller", "assistant", "app"})
FREE = object()        # "configurable", or "-" where the specification gives no value: nothing to compare

# first cell of the row -> (its other cells as the specification prints them, field -> the four values they mean)
CAPABILITY_TABLE: Mapping[str, tuple[str, Mapping[str, tuple[Any, Any, Any, Any]]]] = {
    "`duplex`": ("full | turns | full | turns", {"duplex": ("full", "turns", "full", "turns")}),
    "`prompt_family` / `speech_text` / `text_order`": (
        "openai-live / raw / ordered | gemini-bidi / wrapped / **unordered** | gemini-duplex / wrapped / ordered | "
        "generic / wrapped / ordered",
        {"prompt_family": ("openai-live", "gemini-bidi", "gemini-duplex", "generic"),
         "speech_text": ("raw", "wrapped", "wrapped", "wrapped"),
         "text_order": ("ordered", "unordered", "ordered", "ordered")}),
    "`append_rule`": ("ADVISORY, acked, 500 tokens, cuts speech: yes | UNSUPPORTED | UNSUPPORTED | NATIVE",
                      {"append_rule": (replace(ADVISORY_ACKED, cuts_speech="yes"), NO, NO, NATIVE)}),
    "`append_fact`": (
        "ADVISORY, acked, 500 tokens | ADVISORY, unacked, `conflicting` (may interrupt) | UNSUPPORTED | NATIVE",
        {"append_fact": (ADVISORY_ACKED, Channel(Strength.ADVISORY, cuts_speech="possible", basis="conflicting"), NO,
                         NATIVE)}),
    "`request_speech`": ("ADVISORY, acked, 500 tokens | NATIVE, unacked | UNSUPPORTED | NATIVE",
                         {"request_speech": (ADVISORY_ACKED, NATIVE, NO, NATIVE)}),
    "`replace_instructions`": ("UNSUPPORTED | NATIVE, unacked, `conflicting` | UNSUPPORTED | NATIVE",
                               {"replace_instructions": (NO, CONFLICTING, NO, NATIVE)}),
    "`replace_tools`": (
        "UNSUPPORTED (no voice tools) | NATIVE, unacked, `conflicting`; lowered as `ReplaceInstructions(tools=...)` | "
        "NATIVE, unacked | NATIVE", {"replace_tools": (NO, CONFLICTING, NATIVE, NATIVE)}),
    "`cancel_generation` / `truncate_history`": (
        "UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | NATIVE",
        {"cancel_generation": (NO, NO, NO, NATIVE), "truncate_history": (NO, NO, NO, NATIVE)}),
    "`manual_turns`": ("UNSUPPORTED | NATIVE (deferred in v0.1: never requested) | UNSUPPORTED | NATIVE",
                       {"manual_turns": (NO, NATIVE, NO, NATIVE)}),
    "`work` / `work_has_text`": (
        "delegation / no | function_call / yes | function_call / yes | function_call / yes",
        {"work": ("delegation", "function_call", "function_call", "function_call"),
         "work_has_text": (False, True, True, True)}),
    "`voice_tools` / `blocking_tools`": (
        "no / no | yes / yes at MINIMAL or unset thinking, **no above** (declared `NON_BLOCKING` then) | yes / no | "
        "yes / yes", {"voice_tools": (False, True, True, True), "blocking_tools": (False, True, False, True)}),
    "`tool_withdrawal`": ("no | yes | no | configurable", {"tool_withdrawal": (False, True, False, FREE)}),
    "`note_cancels_auto_ack`": ("yes | no | no | configurable", {"note_cancels_auto_ack": (True, False, False, FREE)}),
    "`append_limit_tokens`": ("500 (we cap at 400 estimated) | - | - | configurable",
                              {"append_limit_tokens": (500, None, None, FREE)}),
    "`ack_delay_range_ms`": ("(0, 800) | - | - | -", {"ack_delay_range_ms": ((0, 800), None, None, None)}),
    "`output_timing`": ("REALTIME | BURST | AHEAD | BURST",
                        {"output_timing": (OutputTiming.REALTIME, OutputTiming.BURST, OutputTiming.AHEAD,
                                           OutputTiming.BURST)}),
    "`provider_segments` / `silence_floor`": (
        "no / 0.0010 | yes / - | no / 0.0010 | yes / -",
        {"provider_segments": (False, True, False, True), "silence_floor": (0.001, FREE, 0.001, FREE)}),
    "`reports_interruption` / `reports_idle`": (
        "no / no | yes / yes | no / no | yes / yes",
        {"reports_interruption": (False, True, False, True), "reports_idle": (False, True, False, True)}),
    "`transcript_times` / `transcript_complete`": (
        "yes / no | no / no | no / no | configurable",
        {"transcript_times": (True, False, False, FREE), "transcript_complete": (False, False, False, FREE)}),
    "`continuous_input` / `idle_timeout_s`": (
        "yes / - | no / 120 | yes / 60 | no / -",
        {"continuous_input": (True, False, True, False), "idle_timeout_s": (None, 120, 60, None)}),
    "`seed_roles` / `seed_form`": (
        "caller, assistant, app / turns | caller only / **note** | caller, assistant / turns | all / turns",
        {"seed_roles": (EVERYONE, frozenset({"caller"}), frozenset({"caller", "assistant"}), EVERYONE),
         "seed_form": ("turns", "note", "turns", "turns")}),
    "`seed_max_messages` / `seed_max_tokens` / `instructions_max_tokens`": (
        "128 / 8,192 / 16,384 | 1 / 1,000 (our cap) / - | - / - / - | -",
        {"seed_max_messages": (128, 1, None, None), "seed_max_tokens": (8_192, 1_000, None, None),
         "instructions_max_tokens": (16_384, None, None, None)}),
    "`resume` / `make_before_break`": ("none / yes | handle / no | same_id / no | configurable",
                                       {"resume": ("none", "handle", "same_id", FREE),
                                        "make_before_break": (True, False, False, FREE)}),
    "input formats": (
        "pcm16 24k, pcm16 16k, mulaw 8k, alaw 8k; `one_format` | pcm16 16k, pcm16 8k | pcm16 16k | pcm16 24k",
        {"input_formats": (LIVE_FORMATS, (PCM16, PCM8), (PCM16,), (PCM24,)),
         "one_format": (True, False, False, False)}),
    "output formats": ("same as input | pcm16 24k | pcm16 24k | pcm16 24k",
                       {"output_formats": (LIVE_FORMATS, (PCM24,), (PCM24,), (PCM24,))}),
}
NAMING = {                                                  # the table's header names these
    LIVE: ("openai", "gpt-live-1.2", "live-ws"), BIDI: ("gemini", "gemini-live-1", "bidi"),
    DUPLEX: ("gemini", "gemini-live-duplex-1", "live-interactions"), TURN_BASED: ("scripted", "turn-based", "scripted"),
}


def _capability_differences(rows: Mapping[str, ModelRow]) -> list[str]:
    wrong = []
    for _, meaning in CAPABILITY_TABLE.values():
        for name, values in meaning.items():
            for column, value in zip(ROW_NAMES, values, strict=True):
                found = getattr(rows[column].capabilities, name)
                if value is not FREE and (found != value or type(found) is bool and type(value) is not bool):
                    wrong.append(f"{column} {name}: specification {value!r}, table {found!r}")
    return wrong


# ---- the behaviour table -------------------------------------------------------------------------------

class Cell(NamedTuple):
    value: Any
    grade: str                                              # "C", "P" or "D"
    probes: str | None                                      # as the row stores it: "openai:D, openai:G"
    applies: bool = True                                    # False: n/a


WORDS = {"none": None, "unset": None, "not sent": None, "true": True, "false": False}


def _behaviour_table() -> dict[str, list[Cell]]:
    """key -> the cells of the four columns, read from the specification."""
    header, rows = spec.table("Key", after="**Shipped behaviour rows.**")
    assert header == ["Key", "gpt-live-1.2", "gemini-live-1", "gemini-live-duplex-1", "turn-based", "Source"]
    found: dict[str, list[Cell]] = {}
    for row in rows:
        keys = [key.strip().strip("`") for key in row[0].split(" / ")]
        columns = [list(_cells_of(text, len(keys))) for text in row[1:5]]
        for index, key in enumerate(keys):
            found[key] = _meanings(key, [column[index] for column in columns])
    return found


def _cells_of(text: str, keys: int) -> Iterator[tuple[str, str, str | None]]:
    """(value text, grade, probes) for each key of the row. A cell with no grade is one of our own values: D."""
    text = text.replace("**", "").replace("`", "")
    text = re.sub(r" \((?=[a-z])[^)]*\)", "", text)          # "(takes the floor)", "(open call)": remarks, not values
    graded = re.fullmatch(r"(.*?)\.? ([CPD])(?: \[([^\]]+)\])?", text)
    value, grade, probes = graded.groups() if graded else (text, "D", None)
    if probes is not None:
        provider = probes.partition(":")[0] + ":" if ":" in probes else ""
        probes = ", ".join(probe if ":" in probe or not provider else provider + probe for probe in probes.split(", "))
    parts = value.split(" / ") if keys > 1 and " / " in value else [value] * keys
    assert len(parts) == keys, text
    for part in parts:
        yield part, grade, probes


def _meanings(key: str, columns: list[tuple[str, str, str | None]]) -> list[Cell]:
    cells: list[Cell] = []
    for index, (text, grade, probes) in enumerate(columns):
        if text == "n/a":
            cells.append(Cell(None, "D", None, applies=False))
        elif text == "=":                                   # turn-based: the gemini-live-1 value, graded D
            cells.append(Cell(cells[1].value, "D", None))
        else:
            value = cells[index - 1].value if text == "same" else _value(key, text)
            cells.append(Cell(value, "D" if index == 3 else grade, probes))
    return cells


def _value(key: str, text: str) -> Any:
    if key.endswith("_slot"):
        return None if text == "none" else _slot(text)
    if key.endswith("_via"):
        return text                                         # here "none" is one of the literal values
    pairs = [pair.rsplit(" ", 1) for pair in re.sub(r",(?=\d{3})", "", text).split(", ")]
    if all(len(pair) == 2 and pair[0] in ("brisk", "normal", "patient") for pair in pairs):
        return {name: _value("", value) for name, value in pairs}
    if text.startswith("("):
        return tuple(text.strip("()").split(", "))
    if re.fullmatch(r"[\d.,]+", text):
        number = float(text.replace(",", ""))
        return {"normal": number} if key == "settle_ms" else number
    assert re.fullmatch(r"[a-z_ ]+", text), f"{key}: cannot read {text!r}"
    return WORDS.get(text, text)


def _slot(text: str) -> Slot:
    if text == "every floor":
        return Slot(frozenset(Floor), None)
    found = re.fullmatch(r"send in ([A-Z, ]+?)(?:; hold in ([A-Z, ]+?))?; cap (\d+) s; (send|expire)", text)
    assert found, text
    send, hold, cap, at_cap = found.groups()
    return Slot(_floors(send), float(cap), "send" if at_cap == "send" else "expire", _floors(hold or ""))


def _floors(names: str) -> frozenset[Floor]:
    return frozenset(Floor[name] for name in names.split(", ") if name)


def _sources() -> dict[str, str]:
    """key -> the Source cell of its row, as printed; "" where the specification prints a dash."""
    _, rows = spec.table("Key", after="**Shipped behaviour rows.**")
    return {key.strip().strip("`"): "" if row[5] == "-" else row[5] for row in rows for key in row[0].split(" / ")}


GRADES = {"C": {"confirmed", "documented"}, "P": {"provisional"}, "D": {"design"}}


def _cell_differences(where: str, cell: Cell, setting: Setting[Any], source: str) -> list[str]:
    if cell.applies == setting.source.startswith("n/a: "):
        return [f"{where}: n/a in only one of the two"]
    wrong = []
    if setting.source.removeprefix("n/a: ") != source:
        wrong.append(f"{where}: source {source!r}, table {setting.source!r}")
    if cell.applies and (setting.value != cell.value or isinstance(setting.value, bool) != isinstance(cell.value, bool)):
        wrong.append(f"{where}: specification {cell.value!r}, table {setting.value!r}")
    if setting.grade not in GRADES[cell.grade]:
        wrong.append(f"{where}: grade {cell.grade}, table {setting.grade}")
    if setting.probe != cell.probes:
        wrong.append(f"{where}: probe {cell.probes}, table {setting.probe}")
    return wrong


def _behaviour_differences(rows: Mapping[str, ModelRow]) -> list[str]:
    wrong = []
    sources = _sources()
    for key, cells in _behaviour_table().items():
        settings = [getattr(rows[column].behaviour, key) for column in ROW_NAMES]
        real = [setting.value for cell, setting in zip(cells, settings, strict=True) if cell.applies]
        for column, cell, setting in zip(ROW_NAMES, cells, settings, strict=True):
            wrong += _cell_differences(f"{column} {key}", cell, setting, sources[key])
            if not cell.applies and setting.value not in real:
                wrong.append(f"{column} {key}: n/a must store a value of a row that has the key, not {setting.value!r}")
    return wrong


def test_table_rows_match_spec() -> None:
    header, printed = spec.table("Field", after="**Shipped capability rows**")
    assert header[1:] == ["openai/gpt-live-1.2", "gemini/gemini-live-1 (Bidi)", "gemini/gemini-live-duplex-1 (LI)",
                          "scripted `turn-based`"]
    assert {row[0]: " | ".join(row[1:]) for row in printed} == {
        first: cells for first, (cells, _) in CAPABILITY_TABLE.items()}, "the specification's table has changed"
    named = {name for _, meaning in CAPABILITY_TABLE.values() for name in meaning}
    assert named | {"provider", "model", "surface"} == {field.name for field in fields(Capabilities)}
    assert set(_behaviour_table()) == {field.name for field in fields(Behaviour)}

    rows = {name: make_row(name) for name in ALL_ROW_NAMES}
    assert _capability_differences(rows) == []
    assert _behaviour_differences(rows) == []
    for name, naming in NAMING.items():
        caps = rows[name].capabilities
        assert (caps.provider, caps.model, caps.surface) == naming
    assert all(row.known for row in rows.values())

    # the two rows described in the paragraph between the tables
    live = rows[LIVE]
    assert replace(rows[LIVE_1_1].capabilities, model="gpt-live-1.2") == live.capabilities
    assert replace(rows[LIVE_AZURE].capabilities, provider="azure-openai") == rows[LIVE_AZURE].capabilities
    assert replace(rows[LIVE_AZURE].capabilities, provider="openai") == live.capabilities
    assert _changed(live, rows[LIVE_1_1]) == {"unprompted_via": "speech", "untrusted_unprompted_via": "speech"}
    assert rows[LIVE_1_1].behaviour.unprompted_via.grade == "confirmed"
    assert _changed(live, rows[LIVE_AZURE]) == {"eagerness": None}


def _changed(base: ModelRow, other: ModelRow) -> dict[str, Any]:
    pairs = {field.name: (getattr(base.behaviour, field.name), getattr(other.behaviour, field.name))
             for field in fields(Behaviour)}
    return {name: found.value for name, (wanted, found) in pairs.items() if wanted != found}


def test_table_comparison_sees_a_change() -> None:
    """Every behaviour cell is really compared: changing any one value, grade, probe or source is reported."""
    rows = {name: make_row(name) for name in ROW_NAMES}
    for column in ROW_NAMES:
        for field in fields(Behaviour):
            setting = getattr(rows[column].behaviour, field.name)
            for wrong in (replace(setting, value="?"), replace(setting, grade="override"), replace(setting, probe="?"),
                          replace(setting, source=setting.source + "?")):
                behaviour = replace(rows[column].behaviour, **{field.name: wrong})
                assert _behaviour_differences({**rows, column: replace(rows[column], behaviour=behaviour)})


def test_every_provisional_cell_names_a_probe_of_its_own_provider() -> None:
    own_probe = {"openai": r"openai:[A-Z]( arm \d+)?", "azure-openai": r"openai:[A-Z]( arm \d+)?", "gemini": r"gem-\d+"}
    for name in ALL_ROW_NAMES:
        row = make_row(name)
        for field in fields(Behaviour):
            setting = getattr(row.behaviour, field.name)
            if setting.grade == "provisional":
                assert setting.probe, f"{name} {field.name} is provisional and names no probe"
            for probe in (setting.probe or "").split(", ") if setting.probe else ():
                assert re.fullmatch(own_probe[row.capabilities.provider], probe), f"{name} {field.name}: {probe}"


# ---- resolve() -----------------------------------------------------------------------------------------

def test_resolve_steps() -> None:
    model = StubModel(BIDI)
    plain = resolve(model, profile=BALANCED, transport=MEMORY)
    assert plain.model is model and plain.row == make_row(BIDI)
    assert plain.row.capabilities.blocking_tools

    # step 2: overrides change the behaviour half, with grade "override", and nothing else
    changed = resolve(model, profile=BALANCED, transport=MEMORY, overrides={"handoff_grace_s": 1.0, "stage_via": "fact"})
    behaviour = changed.row.behaviour
    assert (behaviour.handoff_grace_s.value, behaviour.handoff_grace_s.grade) == (1.0, "override")
    assert (behaviour.stage_via.value, behaviour.stage_via.grade) == ("fact", "override")
    assert set(_changed(plain.row, changed.row)) == {"handoff_grace_s", "stage_via"}
    assert changed.row.capabilities == plain.row.capabilities

    # step 3: the thinking level picks the row again, and the other overrides survive it
    low = resolve(model, profile=BALANCED, transport=MEMORY, overrides={"thinking_level": "low", "handoff_grace_s": 1.0})
    assert not low.row.capabilities.blocking_tools
    assert low.row.capabilities == make_row(BIDI, thinking_level="low").capabilities
    assert low.row.behaviour.handoff_grace_s.value == 1.0
    assert resolve(model, profile=BALANCED, transport=MEMORY,
                   overrides={"thinking_level": "minimal"}).row.capabilities.blocking_tools

    # step 4: patience is the keyword, else the profile's
    assert plain.patience == "normal"
    assert resolve(model, profile=FAST, transport=MEMORY).patience == "brisk"
    assert resolve(model, profile=FAST, patience="patient", transport=MEMORY).patience == "patient"

    # step 7: setup() takes what the row and the patience say, and lets the model check it
    setups = {patience: resolve(model, profile=BALANCED, patience=patience, transport=MEMORY).setup(instructions="Hi.")
              for patience in ("brisk", "normal", "patient")}
    assert {patience: setup.end_silence_ms for patience, setup in setups.items()} == {
        "brisk": 500, "normal": 800, "patient": 1_200}
    assert model.checked == list(setups.values())
    assert setups["normal"].eagerness is None               # n/a on this row: the field is not sent
    assert low.setup(instructions="Hi.").thinking_level == "low"
    live = {name: resolve(StubModel(name), profile=BALANCED, patience="patient", transport=MEMORY).setup(instructions="Hi.")
            for name in (LIVE, LIVE_AZURE)}
    assert live[LIVE].eagerness == "low" and live[LIVE].end_silence_ms is None and live[LIVE].ack_delay_ms is None
    assert live[LIVE_AZURE].eagerness is None
    assert resolve(StubModel(DUPLEX), profile=BALANCED, transport=MEMORY).setup(instructions="Hi.").thinking_level == "low"
    # the keys an adapter cannot read from its shipped row once they are overridden travel in the setup too
    bidi = setups["normal"]
    assert (bidi.vad_prefix_ms, bidi.vad_sensitivity, bidi.repair_tool_names, bidi.language) == (100, ("HIGH", "HIGH"), True, None)
    tuned = resolve(model, profile=BALANCED, transport=MEMORY, overrides={
        "vad_prefix_ms": 300, "vad_sensitivity": ("LOW", "HIGH"), "repair_tool_names": False}).setup(
            instructions="Hi.", language="de")
    assert (tuned.vad_prefix_ms, tuned.vad_sensitivity, tuned.repair_tool_names, tuned.language) == (300, ("LOW", "HIGH"), False, "de")
    assert tuned.digest() != bidi.digest()
    assert (live[LIVE].vad_prefix_ms, live[LIVE].vad_sensitivity, live[LIVE].repair_tool_names) == (None, None, False)


def test_names_resolve_and_register(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_model("gpt-live-1.2") == resolve_model(LIVE) == ("openai", "gpt-live-1.2")
    assert resolve_model("gemini-live-1") == ("gemini", "gemini-live-1")
    for name in ("gpt-live-1.3", "acme/voice", ""):
        with pytest.raises(EasyV2VError) as raised:
            resolve_model(name)
        assert raised.value.code == "EASYV2V_E102"
    monkeypatch.setattr(table, "_registered", {})
    built: list[str] = []

    def build(name: str) -> StubModel:
        built.append(name)
        return StubModel(TURN_BASED)

    register_model("acme/voice", build)
    assert resolve("acme/voice", profile=BALANCED, transport=MEMORY).row == make_row(TURN_BASED)
    assert built == ["voice"]


def test_override_typo_is_e107() -> None:
    with pytest.raises(EasyV2VError) as raised:
        resolve(StubModel(), profile=BALANCED, transport=MEMORY, overrides={"note_slott": None})
    assert raised.value.code == "EASYV2V_E107"
    assert "note_slot" in str(raised.value)


def test_range_validation_before_connect() -> None:
    def code(name: str, **overrides: Any) -> str:
        model = StubModel(name)
        with pytest.raises(EasyV2VError) as raised:
            resolve(model, profile=BALANCED, transport=MEMORY, overrides=overrides)
        assert model.links == [] and model.checked == []
        return raised.value.code

    assert code(LIVE, ack_delay_ms=801) == code(LIVE, ack_delay_ms=-1) == "EASYV2V_E103"
    assert code(BIDI, ack_delay_ms=100) == "EASYV2V_E103"                  # no such field on this row
    assert code(DUPLEX, thinking_level="minimal") == "EASYV2V_E110"
    assert code(BIDI, thinking_level="extreme") == code(LIVE, thinking_level="low") == "EASYV2V_E110"
    for delay in (0, 800):
        chosen = resolve(StubModel(), profile=BALANCED, transport=MEMORY, overrides={"ack_delay_ms": delay})
        assert chosen.setup(instructions="Hi.").ack_delay_ms == delay

    # the order of the steps: an unknown key (2) before a patience (4), formats (5) before ranges (6)
    odd = replace(MEMORY, input_formats=(AudioFormat("pcm16", 11_025),))
    steps: tuple[tuple[str | None, Any, dict[str, Any], str], ...] = (
        ("hasty", MEMORY, {"note_slott": None}, "EASYV2V_E107"), ("hasty", odd, {}, "EASYV2V_E101"),
        (None, odd, {"thinking_level": "minimal"}, "EASYV2V_E103"))
    for patience, transport, overrides, wanted in steps:
        with pytest.raises(EasyV2VError) as raised:
            resolve(StubModel(DUPLEX), profile=BALANCED, patience=patience, transport=transport, overrides=overrides)
        assert raised.value.code == wanted, (patience, overrides)


@pytest.mark.parametrize(("name", "family"), [
    ("openai/gpt-live-1.2-2026-11-20", LIVE), ("gemini/gemini-live-1-preview", BIDI),
    ("gemini/gemini-live-duplex-1-preview", DUPLEX), ("azure-openai/gpt-live-9", LIVE_AZURE)])
def test_unknown_model_gets_family_row_and_w101(name: str, family: str) -> None:
    with pytest.warns(UserWarning, match="W101") as warned:
        row = resolve(StubModel(name), profile=BALANCED, transport=MEMORY).row
    assert len(warned) == 1 and name in str(warned[0].message)
    base = make_row(family)
    assert not row.known
    assert row.capabilities == replace(base.capabilities, model=name.partition("/")[2])
    for field in fields(Behaviour):
        found, wanted = getattr(row.behaviour, field.name), getattr(base.behaviour, field.name)
        assert (found.value, found.grade) == (wanted.value, "provisional"), field.name


def test_profile_and_row_combine_by_and() -> None:
    """Recovery and re-offer run when the profile AND the row say so. So neither may overwrite the other: resolve()
    leaves the row alone whatever the profile, and each side can switch the feature off by itself."""
    for key in ("recover_handoffs", "reoffer_unheard"):
        outcomes = {}
        for in_profile in (True, False):
            for in_row in (True, False):
                profile = BALANCED.with_(**{key: in_profile})
                row = resolve(StubModel(), profile=profile, transport=MEMORY, overrides={key: in_row}).row
                assert getattr(profile, key) is in_profile and getattr(row.behaviour, key).value is in_row
                outcomes[in_profile, in_row] = getattr(profile, key) and getattr(row.behaviour, key).value
        assert outcomes == {(True, True): True, (True, False): False, (False, True): False, (False, False): False}
    for name in ROW_NAMES:                                  # profiles never change a slot, or any other value of the row
        assert len({repr(resolve(StubModel(name), profile=profile, transport=MEMORY).row)
                    for profile in (FAST, BALANCED, STRICT)}) == 1


def test_format_negotiation() -> None:
    def formats(name: str, transport: Any) -> tuple[AudioFormat, ...]:
        chosen = resolve(StubModel(name), profile=BALANCED, transport=transport)
        setup = chosen.setup(instructions="Hi.")
        assert (setup.input_format, setup.output_format) == (chosen.model_in, chosen.model_out)
        return chosen.model_in, chosen.model_out, chosen.transport_in, chosen.transport_out

    assert formats(LIVE, MEMORY) == (PCM24, PCM24, PCM24, PCM24)
    assert formats(BIDI, MEMORY) == (PCM16, PCM24, PCM16, PCM24)            # each direction on its own
    # nothing shared: each side keeps its own first format, and the session converts
    assert formats(DUPLEX, TWILIO) == (PCM16, PCM24, MULAW8, MULAW8)
    assert can_convert(MULAW8, PCM16) and can_convert(PCM24, MULAW8)
    # the model's preference order decides, not the transport's
    assert formats(LIVE, replace(MEMORY, input_formats=(PCM16, PCM24), output_formats=(PCM16, PCM24)))[0] == PCM24
    # one_format: only a format that fits both directions counts
    assert formats(LIVE, replace(MEMORY, input_formats=(PCM24, PCM16), output_formats=(PCM16,))) == (PCM16,) * 4
    # no path
    odd = replace(MEMORY, input_formats=(AudioFormat("pcm16", 11_025),))
    with pytest.raises(EasyV2VError) as raised:
        resolve(StubModel(DUPLEX), profile=BALANCED, transport=odd)
    assert raised.value.code == "EASYV2V_E103"


def test_twilio_negotiates_pcmu_end_to_end() -> None:
    chosen = resolve(StubModel(LIVE), profile=BALANCED, transport=TWILIO)
    assert (chosen.model_in, chosen.model_out, chosen.transport_in, chosen.transport_out) == (MULAW8,) * 4


def test_model_row_is_pure() -> None:
    assert model_row("openai", "gpt-live-1.2") == model_row("openai", "gpt-live-1.2")
    with pytest.raises(EasyV2VError) as raised:
        model_row("acme", "voice")
    assert raised.value.code == "EASYV2V_E102"
