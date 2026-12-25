"""What VoiceApp refuses, where it refuses it, and what check() reports."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from easyv2v import app as app_module
from easyv2v.app import SessionOptions, VoiceApp
from easyv2v.audio.formats import AudioFormat
from easyv2v.brains import tool_loop
from easyv2v.brains.protocol import BrainInfo, BrainThread, ToolControl
from easyv2v.cli.main import MODELS
from easyv2v.errors import EasyV2VError, Issue, add_extras, error
from easyv2v.models.gpt_live import GPTLive
from easyv2v.models.table import model_row, resolve_model
from easyv2v.oversight import Block, Monitor, Speech
from easyv2v.profiles import FAST
from easyv2v.session.session import Session
from easyv2v.steering.directives import Say
from easyv2v.steering.stages import Stage
from easyv2v.testing import ScriptedVoiceModel
from easyv2v.tools import ToolRule, tool
from easyv2v.transports.local import LocalTransport
from easyv2v.view import Facts
from tests.support import FakeTransport, StubModel, make_clip

PERSONA = "You are the receptionist of Bright Dental."
KEYLESS = ("EASYV2V_E201",)


@tool
def find_slots(day: str) -> str:
    """Find the free slots of a day."""
    return "9:30"


@tool
def book_slot(day: str) -> str:
    """Book a slot."""
    return "booked"


def agent(request: str) -> str:
    return "done"


async def chat(messages: Any, tools: Any) -> Any:
    raise AssertionError("no test runs the agent")


@dataclass
class DeskBrain:
    """An agent with a chosen BrainInfo. It is never run."""
    info: BrainInfo

    async def open(self, conversation_id: str) -> BrainThread:
        raise AssertionError("checking an app opens nothing")


def desk(control: ToolControl = ToolControl.INTERCEPT, **more: Any) -> DeskBrain:
    return DeskBrain(BrainInfo(name="desk", tools=control, memory="thread", **{
        "tool_list": (("find_slots", ""), ("book_slot", "")), **more}))


def app(**options: Any) -> VoiceApp:
    return VoiceApp(PERSONA, **{"model": StubModel(), **options})


def raised(make: Callable[[], object]) -> EasyV2VError:
    with pytest.raises(EasyV2VError) as caught:
        make()
    return caught.value


def issue(checked: VoiceApp, code: str) -> Issue:
    found = [item for item in checked.check() if item.code == f"EASYV2V_{code}"]
    assert len(found) == 1, checked.check()
    return found[0]


def codes(checked: VoiceApp) -> set[str]:
    return {item.code.removeprefix("EASYV2V_") for item in checked.check()}


def test_voiceapp_validation_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    # E101: an unknown keyword, with the nearest one, and an agent where the persona belongs
    misspelled: Mapping[str, Any] = {"greting": "Hello"}
    unknown = raised(lambda: app(**misspelled))
    assert unknown.code == "EASYV2V_E101" and "greting" in unknown.message and "greeting" in unknown.message + unknown.fix
    not_text: Any = agent
    persona = raised(lambda: VoiceApp(not_text))
    assert persona.code == "EASYV2V_E101" and "agent=" in persona.fix

    # E106: tools on a voice that cannot call any. The fix shows both working forms
    no_agent = raised(lambda: app(tools=[find_slots]))
    assert no_agent.code == "EASYV2V_E106" and "Agent(MY_MODEL, tools=[...])" in no_agent.fix
    assert "tool_loop(chat, tools=[...])" in no_agent.fix
    assert "E106" not in codes(app(tools=[find_slots], model=ScriptedVoiceModel(like="gemini/gemini-live-1")))

    # E107: a behaviour key and a tool that do not exist
    assert "note_slot" in issue(app(behaviour={"note_slott": 1}), "E107").fix
    assert "book_slot" in issue(app(agent=desk(), tool_rules={"bok_slot": ToolRule()}), "E107").fix

    # E108: rules that nothing could enforce
    assert issue(app(agent=desk(ToolControl.NONE), tool_rules={"book_slot": ToolRule()}), "E108").blocking
    confirm = {"book_slot": ToolRule(confirm="Shall I book {day}?")}
    assert "book_slot" in issue(app(agent=desk(ToolControl.ABORT), tool_rules=confirm), "E108").message
    assert "E108" not in codes(app(agent=desk(ToolControl.INTERCEPT), tool_rules=confirm))

    # E110: thinking that the row forbids, and guidance that would not fit an append
    assert issue(app(model="gemini/gemini-live-duplex-1", behaviour={"thinking_level": "minimal"}), "E110").blocking
    assert issue(app(stages=[Stage("talk", "word " * 900)]), "E110").blocking

    # E112: objects of one call
    call = Session(model=StubModel(), transport=FakeTransport(), journal=False)
    live_objects: tuple[dict[str, Any], ...] = (
        {"agent": call}, {"deps": call}, {"facts": Facts({})}, {"deps": FakeTransport()},
        {"directors": [SimpleNamespace(review=agent, session=call)]}, {"conversation_id": "the-same-for-all"})
    for options in live_objects:
        live = raised(partial(app, **options))
        assert live.code == "EASYV2V_E112" and ("factory" in live.fix or "function" in live.fix), options

    # E201: names the key, and another one that was found; a key makes it go away
    monkeypatch.setenv("GEMINI_API_KEY", "g-secret")
    missing = issue(VoiceApp(PERSONA), "E201")
    assert "OPENAI_API_KEY" in missing.message + missing.fix and "GEMINI_API_KEY" in missing.message + missing.fix
    assert missing.blocking and "g-secret" not in repr(missing)
    assert "E201" not in codes(VoiceApp(PERSONA, model=GPTLive(api_key="test")))

    # E202: the microphone needs an extra, and the line that adds it is printed
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    extra = raised(lambda: asyncio.run(app().serve("local")))
    assert extra.code == "EASYV2V_E202" and extra.fix == add_extras("local")

    # W107: nobody told the voice what its backend does
    vague = issue(app(agent=agent), "W107")
    assert "agent_can" in vague.fix and not vague.blocking
    assert "W107" not in codes(app(agent=agent, agent_can=["look up bookings"])) | codes(app(agent=desk()))


def test_check_reports_every_problem_at_once() -> None:
    broken = VoiceApp(PERSONA, stages=[Stage("a", exits=("nowhere",))], agent=object(), behaviour={"note_slott": 1})
    assert codes(broken) >= {"E111", "E104", "E107"}
    broken = VoiceApp(PERSONA, agent=desk(), tool_rules={"bok_slot": ToolRule()})
    assert codes(broken) == {"E201", "E107"}                      # the missing key hides nothing


def test_check_opens_nothing_and_calls_no_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    def never(*_: object) -> Any:
        raise AssertionError("check() must not run the app's own code")
    model = StubModel()
    app(model=model, agent=agent, facts=never, deps=never, conversation_id=never, briefing=never).check()
    assert model.links == [] and list(tmp_path.iterdir()) == []


def test_warnings_of_the_app_as_a_whole() -> None:
    duplex = "gemini/gemini-live-duplex-1"
    hold = Monitor(lambda speech: None, mode="hold")
    steps = "\n".join(f"{number}. Do a thing." for number in range(1, 9))
    cases: dict[str, dict[str, Any]] = {
            "W101": {"model": "openai/gpt-live-9"}, "W102": {"model": duplex, "behaviour": {"eagerness": "high"}},
            "W104": {"model": duplex, "agent": agent}, "W106": {"agent": desk(needs_approval=frozenset({"book_slot"}))},
            "W108": {"model": "gemini/gemini-live-1", "patience": "brisk"}, "W110": {"monitors": [hold], "profile": "fast"},
            "E411": {"model": duplex, "agent": desk(), "read_only": ["find_slots"]}}
    for code, options in cases.items():
        found = issue(app(**options), code)
        assert not found.blocking and found.fix, code
    assert "W103" in codes(VoiceApp(steps, model=StubModel())) and "W103" not in codes(app())
    assert FAST.hold == "never" and "W110" not in codes(app(monitors=[hold]))
    answered = app(agent=desk(needs_approval=frozenset({"book_slot"})), approvals=lambda call: None)
    assert "W106" not in codes(answered)                          # the app's own code answers those pauses


def test_notes_of_the_agent_are_listed_once_by_code() -> None:
    noted = app(agent=desk(notes=("W105: no memory", "W105: said again", "W999: not one of ours", "just a remark")))
    assert codes(noted) == {"W105"}
    found = issue(noted, "W105")                                  # issue() also checks that there is one
    assert not found.blocking and found.message == error("W105").message and found.fix


def test_a_language_without_phrases() -> None:
    found = issue(app(language="xx"), "W111")
    assert "'xx'" in found.message and found.fix and not found.blocking
    for known in ({}, {"language": None}, {"language": "en-GB"}):
        assert "W111" not in codes(app(**known))


def test_an_unplayable_greeting_clip_is_reported() -> None:
    clip = make_clip(fmt=AudioFormat("pcm16", 44_100))
    assert issue(app(greeting=clip), "E103").blocking
    assert codes(app(greeting=make_clip())) == set()


def test_a_greeting_that_reads_like_an_instruction() -> None:
    for text in ("Greet the caller warmly.", "Say hello and ask how you can help", "please introduce yourself",
                 "Ask the caller how you can help.", "Tell them that we are open."):
        assert text in issue(app(greeting=text), "W109").message
    for text in ("Hello, this is Bright Dental.", "Tell me, how can I help?", "Good morning! What can I do for you?",
                 "Ask me anything about our opening hours.", "Ask us about whitening."):
        assert "W109" not in codes(app(greeting=text))


def test_a_bare_string_where_a_list_is_expected() -> None:
    assert raised(lambda: app(read_only="find_slots")).fix == "write read_only=['find_slots']"
    assert raised(lambda: app(tools=find_slots)).fix == "write tools=[find_slots]"
    one = raised(lambda: app(stages=Stage("talk")))                # an object: its class is not what belongs into the list
    assert one.message == "stages= takes a list, not a Stage" and one.fix == "put it into a list: stages=[...]"


def test_voiceapp_options_match_session() -> None:
    session = inspect.signature(Session.__init__).parameters
    shared = {"self", "model", "transport", "instructions", "agent", "facts", "deps", "conversation_id"}
    assert set(SessionOptions.__annotations__) == set(session) - shared
    own = inspect.signature(VoiceApp.__init__).parameters
    assert {"model", "instructions", "agent", "facts", "deps", "conversation_id"} < set(own)
    for name in ("model", "agent", "instructions"):
        assert own[name].default == session[name].default


def test_a_monitor_function_with_state_is_fine() -> None:
    banned = {"guaranteed"}
    app(monitors=[Monitor(lambda speech: _find(speech, banned))], agent=tool_loop(chat, tools=[find_slots])).check()


def _find(speech: Speech, banned: set[str]) -> Block | None:
    return Block("banned") if banned & set(speech.new.split()) else None


def test_serve_refuses_before_it_opens_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    wrong: Any = "phone"
    assert raised(lambda: app().run(wrong)).code == "EASYV2V_E101"
    assert raised(lambda: VoiceApp(PERSONA).run("browser")).code == "EASYV2V_E201"
    assert raised(lambda: app().run("browser", host="0.0.0.0")).code == "EASYV2V_E204"
    several = raised(lambda: VoiceApp(PERSONA, agent=desk(), tool_rules={"bok_slot": ToolRule()}).run("browser"))
    told = [str(several), *several.__notes__]                      # one start names them all
    assert len(told) == 2 and all(any(code in text and "Fix: " in text for text in told) for code in ("E201", "E107"))


# ---- what a test of the types would have caught, at run time -------------------------------------------------------

def test_values_of_the_wrong_kind_are_coded_errors() -> None:
    def check(speech: Speech) -> None: ...
    wrong: dict[str, tuple[Any, str]] = {
        "monitors": ([check], "Monitor(check)"), "tool_rules": ({"book_slot": "read"}, "ToolRule("), "behaviour": (["x"], "mapping"),
        "provider_options": ([1], "mapping"), "bridge": ("patient", "BridgePolicy"), "limits": (5, "Limits"),
        "facts": ([1], "facts=lambda"), "idle": (30, "IdlePolicy(after_s="), "greeting": (5, "Clip"), "briefing": (["a"], "async function"),
        "speaker": ("alloy", 'voice="..."'), "approvals": (True, "gate="), "triage": (True, "ConversationView"), "journal": (None, "path"),
        "voice": (5, "name"), "language": (5, '"en"'), "profile": (5, '"balanced"')}
    for name, (value, hint) in wrong.items():
        problem = raised(partial(app, **{name: value}))
        assert problem.code == "EASYV2V_E101" and f"{name}= takes" in problem.message and hint in problem.fix, name
    assert "check" in raised(lambda: app(monitors=[check])).message               # it names what it was given
    as_model = raised(lambda: app(model=agent))                                   # the agent where the voice belongs
    assert as_model.code == "EASYV2V_E102" and "agent=" in as_model.fix
    assert codes(app(tool_rules=None, behaviour=None, provider_options=None, facts=None)) == set()    # as Session takes them
    for idle in ("off", {"after_s": 5}):
        assert "idle=None" in raised(partial(app, idle=idle)).fix
    override: Any = {"idle": 30}
    assert raised(lambda: app().session(FakeTransport(), **override)).code == "EASYV2V_E101"           # also for one call
    app(idle=None, greeting=None, briefing=None, speaker=None, approvals=None, triage=None, voice=None, language=None).check()


def test_behaviour_values_have_the_kind_that_the_table_declares() -> None:
    wrong = {"update_after_s": "soon", "settle_ms": 400, "allow_writes": "yes", "recover_handoffs": 1, "note_slot": 3.0,
             "stage_via": "email", "ack_delay_ms": 400.5, "vad_sensitivity": ("LOW",), "barge_confirm_ms": True, "duplex_style": "LOW",
             "end_silence_ms": {"brisk": 500}, "thinking_level": 2}
    for key, value in wrong.items():
        problem = raised(partial(app, behaviour={key: value}))
        assert problem.code == "EASYV2V_E101" and key in problem.message and repr(value) in problem.message, key
    assert "'rule' or 'replace' or 'fact' or 'none'" in raised(lambda: app(behaviour={"stage_via": "email"})).fix
    for name in MODELS:                                           # what is shipped is a value that can be passed
        shipped = model_row(*resolve_model(name)).behaviour
        app(behaviour={item.name: getattr(shipped, item.name).value for item in fields(shipped)})
    app(behaviour={"update_after_s": 8, "eagerness": "high", "end_silence_ms": 500, "vad_sensitivity": ["LOW", "LOW"]})


def test_an_echo_that_does_not_exist_is_refused_before_the_banner(capsys: pytest.CaptureFixture[str]) -> None:
    problem = raised(lambda: app().run("local", echo="headest"))
    assert problem.code == "EASYV2V_E101" and "'headset'" in problem.fix
    assert raised(lambda: app().run("local", device=3)).code == "EASYV2V_E101"
    assert capsys.readouterr().err == ""


POOL: dict[str, list[Any]] = {
    "model": ["openai/gpt-live-1.2", "gemini/gemini-live-duplex-1", "frob", "openai/gpt-live-9", "gemini"],
    "agent": [agent, desk(), desk(), desk(ToolControl.NONE), desk(ToolControl.ABORT), object(),
              desk(needs_approval=frozenset({"book_slot"}))],
    "tools": [[find_slots]],
    "tool_rules": [{"book_slot": ToolRule()}, {"bok_slot": ToolRule()}, {"book_slot": ToolRule(confirm="Shall I book {day}?")},
                   {"find_slots": ToolRule(effect="irreversible")}],
    "read_only": [["find_slots"], ["find_slots"], ["nothing"]],
    "stages": [[Stage("a", exits=["b"]), Stage("b", tools=["find_slots"])], [Stage("a", tools="all")],
               [Stage("a", exits=("nowhere",))], [Stage("talk", "word " * 900)], [Stage("a"), Stage("a")]],
    "greeting": ["Hello.", "Greet the caller.", make_clip(), Say("exact words, and no speaker")],
    "profile": ["fast", "strict", "balanced", "quick"],
    "patience": ["brisk", "patient", "slow"],
    "behaviour": [{"allow_writes": True}, {"reply_grace_s": 0.9}, {"note_slott": 1}, {"thinking_level": "minimal"},
                  {"ack_delay_ms": 99_999}],
    "monitors": [[Monitor(lambda speech: None, mode="hold")]],
    "language": ["fr", "xx"],
    "agent_can": [["look things up"]],
}


@pytest.mark.filterwarnings("ignore:EASYV2V_W101")
def test_check_lists_what_a_call_would_raise_whatever_the_combination() -> None:
    """2,000 seeded apps, most of them broken in several ways at once. check() never fails itself; the error that the
    first call would raise is among its blocking issues, word for word; and with no blocking issue a call can be built."""
    rng, local = random.Random(9), LocalTransport().info                          # check() looks at the local transport
    built = blocked = 0
    for _ in range(2000):
        options = {name: rng.choice(values) for name, values in POOL.items() if rng.random() < 0.2}
        options.setdefault("model", StubModel(rng.choice(["openai/gpt-live-1.2", "gemini/gemini-live-1"])))
        try:
            made = VoiceApp(PERSONA, **options)
        except EasyV2VError:                                                       # E106, or a model nobody knows, with tools
            continue
        found = made.check()
        blocking = {(item.code, item.message) for item in found if item.blocking}
        assert all(item.code.startswith("EASYV2V_") and item.message and item.fix is not None for item in found), options
        assert len({(item.code, item.message) for item in found}) == len(found), options            # nothing is said twice
        try:
            made.session(FakeTransport(local))
        except EasyV2VError as first:
            assert (first.code, first.message) in blocking, (first, found, options)
            blocked += 1
        else:
            assert not blocking, (blocking, options)
            built += 1
    assert built > 200 and blocked > 200                                           # both kinds were tried


def test_serve_does_nothing_while_the_command_looks_at_an_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "_inspecting", True)
    broken = VoiceApp(PERSONA)                                                     # no key: a real start would raise E201
    asyncio.run(broken.serve("browser"))
    broken.run("twilio")
