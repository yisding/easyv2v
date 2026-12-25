"""Coded errors: the registry, the exception and the `Issue` that `check()` returns."""

from __future__ import annotations

import difflib
import importlib.metadata
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlsplit
from urllib.request import url2pathname


class EasyV2VError(Exception):
    """An error with a stable code, a message about the caller's value, and the exact edit that fixes it."""
    code: str; message: str; fix: str; context: Mapping[str, Any]    # code: "EASYV2V_E404"

    def __init__(self, code: str, message: str, fix: str = "", context: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix
        self.context = dict(context or {})

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.code, self.message, self.fix, self.context)

    def __str__(self) -> str:
        lines = [f"{self.code}: {self.message}"]
        if self.fix:
            lines.append(f"Fix: {self.fix}")
        lines.append(f"Run `easyv2v explain {self.code.removeprefix(_PREFIX)}`")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class Issue:
    code: str; message: str; fix: str; blocking: bool


class _Entry(NamedTuple):
    message: str                                  # what is wrong; the raising code may say it with the value
    cause: str                                    # how one gets here
    fix: str                                      # what to edit


_PREFIX = "EASYV2V_"
_REGISTRY: Mapping[str, _Entry] = {code: _Entry(*texts) for code, texts in {
    "E101": ("unknown option",
             "A keyword or a value is misspelled, or the first positional argument is not the voice persona string.",
             "check the spelling; the first argument is the voice persona, so pass your agent as `agent=`"),
    "E102": ("unknown provider or model",
             "The name in `model=` has no row in the model table and its provider is not registered.",
             "use a shipped name such as model=\"openai/gpt-live-1.2\", or add yours with register_model()"),
    "E103": ("a value outside what this provider accepts",
             "Ranges and audio formats are checked against the model's row before anything is sent.",
             "use a value inside the range that `easyv2v doctor` prints for this model"),
    "E104": ("this object is not a supported agent",
             "`agent=` takes an OpenAI Agents SDK, PydanticAI, LangGraph or LangChain agent, a function, or a Brain.",
             "wrap it in a function: `async def agent(request: str) -> str: return await yours.run(request)`"),
    "E106": ("tools= without an agent on a voice model that cannot call tools",
             "GPT-Live has no function calling of its own. Tools registered with it would never be called.",
             "give the tools to a text agent: agent=Agent(MY_MODEL, tools=[...]), or without a framework "
             "agent=tool_loop(chat, tools=[...]) from easyv2v.brains"),
    "E107": ("a policy or behaviour override names something unknown",
             "A tool rule, a stage, a profile field or a behaviour key names something that does not exist, so it would "
             "silently protect nothing.",
             "correct the name; `easyv2v doctor app:app` lists the tools and the behaviour keys"),
    "E108": ("this policy cannot be enforced on this agent",
             "Stages, tool rules and spoken confirmation need a hook in front of each tool call. This agent has none, "
             "or its hook cannot wait for an answer, or this tool runs at its provider.",
             "use an agent whose tools can be intercepted, or remove the rule and check inside the tool"),
    "E109": ("this is itself a voice agent",
             "A realtime voice agent was given where the text agent behind the voice belongs.",
             "pass a text agent as `agent=` and name the voice model in `model=`"),
    "E110": ("the thinking level or the stage guidance conflicts with the model row",
             "The model does not offer this thinking level, or a stage's guidance is longer than one append may be.",
             "remove `thinking_level=` or choose a level the message lists; shorten the guidance"),
    "E111": ("the stage graph is invalid",
             "Two stages share a name, an exit leads nowhere, a stage cannot be reached, or a bare string stands where "
             "a list is expected.",
             "correct the stage that is named; write lists as lists: tools=[\"book_slot\"], exits=[\"wrap_up\"]"),
    "E112": ("a live per-call object was given where a reusable spec is needed",
             "One app serves many calls, so a session, thread or connection of a single call cannot be shared.",
             "pass a factory that builds the object per call, for example session_factory=lambda cid: ...; for a "
             "director or monitor pass the class itself (directors=[MyDirector])"),
    "E113": ("current_call() was used outside a call",
             "The handle exists only inside a tool, gate, agent run or callback. A thread you start yourself does not "
             "inherit it; asyncio.to_thread does.",
             "call it inside the tool, or run the thread's function through contextvars.copy_context().run"),
    "E114": ("the agent paused in a way that cannot be resumed safely",
             "A graph without a checkpointer cannot continue after a pause, and an interrupt payload of an unknown "
             "shape cannot be turned into a question.",
             "compile the graph with a checkpointer; map your own payload with LangGraph(graph, question=..., resume=...)"),
    "E116": ("rehearse() was given an app whose agent needs a live model",
             "A rehearsal runs offline, and this agent would call its text model.",
             "pass agent=ScriptedBrain(...), or the framework's own test model: TestModel or FunctionModel in "
             "PydanticAI, a fake Model in the Agents SDK, GenericFakeChatModel in LangChain"),
    "E201": ("an API key is missing",
             "The voice model needs its provider's key, and the key must be usable: no space, line break or typographic "
             "quote in it. A key of another provider never switches the model.",
             "export OPENAI_API_KEY or GEMINI_API_KEY, or pass api_key=; `easyv2v demo` needs no key"),
    "E202": ("an optional extra is missing",
             "This feature needs a package that is not part of the core installation.",
             "install the extra, for example: uv add \"easyv2v[local]\"; in a checkout of easyv2v: uv sync --inexact --extra local"),
    "E203": ("there is no audio device",
             "The operating system reports no microphone or no speaker, as on a server or in a container.",
             "connect a device, or run the app in the browser: app.run(\"browser\")"),
    "E204": ("a non-loopback bind needs a token",
             "Anyone who can reach the port could start calls at your cost. Twilio mode needs a secret on every address, "
             "because Twilio reaches it through a public one.",
             "pass token=, or bind to 127.0.0.1; for Twilio pass auth_token= or token="),
    "E301": ("connecting or starting timed out",
             "The provider did not confirm the session in time.",
             "check the network and the provider's status page, then try again"),
    "E302": ("the provider refused the session",
             "The key, the account, the model name or a setting was rejected. The same request would fail again, so it "
             "is not retried.",
             "correct what the provider's message names"),
    "E303": ("the connection was lost and retries are exhausted",
             "The link dropped and no replacement could be opened.",
             "check the network; the journal lists every attempt"),
    "E304": ("the provider ended the session for content",
             "The provider's content policy closed the session. It is not reopened.",
             "review the end of the transcript and the voice prompt"),
    "E305": ("the agent's deadline passed",
             "The run took longer than the task deadline. The caller was told what is known, never that nothing changed.",
             "make the agent faster, or raise BridgePolicy(deadline_s=...)"),
    "E306": ("the agent raised an exception",
             "The run ended with an error of its own. The hand-off was still answered.",
             "correct the exception in the agent; its traceback is chained to this error"),
    "E307": ("a tool failed after admission; its outcome is unknown",
             "The tool had started when it raised or timed out, so its effect may or may not have happened.",
             "check your backend with the call's idempotency_key before running it again"),
    "E402": ("an adapter was asked for an unsupported operation",
             "This is a bug in easyv2v: the planner chose a route that the model row does not offer.",
             "report it with the journal of the call"),
    "E403": ("this verb is unsupported on this model",
             "The model's wire has no channel for it, and nothing is sent in its place.",
             "use a verb that `easyv2v explain steering` lists for this model, or give `otherwise=`"),
    "E404": ("a guaranteed line has no audio, or the transport does not own playback",
             "Exact words are guaranteed only for audio that we play ourselves.",
             "pass a Clip, configure speaker=, or accept a checked reading with exact=\"checked\""),
    "E405": ("the best available strength is below min_strength",
             "On this model the directive could only be sent with a weaker mechanism than you asked for.",
             "lower min_strength=, or enforce it in code with a stage, a tool rule or a clip"),
    "E406": ("the text, with its wrapper, is over the append limit",
             "The provider rejects a long append as a whole, and a rule is never split: the model could act between "
             "the halves.",
             "shorten the text to about 250 words, or move the detail into the persona or the briefing"),
    "E407": ("an illegal stage move",
             "The current stage has no such exit, or the guard of the exit is false.",
             "add the target to the stage's exits=, or meet its guard first"),
    "E408": ("the session has closed, or too many guides are in force",
             "Nothing can be steered after the call, and a pile of guides stops steering anything.",
             "steer while the call lives; reuse a key= so that a newer guide replaces an older one"),
    "E409": ("the receipt did not succeed",
             "raise_if_failed() was called on a directive that ended without proof that it worked.",
             "read receipt.state and its reason; use retry= or otherwise= for a second attempt"),
    "E411": ("write tools are off for this voice model",
             "This model may claim or start an action without a reliable hand-off, so it gets read tools only.",
             "use another model for writes, or accept the risk with behaviour={\"allow_writes\": True}"),
    "E501": ("wrong command line usage",
             "The command, an option or a code is not known.",
             "run `easyv2v --help`"),
    "E601": ("not an easyv2v journal",
             "The file is not JSON lines with the record fields that a session writes.",
             "pass the .jsonl file that the session printed when it ended"),
    "W101": ("unknown model: its family's row is used",
             "The name is newer than this version of easyv2v. Every value of its row is an assumption.",
             "run the probes of this provider, or register a row of your own with register_model()"),
    "W102": ("high speech eagerness",
             "An eager voice starts sooner and talks over callers who pause to think.",
             "leave the setting at its default unless your callers speak in short commands"),
    "W103": ("the voice prompt looks like an agent prompt",
             "It holds tool instructions or business procedure. The voice model does not run your tools and will "
             "improvise instead.",
             "keep the persona to how to talk, and move the procedure into the agent"),
    "W104": ("this model has no speaker=, so some answers cannot be spoken",
             "This model accepts no request to speak, so an answer without an open call has no way to be heard.",
             "configure speaker= so that such answers are played as audio"),
    "W105": ("a LangGraph agent without a checkpointer",
             "Without one the graph forgets the conversation and cannot be resumed after a question.",
             "compile the graph with a checkpointer, for example InMemorySaver()"),
    "W106": ("the caller answers approvals for these tools",
             "A spoken yes comes from the transcript: it does not prove who said it. In a language without a yes/no "
             "table every request is denied.",
             "for money or identity use ToolRule(gate=...), which your own system answers"),
    "W107": ("the voice prompt cannot say what the backend does",
             "The agent's tools cannot be listed and agent_can= is not given, so the voice hands over too little.",
             "add agent_can=[\"look up and change bookings\"] and delegate_when=[...]"),
    "W108": ("brisk patience shortens the end-of-speech silence on this model",
             "The model then answers callers who only paused, and cuts them off more often.",
             "use patience=\"normal\", or listen to calls with slow speakers first"),
    "W109": ("the greeting reads like an instruction",
             "greeting= is what to say. An order such as \"Greet the caller\" may be read out.",
             "write the words themselves: greeting=\"Hello, this is Bright Dental.\""),
    "W110": ("a hold-mode monitor only observes under this profile",
             "The profile never holds audio back, so the monitor reports but cannot stop a sentence before it is heard.",
             "use profile=\"balanced\" or \"strict\", or give the monitor mode=\"observe\""),
    "W111": ("no phrase table for this language",
             "The phrase checks (stop words, yes/no, promises, claims, status questions, farewells) are off, every "
             "spoken confirmation is taken as a no, and `conveys` uses numbers and names only.",
             "use language=\"en\", or pass BridgePolicy(stop_phrases=...) and decide approvals with ToolRule.gate"),
    "W112": ("the agent's function gets the request as text",
             "Its first parameter is called `task` and has no annotation, so it is given a str and not the whole BrainTask.",
             "write `task: BrainTask` to get the whole task, or `request: str` for the text"),
}.items()}


def _shown(context: Mapping[str, Any]) -> str:
    """The plain values of the context, so that a registry message still names the caller's value."""
    parts = [f"{name}={value if len(value := repr(given)) <= 80 else value[:77] + '...'}"
             for name, given in context.items() if isinstance(given, str | int | float)]
    return f" ({', '.join(parts)})" if parts else ""


def error(code: str, **context: Any) -> EasyV2VError:
    """Build an error from the registry; an unknown code is a bug. `code` may be given with or without its prefix.
    `message=` and `fix=` replace the registry's text; everything else is kept as context."""
    short = code.removeprefix(_PREFIX)
    entry = _REGISTRY[short]
    message, fix = context.pop("message", None), context.pop("fix", None)
    return EasyV2VError(_PREFIX + short, entry.message + _shown(context) if message is None else str(message),
                        entry.fix if fix is None else str(fix), context)


def installed_from() -> Path | str | None:
    """Where the running easyv2v came from: a checkout or a file on this computer, a URL, or None for a package index."""
    try:
        origin = json.loads(importlib.metadata.distribution("easyv2v").read_text("direct_url.json") or "{}")
    except importlib.metadata.PackageNotFoundError:
        return None
    url = str(origin.get("url", ""))
    if url.startswith("file:"):
        return Path(url2pathname(urlsplit(url).path))
    return ("git+" if "vcs_info" in origin else "") + url or None


def add_extras(*extras: str) -> str:
    """The command that adds these extras to the environment that is running."""
    source, package = installed_from(), f"easyv2v[{','.join(extras)}]"
    if isinstance(source, Path) and Path(sys.prefix).is_relative_to(source):               # the environment of the checkout itself
        return f"uv sync --inexact {' '.join(f'--extra {extra}' for extra in extras)}"      # it keeps the extras you have
    return f'uv add "{package}"' if source is None else f'uv add "{package} @ {source}"'


def explain(code: str) -> str:
    """What `easyv2v explain CODE` prints. Takes "E404", "e404" or "EASYV2V_E404"; an unknown code raises E501."""
    short = code.strip().upper().removeprefix(_PREFIX)
    entry = _REGISTRY.get(short)
    if entry is None:
        near = difflib.get_close_matches(short, _REGISTRY, n=1)
        raise error("E501", asked=code, message=f"there is no code {code!r}" + (f"; did you mean {near[0]}?" if near else ""),
                    fix=f"use one of {', '.join(_REGISTRY)}")
    kind = "Warning: the call goes on." if short.startswith("W") else "Error."
    return f"{_PREFIX}{short}: {entry.message}\n{kind}\n\nWhy: {entry.cause}\nFix: {entry.fix}"
