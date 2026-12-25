"""From a directive to a plan, and from a released batch to model operations. Pure."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from easyv2v import text as _text
from easyv2v._clock import IdSource
from easyv2v.audio.formats import Clip
from easyv2v.models.capabilities import Channel, Slot
from easyv2v.models.protocol import (
    AnswerWork,
    AppendFact,
    AppendRule,
    CancelGeneration,
    ReplaceInstructions,
    ReplaceTools,
    RequestSpeech,
)
from easyv2v.profiles import BALANCED, IdlePolicy
from easyv2v.prompts import text as _wrap
from easyv2v.steering.delivery import Pending
from easyv2v.steering.directives import (
    PREWRAPPED,
    AnswerLine,
    Correct,
    GreetingLine,
    Guide,
    IdleLine,
    Kind,
    Note,
    ReofferLine,
    Retraction,
    Say,
    Silence,
    StageNote,
    StateCard,
    Tell,
    kind_of,
)
from easyv2v.steering.receipts import Plan, Route
from easyv2v.steering.store import card_tag
from easyv2v.types import Floor, LatencyClass, LatencyCost, Strength

if TYPE_CHECKING:
    from easyv2v.models.capabilities import ModelRow
    from easyv2v.models.protocol import ModelOp, ToolDecl
    from easyv2v.profiles import BridgePolicy, Profile
    from easyv2v.steering.directives import Directive
    from easyv2v.transports.protocol import Precision

APPEND_TOKENS = 400                                 # estimated; one append never holds more


@dataclass(frozen=True, slots=True)
class PlanContext:
    has_speaker: bool = False
    owns_playback: bool = True          # False for a future sideband topology
    has_stages: bool = False
    precision: Precision = "device"


@dataclass(frozen=True, slots=True)
class Situation:
    """What lower() needs at the moment of writing."""
    now: float
    conn: int
    tag: str                            # per-session control tag, e.g. "7f3a"
    stage: str | None
    stage_rev: int
    instructions: str                   # the full recomposed voice prompt, for Route.REPLACE
    tools: tuple[ToolDecl, ...]


# ---- plan() --------------------------------------------------------------------------------------------
_WEAKEST_LAST = ("code", "confirmed", "documented", "override", "partly", "design", "provisional", "inferred",
                 "conflicting")
_NEEDS_PROBE = _WEAKEST_LAST.index("provisional")
_CUTS = ("no", "possible", "yes")


class _Refused(Exception):
    def __init__(self, code: str, because: str) -> None:
        super().__init__(because)
        self.code, self.because = code, because


class _Reading:
    """The row, and a record of the grades of everything that was read from it."""
    def __init__(self, row: ModelRow) -> None:
        self.row, self.caps = row, row.capabilities
        self.grades: list[tuple[str, str | None]] = []

    def setting(self, name: str) -> Any:
        setting = getattr(self.row.behaviour, name)
        self.grades.append((setting.grade, setting.probe))
        return setting.value

    def channel(self, name: str) -> Channel:
        channel: Channel = getattr(self.caps, name)
        self.grades.append((channel.basis, None))
        return channel

    def has(self, name: str) -> bool:
        return bool(getattr(self.caps, name).strength > Strength.UNSUPPORTED)

    def basis(self) -> tuple[Any, str | None]:
        """The weakest grade, and the probes that would settle what is provisional or weaker."""
        weakest = max((grade for grade, _ in self.grades), key=_WEAKEST_LAST.index, default="code")
        probes = [name for grade, probe in self.grades if probe and _WEAKEST_LAST.index(grade) >= _NEEDS_PROBE
                  for name in probe.split(", ")]
        return weakest, ", ".join(dict.fromkeys(probes)) or None


@dataclass(slots=True)
class _Draft:
    route: Route
    strength: Strength
    cuts: Literal["no", "possible", "yes"] = "no"   # can the channel cut speech?
    degraded: str | None = None


def plan(directive: Directive, row: ModelRow, profile: Profile, ctx: PlanContext) -> Plan:
    # pure
    """Choose the route from the row, and refuse instead of weakening."""
    read = _Reading(row)
    kind, now = kind_of(directive), directive.when == "now"
    try:
        draft = _draft(directive, kind, read, ctx)
        if draft.strength < directive.min_strength and kind is not Kind.STAGE:
            raise _Refused("E405", f"the best this voice model offers for a {kind} is {draft.strength.name}, "
                                   f"below min_strength={directive.min_strength.name}")
        _check_size(directive, draft.route, row)
    except _Refused as refused:
        basis, probe = read.basis()
        return Plan(Route.REFUSED, Strength.UNSUPPORTED, LatencyCost(LatencyClass.LOCAL), basis=basis, probe=probe,
                    degraded=refused.because, refusal=f"EASYV2V_{refused.code}")
    pre_silence = kind is Kind.CORRECT
    at_once = now or pre_silence or kind in (Kind.SILENCE, Kind.STOP)      # 6.4: these have no slot
    slot = None if at_once and draft.route is not Route.OPEN_CALL else _slot(kind, draft.route, directive, read)
    if slot is not None and directive.max_wait_s is not None:
        slot = replace(slot, cap_s=directive.max_wait_s)
    if at_once and (draft.route is Route.RULE or (draft.route is Route.FACT and kind is Kind.GUIDE)):
        read.setting("rule_cuts_speech")
    basis, probe = read.basis()
    return Plan(draft.route, draft.strength, _cost(kind, draft, slot, at_once), slot, pre_silence, basis, probe,
                draft.degraded)


def _draft(d: Directive, kind: Kind, read: _Reading, ctx: PlanContext) -> _Draft:
    if isinstance(d, Silence):
        if not ctx.owns_playback:
            raise _Refused("E403", "the transport does not own playback, so nothing here can silence it")
        return _Draft(Route.LOCAL, Strength.ENFORCED, "yes")
    if isinstance(d, Say) and d.exact == "guaranteed":
        if not ctx.owns_playback:
            raise _Refused("E404", "the transport does not own playback, so no recording can be played")
        if not _has_audio(d.line) and not ctx.has_speaker:
            raise _Refused("E404", "an exact line needs audio: pass a Clip with audio or configure speaker=")
        return _Draft(Route.CLIP, Strength.ENFORCED, "possible")
    if isinstance(d, Correct):
        if not ctx.owns_playback:
            raise _Refused("E403", "the transport does not own playback, so nothing here can silence it")
        if d.clip is not None:
            if not _has_audio(d.clip) and not ctx.has_speaker:
                raise _Refused("E404", "the clip of this correction has no audio, and there is no speaker=")
            return _Draft(Route.CLIP, Strength.ENFORCED, "yes")
        if read.has("append_rule"):
            read.setting("rule_cuts_speech")                # the stop order
        fix = _spoken(d, "correction_via", read, ctx)
        return replace(fix, cuts="yes")
    if kind is Kind.STAGE:
        return _stage(d, read)
    if isinstance(d, Note):
        if read.has("append_fact"):
            return _on_channel(Route.FACT, read)
        return _open_call(d, kind, read)
    if isinstance(d, Guide):
        if d.trusted and read.has("append_rule"):
            return _on_channel(Route.RULE, read)
        if read.has("append_fact"):
            draft = _on_channel(Route.FACT, read)
            draft.strength = min(draft.strength, Strength.ADVISORY)
            if not read.has("append_rule"):
                draft.degraded = "this voice model has no channel for instructions, so the guidance travels as a fact"
            else:
                draft.degraded = "the text is not trusted, so it travels as a fact and never as an instruction"
                if read.caps.prompt_family == "openai-live":
                    read.grades.append(("provisional", "openai:I"))      # no key of the table holds this route
            return draft
        return _open_call(d, kind, read)
    if isinstance(d, AnswerLine) and d.work_id and read.caps.work != "none":
        if read.caps.work == "delegation":
            return _Draft(Route.WORK_ANSWER, read.channel("request_speech").strength)
        return _Draft(Route.WORK_ANSWER, Strength.NATIVE)
    if kind in (Kind.QUESTION, Kind.STATUS) and _bound_id(d, read.row):
        return _on_channel(Route.SPEECH, read)
    if kind is Kind.GREETING:
        if read.row.behaviour.greeting_via.value == "setup":
            read.setting("greeting_via")
            return _Draft(Route.LOCAL, Strength.ADVISORY)
        return _spoken(d, "greeting_via", read, ctx)
    draft = _spoken(d, "unprompted_via" if _trusted(d) else "untrusted_unprompted_via", read, ctx)
    if isinstance(d, Say) and draft.route is not Route.CLIP:
        draft.strength = min(draft.strength, Strength.ADVISORY)          # reading word for word is only ever a request
    return draft


def _spoken(d: Directive, key: str, read: _Reading, ctx: PlanContext) -> _Draft:
    """A line that answers no open hand-off, on the channel that `key` names."""
    via = read.setting(key)
    if via == "rule" and not _trusted(d):
        via = "fact_then_rule"                             # untrusted text never travels as an instruction
    if via == "speech" and read.has("request_speech"):
        draft = _on_channel(Route.SPEECH, read)
        if d.when == "now" and read.caps.duplex == "turns":
            draft.cuts = "yes"
        return draft
    if via == "rule" and read.has("append_rule"):
        return _on_channel(Route.RULE, read)
    if via == "fact_then_rule" and read.has("append_fact") and read.has("append_rule"):
        rule, fact = _on_channel(Route.RULE, read), _on_channel(Route.FACT, read)
        return _Draft(Route.FACT_THEN_RULE, min(rule.strength, fact.strength), rule.cuts)
    if ctx.has_speaker and ctx.owns_playback:
        return _Draft(Route.CLIP, Strength.ENFORCED, "possible",
                      "this voice model takes no text, so speaker= reads the text word for word")
    raise _Refused("E403", "this voice model takes no text that asks it to speak, and there is no speaker=")


def _stage(d: Directive, read: _Reading) -> _Draft:
    """Never refused: the tools have changed already, whatever happens to the guidance."""
    via = read.setting("stage_via")
    if via == "rule" and d.trusted and read.has("append_rule"):
        return _on_channel(Route.RULE, read)
    if via == "replace" and read.has("replace_instructions"):
        return _Draft(Route.REPLACE, read.channel("replace_instructions").strength)
    if via != "none" and read.has("append_fact"):
        draft = _on_channel(Route.FACT, read)
        return replace(draft, strength=min(draft.strength, Strength.ADVISORY))
    return _Draft(Route.LOCAL, Strength.ENFORCED, degraded="only the tools change: this voice model takes no guidance "
                                                           "during a session, so the stage text is not delivered")


_CHANNELS = {Route.FACT: "append_fact", Route.RULE: "append_rule", Route.SPEECH: "request_speech"}


def _on_channel(route: Route, read: _Reading) -> _Draft:
    channel = read.channel(_CHANNELS[route])
    cuts = channel.cuts_speech
    if route is Route.RULE and not read.row.behaviour.rule_cuts_speech.value:
        cuts = "no"
    return _Draft(route, channel.strength, cuts)


def _open_call(d: Directive, kind: Kind, read: _Reading) -> _Draft:
    if d.work_id and read.caps.work == "function_call":
        return _Draft(Route.OPEN_CALL, Strength.ADVISORY,
                      degraded="this voice model takes text only with the answer to an open call, so it waits for that")
    raise _Refused("E403", f"this voice model takes no text during a session, so a {kind} cannot reach it")


def _slot(kind: Kind, route: Route, d: Directive, read: _Reading) -> Slot | None:
    """The slot follows the wire route: the hazard belongs to the channel, not to the verb."""
    if route is Route.LOCAL:
        return None
    if route is Route.OPEN_CALL:
        return Slot(frozenset(), None, "expire", hold_in=frozenset(Floor))
    if route is Route.CLIP:
        return _slot_of("say_slot", read)
    if route is Route.FACT:
        note = _slot_of("note_slot", read)
        if kind is Kind.NOTE or note is None:
            return note
        guide = _slot_of("guide_slot", read)
        return replace(note, cap_s=guide.cap_s if guide is not None else note.cap_s)
    if kind in (Kind.GUIDE, Kind.STAGE, Kind.STOP):
        return _slot_of("guide_slot", read)
    if route is Route.WORK_ANSWER or (kind in (Kind.QUESTION, Kind.STATUS) and _bound_id(d, read.row)):
        return _slot_of("result_slot", read)
    return _slot_of("unbound_answer_slot" if kind is Kind.ANSWER else "tell_slot", read)


def _slot_of(key: str, read: _Reading) -> Slot | None:
    slot: Slot | None = read.setting(key)
    return slot


def _cost(kind: Kind, draft: _Draft, slot: Slot | None, at_once: bool) -> LatencyCost:
    if draft.route in (Route.WORK_ANSWER, Route.OPEN_CALL):
        cls = LatencyClass.BRAIN
    elif at_once and draft.route in (Route.CLIP, Route.LOCAL):
        cls = LatencyClass.INTERRUPT
    elif draft.route is Route.CLIP or (draft.route is Route.LOCAL and kind is not Kind.GREETING):
        cls = LatencyClass.LOCAL
    else:
        cls = LatencyClass.INTERRUPT if at_once and draft.cuts != "no" else LatencyClass.NEXT_UTTERANCE
    cuts = draft.cuts
    if not at_once and cuts == "yes":
        cuts = "possible"                                  # only a send that is forced at its cap meets speech
    if at_once and draft.route is Route.CLIP:
        cuts = "yes"
    longest = 0.0 if slot is None else None if slot.hold_in else slot.cap_s
    silent = kind in (Kind.NOTE, Kind.GUIDE, Kind.STAGE) and draft.route in (Route.FACT, Route.RULE, Route.REPLACE)
    return LatencyCost(cls, 0, longest, cuts, may_speak=silent and draft.strength is Strength.ADVISORY)


def _check_size(d: Directive, route: Route, row: ModelRow) -> None:
    """E406: a text that does not fit one append. Our own state card and stage note are bounded where they are made."""
    names = {Route.FACT_THEN_RULE: "append_fact", Route.WORK_ANSWER: "request_speech"} | _CHANNELS
    if route not in names or isinstance(d, StateCard | StageNote):
        return
    if getattr(row.capabilities, names[route]).max_tokens is None and row.capabilities.append_limit_tokens is None:
        return
    size = _text.estimate_tokens(_render(d, route, row, "ffff", "r999"))
    if size > APPEND_TOKENS:
        raise _Refused("E406", f"with its wrapper the text is about {size} tokens; at most {APPEND_TOKENS} fit")


# ---- the text of one directive ---------------------------------------------------------------------------
def _bare(d: Directive) -> str:
    if isinstance(d, Say):
        return d.line if isinstance(d.line, str) else d.line.text
    return str(getattr(d, "text", ""))


def _trusted(d: Directive) -> bool:
    return d.trusted and not (isinstance(d, Say) and isinstance(d.line, Clip) and not d.line.trusted)


def _has_audio(line: Clip | str) -> bool:
    """Is there sound to play? A text, and a Clip that holds only its words, need speaker= first."""
    return isinstance(line, Clip) and bool(line.pcm)


def _bound_id(d: Directive, row: ModelRow) -> str | None:
    """The hand-off id a text may carry. Only a delegation stays open while text is bound to it."""
    return d.work_id if row.capabilities.work == "delegation" else None


def _render(d: Directive, route: Route, row: ModelRow, tag: str, rid: str, stage: str = "", rev: int = 0) -> str:
    """The final text of one directive: exactly one wrapper of 5.10, or the fence around a prewrapped line."""
    text, wrapped = _bare(d), row.capabilities.speech_text == "wrapped"
    if isinstance(d, StageNote):
        return _wrap.stage_note(tag, stage, rev, text)
    if isinstance(d, StateCard):
        return text if text.startswith(card_tag(tag)) else card_tag(tag) + text       # the store leaves the tag to us
    if route is Route.FACT_THEN_RULE:
        return _wrap.fenced_fact(tag, rid, text)
    if isinstance(d, PREWRAPPED):
        bound = route in (Route.WORK_ANSWER, Route.OPEN_CALL) or _bound_id(d, row)
        return text if bound or not wrapped or text.startswith(f"[app {tag}") else _wrap.app_prefix(tag, text)
    if isinstance(d, Retraction):
        return _wrap.retraction(tag, text)
    if isinstance(d, Note):
        return _wrap.note(tag, [text])
    if isinstance(d, Guide):
        return _wrap.guide_rule(tag, text) if route is Route.RULE else _wrap.guide_fact(tag, text)
    if isinstance(d, Say):
        return _wrap.verbatim(tag, text)
    if isinstance(d, Correct) and d.trusted and text.startswith(f"[app {tag}]"):
        return text                                        # the session has quoted before it what the caller heard
    if route is Route.RULE:
        return _wrap.tell_rule(tag, text)
    if wrapped and not d.trusted:                          # the carrier shares the caller's role: fence it as data
        return f"{_wrap.fenced_fact(tag, rid, text)}\n{_wrap.pointer(tag, rid)}"
    return _wrap.tell_speech(tag if wrapped else None, text)


# ---- lower() -------------------------------------------------------------------------------------------
_NOT_DONE = re.compile(r"\[task [^\]]* - (?:failed|stopped|timed out)\]")        # how the `truth` wrapper begins
_SPEAKS = (Route.SPEECH, Route.FACT_THEN_RULE, Route.WORK_ANSWER)


def lower(batch: Sequence[Pending], plan: Plan, row: ModelRow, s: Situation, ids: IdSource) -> tuple[ModelOp, ...]:
    # pure
    """One release as wire operations: facts first, then rules, then the one line to be spoken.

    `plan` is the plan of a single item. In a release of several items (notes with a speech item) each has its own."""
    items = [(batch[0], plan)] if len(batch) == 1 else [(item, item.plan) for item in batch]
    caps, ops = row.capabilities, list[Any]()

    def op_id() -> str:
        return ids.next("op_")

    def render(item: Pending, route: Route) -> str:
        return _render(item.directive, route, row, s.tag, item.receipt_id, s.stage or "", s.stage_rev)

    facts = [item for item, p in items if p.route is Route.FACT or (p.route is Route.RULE and not _trusted(item.directive))]
    rules = [item for item, p in items if p.route is Route.RULE and _trusted(item.directive)]
    spoken = next(((item, p) for item, p in items if p.route in _SPEAKS), None)
    texts = _fact_texts(facts, row, s, render)
    context: tuple[str, ...] = ()
    if caps.text_order == "unordered" and spoken is not None and spoken[1].route is Route.SPEECH:
        context = tuple(text for _, text in texts)         # separate messages may overtake each other
    else:
        ops += [AppendFact(op_id(), text, work_id) for work_id, text in texts]
    for item, p in items:
        if p.route is Route.REPLACE:
            ops += [ReplaceInstructions(op_id(), s.instructions, s.tools if _supports(caps.replace_tools) else None),
                    AppendFact(op_id(), render(item, Route.FACT))]
        elif p.route is Route.LOCAL and isinstance(item.directive, StageNote) and _supports(
                caps.replace_tools) and not _supports(caps.replace_instructions):  # else the tools travel with the instructions
            ops.append(ReplaceTools(op_id(), s.tools))
    rules.sort(key=lambda item: item.kind is not Kind.STAGE)                     # stable: the stage note leads
    ops += [AppendRule(op_id(), text) for text in _merged(render(item, Route.RULE) for item in rules)]
    if spoken is not None:
        item, p = spoken
        d, text, urgent = item.directive, render(item, p.route), item.directive.when == "now"
        if p.route is Route.FACT_THEN_RULE:
            ops += [AppendFact(op_id(), text), AppendRule(op_id(), _wrap.pointer(s.tag, item.receipt_id))]
        elif p.route is Route.WORK_ANSWER:
            riding = [render(other, Route.FACT) for other, q in items if q.route is Route.OPEN_CALL]
            ops.append(AnswerWork(op_id(), d.work_id or "", "\n".join((*riding, text)),
                                  is_error=_NOT_DONE.match(text) is not None, name=d.work_name))
        else:
            cancels = _supports(caps.cancel_generation)
            if urgent and cancels and not p.pre_silence:   # the silence sequence has cancelled already
                ops.append(CancelGeneration(op_id()))
            ops.append(RequestSpeech(op_id(), text, _bound_id(d, row), context=context,
                                     interrupt=urgent and caps.duplex == "turns" and not cancels))
    return tuple(ops)


def _supports(channel: Channel) -> bool:
    return channel.strength > Strength.UNSUPPORTED


def _fact_texts(items: Sequence[Pending], row: ModelRow, s: Situation,
                render: Callable[[Pending, Route], str]) -> list[tuple[str | None, str]]:
    """(hand-off id, text) of each append: plain notes share one wrapper, and whatever fits shares one append."""
    found: list[tuple[str | None, str]] = []
    by_id: dict[str | None, list[Pending]] = {}
    for item in items:
        by_id.setdefault(_bound_id(item.directive, row), []).append(item)
    for work_id, group in by_id.items():
        texts: list[str] = []
        plain: list[str] = []
        for item in group:
            if type(item.directive) is Note:
                plain.append(item.directive.text)
                continue
            texts += _notes(s.tag, plain)
            plain = []
            texts += _card(s.tag, render(item, Route.FACT)) if isinstance(item.directive, StateCard) else [
                render(item, Route.FACT)]
        found += [(work_id, text) for text in _merged([*texts, *_notes(s.tag, plain)])]
    return found


def _merged(texts: Iterable[str]) -> list[str]:
    """Join texts line by line into as few appends as fit. No text is split."""
    appends: list[str] = []
    for text in texts:
        if appends and _fits(f"{appends[-1]}\n{text}"):
            appends[-1] += f"\n{text}"
        else:
            appends.append(text)
    return appends


def _fits(text: str) -> bool:
    return _text.estimate_tokens(text) <= APPEND_TOKENS


def _notes(tag: str, texts: Sequence[str]) -> list[str]:
    """Several notes in one wrapper, split between notes where possible and else between sentences."""
    groups: list[list[str]] = []
    for text in texts:
        whole = _fits(_wrap.note(tag, [text]))
        for part in [text] if whole else _text.sentences(text) or [text]:
            if groups and _fits(_wrap.note(tag, [*groups[-1], part])):
                groups[-1].append(part)
            else:
                groups.append([part])
    return [_wrap.note(tag, group) for group in groups]


def _card(tag: str, card: str) -> list[str]:
    """A state card that is too long continues in another append."""
    parts: list[str] = []
    for line in [part for line in card.split("\n") for part in _short_lines(tag, line)]:
        if parts and _fits(f"{parts[-1]}\n{line}"):
            parts[-1] += f"\n{line}"
        else:
            parts.append(_wrap.app_prefix(tag, line) if parts else line)
    return parts


def _short_lines(tag: str, line: str) -> list[str]:
    """A line of a state card that is too long for an append becomes several, each with its label: "Facts: ..."."""
    if _fits(_wrap.app_prefix(tag, line)):
        return [line]
    label = next((label for label in ("Stage: ", "Facts: ", "In force: ", "Open tasks: ") if line.startswith(label)), "")
    glue, rest = "; " if label == "Facts: " else " ", line.removeprefix(label)
    lines: list[str] = []
    for item in rest.split(glue) if label == "Facts: " else _text.sentences(rest):
        for part in [item] if _fits(_wrap.app_prefix(tag, label + item)) else _text.sentences(item):
            if lines and _fits(_wrap.app_prefix(tag, lines[-1] + glue + part)):
                lines[-1] += glue + part
            else:
                lines.append(label + part)
    return lines


# ---- the two generated tables --------------------------------------------------------------------------
def lowering_table(rows: Mapping[str, ModelRow]) -> list[dict[str, str]]:
    # section 7.1, generated; compared in a test
    """One dict per directive: "Directive", then one cell per row of the model table."""
    return [{"Directive": name, **{column: cell(row) for column, row in rows.items()}} for name, cell in _VERBS]


_SAMPLE = Clip("This call is recorded.", bytes(2))        # one silent sample: the table needs no sound
_SITUATION = Situation(0.0, 1, "7f3a", "help", 1, "", ())


def _op_names(d: Directive, row: ModelRow) -> list[str]:
    planned = plan(d, row, BALANCED, PlanContext())
    batch = [Pending("r1", d, planned, kind_of(d), 0.0, 1)]
    return [f"`{type(op).__name__}`" for op in lower(batch, planned, row, _SITUATION, IdSource())]


def _cell(d: Directive) -> Callable[[ModelRow], str]:
    def cell(row: ModelRow) -> str:
        planned = plan(d, row, BALANCED, PlanContext())
        if planned.route is Route.REFUSED:
            rides = isinstance(d, Note | Guide) and row.capabilities.work == "function_call"
            return f"**refused** {(planned.refusal or '').removeprefix('EASYV2V_')}" + (
                "; with a call open it rides on the next `AnswerWork`: advisory / brain" if rides else "")
        ops = " then ".join(_op_names(d, row))
        if planned.route is Route.CLIP:
            ops = "local clip"
        elif planned.route is Route.LOCAL and isinstance(d, GreetingLine):
            ops = "in the start prompt"
        elif planned.route is Route.LOCAL:
            ops = f"{ops or 'nothing sent'} only"
        if planned.pre_silence:
            ops = f"silence + {ops}"
        return "; ".join(part for part in (ops, _grade(planned), _where(planned.slot), planned.degraded or "") if part
                         ) + _probes(planned)
    return cell


def _grade(planned: Plan) -> str:
    strength = "ENFORCED" if planned.route is Route.LOCAL and planned.pre_silence else planned.strength.name
    return f"**{strength.lower()}** / {planned.latency.cls}"


def _where(slot: Slot | None) -> str:
    if slot is None or slot.send_in == frozenset(Floor):
        return ""
    floors = " or ".join(floor.name for floor in Floor if floor in slot.send_in)
    held = "".join(f", held on {floor.name}" for floor in Floor if floor in slot.hold_in)
    cap = "" if slot.cap_s is None else f", {'expires' if slot.at_cap == 'expire' else 'forced'} at {slot.cap_s:g} s"
    return floors + held + cap


def _probes(planned: Plan) -> str:
    return f". P({planned.probe.replace('openai:', '')})" if planned.probe else ""


def _say(row: ModelRow) -> str:
    told = "`AppendRule` for a trusted clip, else `AppendFact`" if row.capabilities.append_rule.strength else (
        "`AppendFact`" if row.capabilities.append_fact.strength else "the next `AnswerWork`")
    return f"{_cell(Say(_SAMPLE))(row)}; then clip_heard: {told}"


def _silence(row: ModelRow) -> str:
    caps = row.capabilities
    if _supports(caps.cancel_generation):
        stop = "local, then `CancelGeneration` and `TruncateHistory`"
    else:
        stop = "local, then `AppendRule` (stop_order, constant text)" if _supports(caps.append_rule) else "local"
    return f"{stop}; {_grade(plan(Silence(), row, BALANCED, PlanContext()))}"


def _correct(row: ModelRow) -> str:
    caps, cell = row.capabilities, _cell(Correct("x"))(row)
    if _supports(caps.cancel_generation):
        return cell.replace("silence +", "silence + `CancelGeneration` + `TruncateHistory` +", 1)
    if _supports(caps.append_rule):
        return cell.replace("silence +", "silence + `AppendRule` (stop_order) + `AppendFact` (not_heard) + the fix:", 1)
    return cell


def _card_cell(row: ModelRow) -> str:
    if _supports(row.capabilities.replace_instructions):
        return "not needed: `ReplaceInstructions` on every change"
    return _cell(StateCard("x"))(row) if _supports(row.capabilities.append_fact) else "not possible"


_VERBS: tuple[tuple[str, Callable[[ModelRow], str]], ...] = (
    ("`note`", _cell(Note("x"))),
    ("`guide`", _cell(Guide("x"))),
    ("`guide`, untrusted", _cell(Guide("x", trusted=False))),
    ("`guide`, `now`", _cell(Guide("x", when="now"))),
    ("`tell`, trusted", _cell(Tell("x"))),
    ("`tell`, untrusted (agent answers with no open id, questions, `agent_director`)", _cell(Tell("x", trusted=False))),
    ("`tell`, `now`", _cell(Tell("x", when="now"))),
    ("re-offer of an answer or a tell", _cell(ReofferLine("x"))),
    ("`say`, guaranteed", _say),
    ("`say`, checked", _cell(Say("x", exact="checked"))),
    ("`silence`", _silence),
    ("`correct`, text", _correct),
    ("`correct`, `clip=`", _cell(Correct(clip=_SAMPLE))),
    ("stage: permission", lambda row: "gateway; **enforced** / local"),
    ("stage: guidance", _cell(StageNote("x"))),
    ("greeting", _cell(GreetingLine("x"))),
    ("idle prompt, no-reply nudge", _cell(IdleLine("x"))),
    ("state card (after compaction)", _card_cell),
    ("monitor hold", lambda row: "delay line; **enforced** for transcribed speech / hold"),
)


def latency_table(rows: Mapping[str, ModelRow], profile: Profile, policy: BridgePolicy) -> list[dict[str, str]]:
    # section 3.3, generated: directive rows from plan(), the rest from MECHANISMS; compared in a test
    """The figures of the first GPT-Live row and the first gemini-live-1 row, where a mechanism depends on the model."""
    live, bidi = _family(rows, "openai-live"), _family(rows, "gemini-bidi")
    figures = _figures(live, bidi, profile, policy)
    default = _COLUMNS[-1]
    table: list[dict[str, str]] = []
    for mechanism in MECHANISMS:
        table.append({name: cell.format_map(figures) for name, cell in mechanism.items()})
        table += [_steered(live, profile, *row) for row in _STEERED.get(mechanism[_COLUMNS[0]], ())]
    if profile.name != BALANCED.name:
        table = [{(f"Default ({profile.name})" if name == default else name): cell for name, cell in row.items()}
                 for row in table]
    return table


def _family(rows: Mapping[str, ModelRow], family: str) -> ModelRow:
    return next((row for row in rows.values() if row.capabilities.prompt_family == family), next(iter(rows.values())))


def _figures(live: ModelRow, bidi: ModelRow, profile: Profile, policy: BridgePolicy) -> dict[str, str]:
    on_live, on_bidi = live.behaviour, bidi.behaviour
    names = ("barge_confirm_ms", "barge_dismiss_ms", "yield_cap_s", "ack_window_s", "speech_owed_s", "reply_grace_s",
             "handoff_grace_s", "spoken_window_s", "update_after_s")
    found: dict[str, Any] = {name: getattr(on_live, name).value for name in names}
    found |= {name: getattr(on_bidi, name).value for name in ("inline_answer_s", "join_results_ms", "no_reply_s")}
    found |= {name: getattr(policy, name) for name in (
        "write_quiet_ms", "write_settle_s", "repeat_update_s", "silence_cap_s", "question_timeout_s")}
    found |= {"hold_ms": profile.hold_ms, "idle_after_s": IdlePolicy().after_s,
              "settle_normal": on_live.settle_ms.value["normal"], "settle_gemini": on_bidi.settle_ms.value["normal"],
              "settle_brisk": on_live.settle_ms.value.get("brisk", on_live.settle_ms.value["normal"]),
              "answer_cap_s": _cap(on_live.result_slot.value), "tell_cap_s": _cap(on_live.tell_slot.value),
              "recovery": "**on**" if profile.recover_handoffs else "off",
              "reoffer": "**on**" if profile.reoffer_unheard else "off",
              "armed": {"when_armed": "**armed just in time**", "always": "always armed", "never": "off"}[profile.hold],
              "standing": "**on**" if profile.hold == "always" else "strict only"}
    return {name: "-" if value is None else value if isinstance(value, str) else f"{value:,g}"
            for name, value in found.items()}


def _cap(slot: Slot | None) -> float | None:
    return slot.cap_s if slot is not None else None


def _steered(row: ModelRow, profile: Profile, name: str, d: Directive, cls: str, used: str, default: str) -> dict[str, str]:
    """A directive row: its class and its figures come from plan()."""
    planned = plan(d, row, profile, PlanContext())
    cost, shown = planned.latency, planned.latency.cls.name
    if kind_of(d) is Kind.GUIDE and planned.route is Route.RULE and cost.cuts_speech != "no":
        shown += "; INTERRUPT (possible)"
    cap = planned.slot.cap_s if planned.slot is not None else 0.0
    cells = (name, cls.format(cls=shown), f"{cost.audio_delay_ms}", used.format(cap=f"{cap or 0.0:g}"), default)
    return dict(zip(_COLUMNS, cells, strict=True))


_COLUMNS = ("Mechanism", "Class", "Cost on an ordinary turn", "Cost when used", "Default (balanced)")
_STEERED: Mapping[str, tuple[tuple[str, Directive, str, str, str], ...]] = {      # after which mechanism -> directive rows
    "Stage change: permission": ((
        "Stage change: guidance", StageNote("x"), "{cls}",
        "held up to {cap} s (c, gpt-live-1). On gemini-live-1 the reply after a stage change may be slower, because "
        "replacing instructions invalidates the prefix cache (unmeasured; probe gem-2 times it)", "**on**"),),
    "Barge-in: duck, then cut": ((
        "`note`, silent progress", Note("x"), "{cls}",
        "the *note* arrives later: median 1.0 s in the one measured project, and hand-offs got 0.2 s faster "
        "(p, gpt-live-1.1). On a quiet GPT-Live line it waits for the next committed turn", "**on**"),),
    "Protection of the acknowledgement and of requested speech": (
        ('`guide` at `"soon"`', Guide("x"), "{cls} when forced at its cap",
         "held up to {cap} s, then sent and marked forced. A forced send while the voice speaks cuts the sentence on "
         "GPT-Live", "per call"),
        ("`guide` with untrusted text (`agent_director`)", Guide("x", trusted=False), "{cls}",
         "travels as a fact, so it waits like a note, with the guide's {cap} s cap (p, openai:I)", "per call"),
        ('`tell` at `"soon"`', Tell("x"), "{cls}", "held up to {cap} s, then expired; plus one generation", "per call"),
        ('any verb at `"now"`', Tell("x", when="now"), "{cls} where the channel can cut speech", "the rest of the sentence",
         "per call"),
        ("`say(clip)`", Say(_SAMPLE), '{cls} after a floor wait; INTERRUPT at `"now"` or when it takes the floor at its cap',
         "waits at most {cap} s for a safe moment, then takes the floor for the clip's length", "per call"),
        ("`silence`", Silence(), "{cls}",
         "one transport clear (about `lead_ms`); then a stop order where the model takes one", "per call"),
        ("`correct`", Correct("x"), "{cls}",
         "clear; stop order and its ack (0.5-2.1 s in 28 recorded acks, p) and quiet; one generation with the gate closed",
         "per call")),
}
# the non-directive rows of 3.3 as data: mechanism, class, costs, default. The figures are filled in by latency_table()
MECHANISMS: tuple[Mapping[str, str], ...] = tuple(dict(zip(_COLUMNS, cells, strict=True)) for cells in (
    ("Tool gateway: stage allow-list, gates, revision check", "LOCAL", "0",
     "a dictionary lookup",
     "**on**"),
    ("Task ledger, idempotency", "LOCAL", "0",
     "0",
     "**on**"),
    ("Commit guard (caller quiet before a write)", "LOCAL", "0",
     "a *write* waits until the caller has been quiet {write_quiet_ms} ms, at most {write_settle_s} s (d). "
     "The voice talking never delays it. No audio is delayed",
     "**on**"),
    ("Stage change: permission", "LOCAL", "0",
     "0",
     "**on**"),
    ("Local stop phrases, monitors in `observe` mode", "LOCAL", "0, for pure checks",
     "transcript lag plus the rule; some audio escapes. A synchronous check slower than 5 ms is moved off "
     "the audio loop",
     "**on** / when supplied"),
    ("Barge-in: duck, then cut", "INTERRUPT (local)", "0",
     "duck within about 60 ms; cut after {barge_confirm_ms} ms of evidence (d). A cut caused by noise "
     "loses speech until the resume rule fires: {barge_dismiss_ms} ms after the noise ends when no caller "
     "words arrive, {yield_cap_s} s at most",
     "**on**"),
    ("Protection of the acknowledgement and of requested speech", "NEXT_UTTERANCE", "0",
     "other directives wait up to {ack_window_s} s after a hand-off and up to {speech_owed_s} s after we "
     "asked for speech (d)",
     "**on**"),
    ("Director", "by its action", "0",
     "`settle_ms` (0.6 s) after the caller stops, plus its review, **in parallel with the voice's reply**; "
     "then the action's own class (a guide then waits for the reply to end)",
     "when supplied"),
    ("Idle prompt", "NEXT_UTTERANCE", "0",
     "one generation after {idle_after_s} s of dead air with nothing open",
     "phone transports"),
    ("Delegated work (the agent)", "BRAIN", "0 on turns that do not delegate",
     "the agent's own time. One published run: about 1 s to the hand-off, the tool, about 1.4 s "
     "result-to-speech (p)",
     "with `agent=`"),
    ("Hand-off settle", "BRAIN", "0",
     "{settle_brisk}-{settle_normal} ms before the agent starts on GPT-Live; up to {settle_gemini} ms on "
     "gemini-live-1 (p)",
     "with `agent=`"),
    ("Gemini delegate call: inline window", "BRAIN", "0 on undelegated turns",
     "the call stays open for up to `inline_answer_s` ({inline_answer_s} s) on each delegated turn whose "
     "agent is slower. The prompt asks for a one-sentence bridge before the call, so the window is silent "
     "only when the model skipped it (p, gem-5)",
     "with `agent=` on gemini-live-1"),
    ("Bidi sibling-result join", "BRAIN", "0",
     "{join_results_ms} ms from a call's arrival, in case a sibling call follows in another frame; a tool "
     "slower than that pays nothing (p, gem-11)",
     "gemini-live-1"),
    ("Interpreter model before the agent", "BRAIN", "-",
     "1.8 s of a 5.7 s answer in the one published breakdown (p)",
     "**never added**"),
    ("Answer held while the caller talks, or while their new words are undecided", "BRAIN", "0",
     "rest of the caller's utterance, at most {answer_cap_s} s (p)",
     "**on**"),
    ("Missed hand-off recovery (rules)", "BRAIN", "0",
     "{reply_grace_s} s grace when the caller answered the agent's own question; otherwise "
     "{handoff_grace_s} s (p: a constant in OpenAI's sample; LiveKit uses 0.5 s). Then the agent. No model "
     "call decides",
     "{recovery}"),
    ("Recovery `triage=` classifier (yours)", "BRAIN", "0",
     "one call of yours per unclear undelegated turn",
     "off until given"),
    ("Unheard-answer re-offer", "NEXT_UTTERANCE", "0",
     "{spoken_window_s} s to notice, one append, once",
     "{reoffer}"),
    ('Spoken "still working"', "NEXT_UTTERANCE", "0",
     "after {update_after_s} s with nobody audible in an open task (d); re-offered once if not spoken; "
     "then after {repeat_update_s} s, doubling",
     "**on**"),
    ("Waiting clip", "LOCAL", "0",
     "our own audio after {silence_cap_s} s with nobody audible in an open task (d): the only certain "
     "bound on silence",
     "when `waiting_clip=` or `speaker=` is given"),
    ("Spoken approval", "BRAIN", "0",
     "question and reply: typically 5-10 s. Bounded at about 60 s (floor wait {tell_cap_s} s, heard check "
     "{spoken_window_s} s, {question_timeout_s} s reply window, one clarification). A yes is read once the caller has been quiet for 700 ms. The task deadline is "
     "paused meanwhile",
     "tools with `confirm=`"),
    ("Monitor in `hold` mode, armed", "HOLD, up to {hold_ms} ms", "**0 while disarmed**",
     "up to `hold_ms` once per utterance while armed (c: OpenAI's guardrail sample, 0.5 s transcript + "
     "0.61 s p95 check)",
     "{armed}"),
    ("Standing hold", "HOLD, {hold_ms} ms", "on **all** speech",
     "-",
     "{standing}"),
    ("Untranscribed-speech guard", "INTERRUPT (close the gate) or RECONNECT (rebase), by the model row", "0",
     "the gate stays closed until transcripts resume, 15 s at most",
     "**report only**; the gate action is armed for two utterances after an interrupted checked reading; always on in strict"),
    ("No-reply watchdog (Gemini rows)", "NEXT_UTTERANCE, then RECONNECT", "0",
     "one nudge after {no_reply_s} s without output to a real caller turn; a rebase on the second miss (p)",
     "**on**"),
    ("`rebase()` / rollover", "RECONNECT", "0",
     "connect + start + seed; planned ones happen at a pause",
     "on expiry, or explicit"),
))
