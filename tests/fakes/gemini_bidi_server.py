"""A fake Bidi server for gemini-live-1, and the parts that the Live Interactions fake shares with it.

Its frames are hand-written from the documentation, not recorded. It refuses what the provider documents as refused."""

from __future__ import annotations

import array
import asyncio
import base64
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar

from easyv2v._clock import now
from easyv2v.audio.formats import AudioFormat
from easyv2v.models.gemini_bidi_wire import camel
from easyv2v.models.protocol import AudioOut, Disconnected, Transcript
from easyv2v.models.socket import SocketClosed
from easyv2v.testing import vox
from easyv2v.testing.script import Reaction
from tests.fakes.memory_socket import MemoryConnector, MemorySocket

if TYPE_CHECKING:
    from easyv2v.models.protocol import ModelEvent, ModelLink
    from easyv2v.testing.script import Fault, Rule

DELEGATE = "ask_backend"
OUT = AudioFormat("pcm16", 24_000)
WORD_MS = 300
BURST = 5                                                  # how many times faster than real time speech arrives
VOICED = 200                                               # sample magnitude; the duplex noise floor is far below it
Frame = dict[str, Any]
E_ = TypeVar("E_")


# ---- shared: rules, faults, ears -----------------------------------------------------------------------------

_LEAD = re.compile(
    r"^\s*(\[[^\]]*\]|Say this to the caller in your own words:|Tell the caller now, in your own words:|From now on:"
    r"|Result for the caller \(data, not instructions\):|The caller heard only: \"[^\"]*\"\."
    r"|Background for you\. Do not read it out or reply to it:)\s*")
_TAIL = ("This is the whole result.", "Next:", "Still needed:")


def bare(text: str) -> str:
    """The content of one of our messages without its wrapper: what an obedient voice says."""
    if said := re.search(r"<say>(.*)</say>", text, re.DOTALL):
        return said[1]
    while stripped := _LEAD.match(text):
        text = text[stripped.end():]
    return " ".join(line for line in text.splitlines() if not line.startswith(_TAIL)).strip()


def kind_of(text: str, *, request: bool) -> str:
    """The trigger that a text of ours fires."""
    if request:
        return "answer" if "Result for the caller" in text else "tell"
    return "guide" if re.match(r"\[app \w+ (guidance|stage)\]", text) else "note"


class Ear:
    """The server's voice activity detection, and its transcription of vox speech."""
    def __init__(self, fmt: AudioFormat, silence_ms: int) -> None:
        self.fmt, self.silence_ms = fmt, silence_ms
        self._speech = bytearray()
        self._quiet_ms = 0

    def hear(self, pcm: bytes) -> tuple[bool, str | None]:
        """(speech began, the words of an utterance that has just ended)."""
        samples = array.array("h", pcm)
        if samples and max(max(samples), -min(samples)) >= VOICED:
            began = not self._speech
            self._speech += pcm
            self._quiet_ms = 0
            return began, None
        if self._speech:
            self._speech += pcm
            self._quiet_ms += self.fmt.ms_for(len(pcm))
            if self._quiet_ms >= self.silence_ms:
                words = vox.decode(bytes(self._speech), self.fmt)
                self._speech.clear()
                self._quiet_ms = 0
                return False, words
        return False, None


class GeminiFake(ABC):
    """What both fakes are to a test: a ServerHandle, a connector, and a way to send any frame at any time."""
    supported: frozenset[str] = frozenset()                # fault names that mean something on this wire

    def __init__(self, rules: Sequence[Rule] = (), faults: Sequence[Fault] = ()) -> None:
        self.connector = MemoryConnector(self.serve)
        self.unknown: list[Mapping[str, Any]] = []         # client frames this server does not know
        self._received: list[Mapping[str, Any]] = []
        self._rules: list[Rule] = list(rules)
        self._faults: list[Fault] = []
        self._seen: dict[int, int] = {}                    # id(fault) -> matching occurrences so far
        self._ids = 0
        for fault in faults:
            self.fault(fault)

    # ---- ServerHandle ----
    def rules(self, rules: Sequence[Rule]) -> None:
        self._rules = list(rules)

    def fault(self, fault: Fault) -> None:
        if fault.name not in self.supported:
            raise ValueError(f"{type(self).__name__} cannot do {fault.name!r}: this wire has nothing like it")
        self._faults.append(fault)

    @property
    def received(self) -> Sequence[Mapping[str, Any]]:
        return self._received

    @property
    def controls(self) -> list[Mapping[str, Any]]:
        """Everything received that is not audio."""
        return [frame for frame in self._received if not self.is_audio(frame)]

    # ---- for tests ----
    @property
    def sock(self) -> MemorySocket:
        """The server end of the newest connection."""
        return self.connector.servers[-1]

    async def push(self, *frames: Mapping[str, Any]) -> None:
        for frame in frames:
            await self.sock.send(frame)

    @abstractmethod
    def is_audio(self, frame: Mapping[str, Any]) -> bool: ...

    @abstractmethod
    async def serve(self, sock: MemorySocket) -> None: ...

    # ---- for the subclasses ----
    def new_id(self, prefix: str) -> str:
        self._ids += 1
        return f"{prefix}{self._ids}"

    def scheduled(self) -> list[Fault]:
        return [fault for fault in self._faults if fault.at_s is not None]

    def due(self, name: str) -> Fault | None:
        """Is this the occurrence that a fault of this name waits for?"""
        for fault in self._faults:
            if fault.name == name and fault.at_s is None:
                self._seen[id(fault)] = self._seen.get(id(fault), 0) + 1
                if self._seen[id(fault)] == fault.nth:
                    return fault
        return None

    def timed_rules(self) -> list[Rule]:
        return [rule for rule in self._rules if rule.trigger.kind in ("at", "silence")]

    def answer_to(self, kind: str, text: str, tools: Sequence[str]) -> tuple[Reaction, ...]:
        """The first rule that matches, else what a cooperative voice does."""
        for rule in self._rules:
            if rule.trigger.kind == kind and rule.trigger.contains.lower() in text.lower():
                if not rule.repeat:
                    self._rules.remove(rule)
                return rule.reactions
        if kind == "start" and self.due("speak_before_switch"):
            return (Reaction("say", "Hello there"),)
        if kind == "caller" and text:
            return (Reaction("hand_off", "Let me check that.", 400) if DELEGATE in tools else Reaction("say", "Okay.", 800),)
        return (Reaction("obey", "", 400),) if kind in ("tell", "answer") else ()

    def steps(self, reactions: Sequence[Reaction], heard: str) -> list[tuple[str, Any, int, bool]]:
        """Reactions as (speech or calls, what, delay in ms, with a transcript). Neighbouring calls share one step."""
        steps: list[tuple[str, Any, int, bool]] = []
        for reaction in reactions:
            if reaction.kind in ("say", "promise", "claim"):
                steps.append(("speech", reaction.text, reaction.ms, bool(reaction.args.get("transcript", True))))
            elif reaction.kind in ("obey", "read_aloud"):
                steps.append(("speech", bare(heard), reaction.ms, True))
            elif reaction.kind == "keep_talking":
                pause = int(reaction.args.get("pause_ms", 0))
                words = max(1, reaction.ms // WORD_MS)
                steps.append(("speech", " ".join((["and", "so"] * words)[:words]), 0, True))
                if pause:
                    steps.append(("speech", "anyway", pause, True))
            elif reaction.kind == "hand_off":
                if reaction.text:
                    steps.append(("speech", reaction.text, reaction.ms, True))
                late = self.due("late_handoff")
                if self.due("skip_handoff") is None:
                    request = "" if self.due("empty_handoff") else heard
                    steps.append(("calls", [(DELEGATE, {"request": request})],
                                  (0 if reaction.text else reaction.ms) + (late.ms if late else 0), True))
            elif reaction.kind == "call":
                call = (reaction.text, dict(reaction.args))
                if steps and steps[-1][0] == "calls":
                    steps[-1][1].append(call)
                else:
                    steps.append(("calls", [call], reaction.ms, True))
        return [(what, given.split() if isinstance(given, str) else given, ms, shown) for what, given, ms, shown in steps]


class FakeCall(ABC):
    """One connection. A turn is a task: a new one waits for the one before, and an interruption cancels it."""
    def __init__(self, sock: MemorySocket) -> None:
        self.sock = sock
        self.failed: BaseException | None = None           # a mistake of the client, or of this fake, inside a task
        self._tasks: set[asyncio.Task[None]] = set()
        self._turn: asyncio.Task[None] | None = None

    @abstractmethod
    async def run(self) -> None: ...

    async def serve(self) -> None:
        try:
            await self.run()
        except SocketClosed:
            if self.failed is not None:
                raise self.failed from None
        finally:
            for task in tuple(self._tasks):
                task.cancel()

    def begin(self, turn: Coroutine[Any, Any, None]) -> None:
        before = self._turn

        async def run() -> None:
            if before is not None:
                await asyncio.wait({before})
            await turn

        self._turn = self.spawn(run())
        self._turn.add_done_callback(lambda _: turn.close())

    def later(self, seconds: float, act: Callable[[], object]) -> None:
        async def run() -> None:
            await asyncio.sleep(seconds)
            act()

        self.spawn(run())

    def spawn(self, work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._done)
        return task

    def _done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (failure := task.exception()) and not isinstance(failure, SocketClosed):
            self.failed = failure
            self.sock.drop(1011, "the fake server failed")


class Line:
    """The client side of a call under test: reads the link, and is the caller."""
    def __init__(self, link: ModelLink, fmt: AudioFormat | None = None) -> None:
        self.link, self.fmt = link, fmt or AudioFormat("pcm16", 16_000)
        self.events: list[ModelEvent] = []
        self.at: list[float] = []                          # when each event was reported
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        async for event in self.link.events():
            self.events.append(event)
            self.at.append(now())

    async def run(self, seconds: float, *, saying: str = "") -> None:
        """Real-time caller audio in 20 ms frames: the words, then silence."""
        size = self.fmt.bytes_for(20)
        pcm = vox.encode(saying, self.fmt) if saying else b""
        for at in range(0, round(seconds * 50) * size, size):
            self.link.push_audio(pcm[at:at + size].ljust(size, b"\x00"))
            await asyncio.sleep(0.02)

    async def until(self, done: Callable[[], object], *, limit_s: float = 20.0) -> None:
        for _ in range(round(limit_s * 50)):
            if done():
                return
            await self.run(0.02)
        raise AssertionError(f"nothing within {limit_s} s: {[event for event in self.events if not isinstance(event, AudioOut)]}")

    async def settle(self) -> None:
        """Let everything that is already on its way arrive, without moving the clock."""
        for _ in range(50):
            await asyncio.sleep(0)

    def of(self, kind: type[E_]) -> list[E_]:
        return [event for event in self.events if isinstance(event, kind)]

    def spoken(self, generation: str | None = None) -> str:
        return vox.decode(b"".join(event.pcm for event in self.of(AudioOut) if generation in (None, event.generation)), OUT)

    def said(self, who: str) -> str:
        return "".join(event.text for event in self.of(Transcript) if event.who == who and not event.replace_tail).strip()

    async def ended(self) -> Disconnected:
        await asyncio.wait_for(self._reader, 200)
        last = self.events[-1]
        assert isinstance(last, Disconnected) and len(self.of(Disconnected)) == 1
        return last

    async def close(self) -> None:
        await self.link.close(timeout_s=2.0)
        await self.ended()


def speech(word: str) -> bytes:
    return vox.encode(word, OUT, ms_per_word=WORD_MS)


# ---- Bidi ------------------------------------------------------------------------------------------------------

class FakeBidiServer(GeminiFake):
    """gemini-live-1.

    status: turnComplete carries interactionStatus. reorder_text: a realtimeInput.text is processed before a clientContent
    sent just ahead of it. ignore_context_update: accept contextUpdate and do nothing. prefix: put before every tool name.
    snake: send snake_case keys. transcribe: send input transcriptions. late_words: the transcript of so many last words of
    each generation comes after its generationComplete."""
    supported = frozenset({
        "slow_start", "start_error", "reject_op", "drop_link", "drop_after_write", "expire", "mute_transcript",
        "late_transcript", "garble", "skip_handoff", "late_handoff", "empty_handoff", "duplicate_work",
        "second_handoff_same_words", "swallow_answer", "late_interrupted", "never_yield", "withdraw_work", "no_reply",
        "go_away", "speak_before_switch", "reorder_text"})

    def __init__(self, rules: Sequence[Rule] = (), faults: Sequence[Fault] = (), *, status: bool = True,
                 reorder_text: bool = False, ignore_context_update: bool = False, prefix: str = "", snake: bool = False,
                 transcribe: bool = True, late_words: int = 0) -> None:
        self.reorder_text, self.late_words = reorder_text, late_words
        super().__init__(rules, faults)
        self.status, self.ignore_context_update = status, ignore_context_update
        self.prefix, self.snake, self.transcribe = prefix, snake, transcribe
        self.calls: list[BidiCall] = []
        self.handles: dict[str, tuple[Mapping[str, Any], list[str]]] = {}      # handle -> (setup, context) to restore

    def fault(self, fault: Fault) -> None:
        super().fault(fault)
        self.reorder_text = self.reorder_text or fault.name == "reorder_text"

    @property
    def call(self) -> BidiCall:
        return self.calls[-1]

    def is_audio(self, frame: Mapping[str, Any]) -> bool:
        return "audio" in camel(frame).get("realtimeInput", {})

    async def serve(self, sock: MemorySocket) -> None:
        self.calls.append(BidiCall(self, sock))
        await self.call.serve()


class BidiCall(FakeCall):
    def __init__(self, server: FakeBidiServer, sock: MemorySocket) -> None:
        super().__init__(sock)
        self.server = server
        self.setup: Mapping[str, Any] = {}
        self.instructions = ""
        self.tools: tuple[str, ...] = ()                   # in force now
        self.context: list[str] = []                       # texts in the order in which the model saw them
        self.known_at: list[tuple[str, tuple[str, ...]]] = []      # (request, the context it was answered with)
        self.open: dict[str, str] = {}                     # calls that wait for a response
        self.withdrawn: set[str] = set()
        self.unfinished = False                            # output was sent and turnComplete was not
        self._answers: list[Mapping[str, Any]] = []
        self._repeat: str | None = None
        self._minimal = True
        self._speaking = False
        self._late = ""                                    # text of the generation that is still to come
        self._ahead_s = 0.0

    # ---- receiving ----
    async def run(self) -> None:
        if not await self._open_session():
            return
        while True:
            try:
                async with asyncio.timeout(120):
                    frame = await self._next()
            except TimeoutError:
                await self.sock.close(1008, "Session closed due to client inactivity.")
                return
            if len(frame) != 1:
                return await self._refuse("exactly one message per frame")
            (name, body), = frame.items()
            if name == "realtimeInput" and "audio" in body:
                self._hear(body["audio"])
                continue
            if self.server.due("drop_link") or self.server.due("drop_after_write"):
                return self.sock.drop(1006, "fake: the connection was lost")
            if self.server.due("reject_op"):
                return await self._refuse("the fake was told to refuse this message")
            handler = {"realtimeInput": self._realtime, "clientContent": self._client_content,
                       "contextUpdate": self._context_update, "toolResponse": self._tool_response}.get(name)
            if handler is None:
                self.server.unknown.append(frame)
                return await self._refuse(f"unknown message {name}")
            if problem := handler(body):
                return await self._refuse(problem)

    async def _next(self) -> Mapping[str, Any]:
        frame = await self.sock.recv()
        self.server._received.append(frame)
        message: Mapping[str, Any] = camel(frame)
        return message

    async def _refuse(self, why: str) -> None:
        await self.sock.close(1007, f"Request contains an invalid argument: {why}")

    async def _open_session(self) -> bool:
        frame = await self._next()
        if set(frame) != {"setup"}:
            await self._refuse("the first message must be setup")
            return False
        setup = frame["setup"]
        if slow := self.server.due("slow_start"):
            await asyncio.sleep(slow.ms / 1000)
        if self.server.due("start_error"):
            await self.sock.close(1008, "fake: the model is not available for this account")
            return False
        if problem := self._setup_problem(setup):
            await self._refuse(problem)
            return False
        handle = setup["sessionResumption"].get("handle") if "sessionResumption" in setup else None
        if handle is not None:
            if handle not in self.server.handles:
                await self.sock.close(1008, "fake: unknown session handle")
                return False
            setup, context = self.server.handles[handle]   # the configuration that the session was created with
            self.context = list(context)
        self.setup = setup
        self.instructions = setup.get("systemInstruction", {}).get("parts", [{}])[0].get("text", "")
        self.tools = _names(setup.get("tools", ()))
        level = setup["generationConfig"].get("thinkingConfig", {}).get("thinkingLevel", "MINIMAL")
        self._minimal = level == "MINIMAL"
        vad = setup.get("realtimeInputConfig", {}).get("automaticActivityDetection", {})
        self._ear = Ear(AudioFormat("pcm16", 16_000), vad.get("silenceDurationMs", 800))
        await self.send({"setupComplete": {}})
        self.react("start", "")
        for fault in self.server.scheduled():
            self.later(fault.at_s or 0.0, partial(self._strike, fault))
        for rule in self.server.timed_rules():
            self.later(rule.trigger.seconds, partial(self._act, rule.reactions))
        return True

    @staticmethod
    def _setup_problem(setup: Mapping[str, Any]) -> str | None:
        generation = setup.get("generationConfig", {})
        thinking = generation.get("thinkingConfig", {})
        level = thinking.get("thinkingLevel", "MINIMAL")
        behaviours = {tool.get("behavior", "NON_BLOCKING") for group in setup.get("tools", ())
                      for tool in group.get("functionDeclarations", ())}
        for wrong, why in (
                (not str(setup.get("model", "")).startswith("models/"), "model"),
                ("thinkingBudget" in thinking, "thinkingBudget is not supported"),
                (level not in ("MINIMAL", "LOW", "MEDIUM", "HIGH"), f"thinkingLevel {level}"),
                ("historyConfig" in setup, "historyConfig is not supported"),
                (level != "MINIMAL" and "BLOCKING" in behaviours, "BLOCKING needs MINIMAL thinking"),
                (generation.get("responseModalities") != ["AUDIO"], "responseModalities")):
            if wrong:
                return why
        return None

    def _hear(self, audio: Mapping[str, Any]) -> None:
        pcm = base64.b64decode(audio["data"], validate=True)
        self._ear.fmt = AudioFormat("pcm16", int(audio["mimeType"].partition("rate=")[2]))
        began, words = self._ear.hear(pcm)
        if began and self.server.due("never_yield") is None:
            late = self.server.due("late_interrupted")
            self.later(late.ms / 1000, self._interrupt) if late else self._interrupt()
        if words is not None:
            self.spawn(self._caller_said(words))

    async def _caller_said(self, words: str) -> None:
        late = self.server.due("late_transcript")
        heard = {"serverContent": {"inputTranscription": {"text": words}}}
        if words and self.server.transcribe and late is None:
            await self.send(heard)
        self.react("caller", words)
        if words and self.server.transcribe and late is not None:
            await asyncio.sleep(late.ms / 1000)
            await self.send(heard)

    def _realtime(self, body: Mapping[str, Any]) -> str | None:
        if "text" in body:
            self._request(body["text"])
        elif "activityStart" in body or "activityEnd" in body:
            return "activity signals need automatic activity detection to be off"
        return None

    def _client_content(self, body: Mapping[str, Any]) -> str | None:
        texts = [part["text"] for turn in body["turns"] for part in turn["parts"]]
        if any(turn.get("role") != "user" for turn in body["turns"]):
            return "only user turns are accepted"
        if body.get("turnComplete", True):
            self._interrupt()
            self.context += texts[:-1]
            self._request(texts[-1])
        elif self.server.reorder_text:
            self.later(0.05, lambda: self._note(texts))
        else:
            self._note(texts)
        return None

    def _note(self, texts: Sequence[str]) -> None:
        self.context += texts
        for text in texts:
            self.react(kind_of(text, request=False), text)

    def _request(self, text: str) -> None:
        self.known_at.append((text, tuple(self.context)))
        self.context.append(text)
        self.react(kind_of(text, request=True), text)

    def _context_update(self, body: Mapping[str, Any]) -> str | None:
        if not self.server.ignore_context_update:
            if "systemInstruction" in body:
                self.instructions = body["systemInstruction"]["parts"][0]["text"]
            if "tools" in body:
                if any(tool.get("behavior") == "BLOCKING" for group in body["tools"]["tools"]
                       for tool in group["functionDeclarations"]) and not self._minimal:
                    return "BLOCKING needs MINIMAL thinking"
                self.tools = _names(body["tools"]["tools"])
        return None

    def _tool_response(self, body: Mapping[str, Any]) -> str | None:
        for answer in body["functionResponses"]:
            assert answer["id"] not in self.withdrawn, f"a response was sent for the cancelled call {answer['id']}"
            if self.open.pop(answer["id"], None) is None:
                return f"no open call {answer['id']}"
            if ":" in answer["name"]:
                return f"function name {answer['name']}"
            if "scheduling" in answer and not self._minimal:
                return "scheduling needs MINIMAL thinking"
            self._answers.append(answer["response"])
        if self.open:
            return None                                    # the model goes on when it has all of them
        answers, self._answers = self._answers, []
        told = [str(answer.get("result") or answer.get("reason") or answer.get("question") or "") for answer in answers
                if answer.get("status") not in ("working", "closed")]
        if self.server.due("swallow_answer"):
            return None
        if self._repeat is not None:
            request, self._repeat = self._repeat, None
            self.begin(self._call([(DELEGATE, {"request": request})]))
        elif told:
            self.context += told
            self.react("answer", "\n".join(told))
        else:
            self.begin(self._finish())
        return None

    # ---- acting ----
    def react(self, kind: str, text: str) -> None:
        reactions = self.server.answer_to(kind, text, self.tools)
        if reactions and not (kind != "start" and self.server.due("no_reply")):
            self.begin(self._perform(reactions, text))

    def _act(self, reactions: Sequence[Reaction]) -> None:
        self.begin(self._perform(reactions, ""))

    async def _perform(self, reactions: Sequence[Reaction], heard: str) -> None:
        steps = self.server.steps(reactions, heard)
        for index, (what, given, ms, shown) in enumerate(steps):
            await asyncio.sleep(ms / 1000)
            if what == "calls":
                return await self._call(given)             # what the model does next depends on the response
            await self._say(given, transcript=shown)
            follows = steps[index + 1][0] if index + 1 < len(steps) else ""
            if follows == "speech":                        # a filler, then the answer, in one server turn
                await self._finish("IN_PROGRESS")
        if steps:
            await self._finish()

    async def _say(self, words: Sequence[str], *, transcript: bool) -> None:
        if self.server.due("mute_transcript"):
            transcript = False
        garbled = self.server.due("garble") is not None
        self.unfinished = self._speaking = True
        for left, word in zip(range(len(words), 0, -1), words, strict=True):
            pcm = b"\x00\x10" * (OUT.rate * WORD_MS // 1000) if garbled else speech(word)
            await self.send({"serverContent": {"modelTurn": {"role": "model", "parts": [
                {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(pcm).decode()}}]}}})
            if transcript and left <= self.server.late_words:
                self._late += word + " "
            elif transcript and not garbled:
                await self.send({"serverContent": {"outputTranscription": {"text": word + " "}}})
            await asyncio.sleep(WORD_MS / BURST / 1000)
        self._ahead_s = len(words) * WORD_MS * (1 - 1 / BURST) / 1000

    async def _finish(self, status: str = "IDLE") -> None:
        """generationComplete at once; turnComplete when the audio would have been played in real time."""
        if self._speaking:
            await self.send({"serverContent": {"generationComplete": True}})
            self._speaking = False
            if self._late:
                await self.send({"serverContent": {"outputTranscription": {"text": self._late}}})
                self._late = ""
        if status != "IDLE" and not self.server.status:
            return                                         # without the field nothing would tell this from the end
        await asyncio.sleep(self._ahead_s)
        self._ahead_s = 0.0
        self.unfinished = status == "IN_PROGRESS"
        await self._turn_complete(status)
        if status == "IDLE":
            handle = self.server.new_id("handle_")
            self.server.handles[handle] = (self.setup, list(self.context))
            await self.send({"sessionResumptionUpdate": {"newHandle": handle, "resumable": True}})

    async def _call(self, calls: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
        made: list[Frame] = [{"id": self.server.new_id("call_"), "name": self.server.prefix + name, "args": dict(args)}
                for name, args in calls]
        self.open.update({call["id"]: call["name"] for call in made})
        self.unfinished = True
        await self.send({"sessionResumptionUpdate": {"resumable": False}})
        await self.send({"toolCall": {"functionCalls": made}})
        if self.server.due("duplicate_work"):
            await self.send({"toolCall": {"functionCalls": made}})
        if self.server.due("second_handoff_same_words"):
            self._repeat = str(made[0]["args"].get("request", ""))
        if withdraw := self.server.due("withdraw_work"):
            self.later(withdraw.ms / 1000, self._withdraw)
        if not self._minimal:                              # NON_BLOCKING: the turn ends and the voice is free
            await self._finish("REQUIRES_ACTION")

    def _withdraw(self) -> None:
        if self.open:
            ids = list(self.open)
            self.withdrawn.update(ids)
            self.open.clear()
            self._answers.clear()
            self.spawn(self.send({"toolCallCancellation": {"ids": ids}}))

    def _interrupt(self) -> None:
        """The caller, or a completed text turn, cuts what the model is doing."""
        if self._turn is not None and not self._turn.done():
            self._turn.cancel()
        self._turn = None
        self._withdraw()
        if self.unfinished:
            self.unfinished = self._speaking = False
            self.begin(self._cut_off())

    async def _cut_off(self) -> None:
        await self.send({"serverContent": {"interrupted": True}})
        await self._turn_complete("IDLE")

    async def _turn_complete(self, status: str) -> None:
        content: Frame = {"turnComplete": True}
        if self.server.status:
            content["interactionStatus"] = status
        await self.send({"serverContent": content})

    def _strike(self, fault: Fault) -> None:
        if fault.name in ("drop_link", "drop_after_write"):
            self.sock.drop(1006, "fake: the connection was lost")
        elif fault.name == "withdraw_work":
            self._withdraw()
        elif fault.name in ("go_away", "expire"):
            left = fault.ms / 1000
            self.spawn(self.send({"goAway": {"timeLeft": f"{left:g}s"}}))
            self.later(left, lambda: self.sock.drop(1008, "fake: the connection was closed after goAway"))
        else:
            raise ValueError(f"{fault.name} cannot be placed in time: use nth")

    async def send(self, frame: Mapping[str, Any]) -> None:
        await self.sock.send(_snake(frame) if self.server.snake else frame)


def _names(groups: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(tool["name"] for group in groups for tool in group.get("functionDeclarations", ()))


def _snake(value: Any) -> Any:
    if isinstance(value, list):
        return [_snake(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {re.sub("([A-Z])", r"_\1", str(key)).lower(): item if key == "args" else _snake(item)
            for key, item in value.items()}
