# Addendum to the v0.1 specification: readings fixed by the foundation package

The foundation package (WP0a) was built and reviewed against `SPEC.md`. Where the specification was silent,
ambiguous or inconsistent, the reading below was chosen and is now embodied in the tree. Every engineer codes
against these readings. `SPEC.md` was unchanged by the foundation package; the changes made to it later are listed
under "Integration decisions" at the end.

## Seams and conventions added for the parallel packages

- Rule data encoding is not in the spec (8.4 gives only the builders). The tree pins it in comments in testing/script.py and WP5, WP6 and WP7 must all use it: says -> Reaction('say', text, after_ms, {'transcript': transcript}); hands_off -> Reaction('hand_off', ack or '', after_ms); promises -> Reaction('promise', text); calls -> Reaction('call', tool, 0, arguments); obeys -> Reaction('obey', '', after_ms); ignores -> Reaction('ignore'); reads_aloud -> Reaction('read_aloud'); claims -> Reaction('claim', text); keeps_talking -> Reaction('keep_talking', '', ms, {'pause_ms': pause_ms}); always -> repeat=True; on_start/on_caller/on_note/on_guide/on_tell/on_answer/on_stop_order/on_silence/at -> Trigger kinds 'start', 'caller', 'note', 'guide', 'tell', 'answer', 'stop_order', 'silence', 'at' with contains/seconds in the fields of the same name. Rule.__init__ is now implemented in the skeleton (data only); WP5 should keep it as is.
- Deviation: models/socket.py has a function the spec's code block does not show, open_websocket(url, headers) -> JsonSocket, owned by WP0b. The spec says only that the default Connector 'opens a real websocket'. WP6/WP7 write `connector or open_websocket`. Reading for failures: a closed or failed socket surfaces as SocketClosed(code, reason) / WireEngine.closed; adapters map close codes to Disconnected themselves (7.3/7.4).
- Deviation: transports/server.py has a signature the spec does not give (section 4 lists only its purpose): serve(mode, on_call, *, host, port, token, max_calls, **transport_options), owned by WP1, called by WP9's VoiceApp.serve for 'browser' and 'twilio' with on_call = a function that builds app.session(transport) and runs it. It serves until cancelled, builds one transport per accepted call, raises E204 for a non-loopback host without a token, and refuses calls beyond max_calls.
- rehearse(app, like=, agent=) has no specified way to replace an app's model and agent: VoiceApp.session(transport, **overrides) cannot override either. Reading implemented: VoiceApp stores `model` and `agent` as plain attributes that session() reads on every call (WP9 must keep them and must not copy them elsewhere at construction); rehearse (WP5) makes copy.copy(app), replaces both attributes, and calls app.session(caller.transport, profile=...) with the transport of the rehearsal's Caller (a bare MemoryTransport has no decoder, so played_words would be missing).
- E116 needs to know whether an agent uses a live model, and BrainInfo has no such field. Reading implemented (comment in brains/protocol.py): a framework adapter (WP8) sets a plain attribute needs_live_model = True on the Brain object unless it recognises the framework's key-free test model; WP5 reads getattr(adapt_agent(app.agent), 'needs_live_model', False). PlainBrain and ScriptedBrain do not set it. BrainInfo is unchanged.
- The spec does not say how the test kit reaches the journal of a live session when journal=False (asserts use the played_words record). Reading implemented: Session keeps its Journal as self._journal (WP4); WP5 reads records() from it and otherwise falls back to journal_path with read_journal().
- Contract suites: the spec names the three files but not the class names. Convention now in tests/contract/base.py: model_contract.py defines VoiceModelContract(base.VoiceModelContract) (WP5), transport_contract.py defines TransportContract(base.TransportContract) (WP1), brain_contract.py defines BrainContract(base.BrainContract) (WP3). Subjects in WP1/WP3/WP5/WP6/WP7/WP8 write `contract = pytest.importorskip('tests.contract.model_contract')` and derive from contract.<Name>; their subject classes are skipped until the suite's owner has written it. No placeholder suite files were created.
- Stand-ins are deliberately not the spec's behaviour. Wrapper stand-ins return '<name> ' plus their arguments, not the texts of 5.10; plan() returns one plausible plan per directive kind regardless of the row; lower() emits one bare op per batch; the audio stand-ins handle PCM16 only (G.711 only as silence, nearest-sample rate change); detect() accepts only a Brain or a registered adapter. Tests in other packages must assert on what their own code passed in, not on stand-in text, and each owner's own tests must not use the stand-in for its own functions. A stand-in steps aside as soon as the real body exists.
- A module first imported while a stand-in fixture is active keeps the stand-in after that test (it bound the name during the test). The effect lasts only while the real function is a stub; import the modules under test at the top of the test file to avoid it.
- resolve('openai/gpt-live-1.2') and the other shipped names construct the adapter, so they raise NotImplementedError until WP6/WP7 land. Tests elsewhere must pass a VoiceModel object (StubModel, later ScriptedVoiceModel). Also: the scripted turn-based row cannot be resolved against a twilio transport (E103: no mulaw 8 kHz to pcm16 24 kHz path), which follows from the table and the conversion paths as written.
- Carried forward from the WP0a conformance review and still true: error(code, **context) accepts message= and fix= to replace the registry text until WP0b fills the registry; the Deps and Memory aliases live in brains/protocol.py and are re-exported by easyv2v.brains; Bridge and RequestBuilder take no patience argument.

## Readings of the contract sections

- 5.3: the comment on Setting.source gives the example "N01 (gpt-live-1.1 only)", while the table's Source cell for that key reads "N01 (1.1 only), P22". The table is stored word for word, and a dash is stored as "".
- 5.8 against section 9: the 5.8 block places the aliases Deps, Memory and Chat in `easyv2v/brains/__init__.py`, but section 9's list for easyv2v.brains omits them. They are now exported lazily in addition to the section 9 names.
- 5.16: `error(code, **context)` has no documented way to carry a message. The frozen files pass `message=` and `fix=`, which replace the registry text. WP0b owns errors.py and must keep this; a foundation test pins it.
- 5.8 against section 4: `BrainTask.render()` is in an L1 file, but task rendering is `prompts/text.render_task`, an L3 module. It is called by name inside the method, so import-linter sees no edge.
- 5.5: the code block shows the eight internal directive kinds with empty bodies, while the prose and test_internal_kinds_trust_is_fixed require fixed retry and trust. The source follows the prose. `retry=0` on ReofferLine and IdleLine, and `lifetime="once"` on StopOrder, are a reading.
- 5.14: the type rule gives plain float for `_ms` and `_at` fields, but four timing fields can be unknown. They are `float | None = None`, and ProviderNotice.code is `str | None`.
- 5.3: cells with no printed grade are stored as design. n/a cells store the nearest row's value with a source starting "n/a: ", and `Resolved.setup()` sends None for them. 'configurable' turn-based cells keep conservative defaults.
- 5.3: E110 is also raised for any thinking level on GPT-Live and for a level name outside minimal, low, medium, high. This reads 5.16's 'thinking level conflicts with the model row' broadly; the spec names only minimal on duplex.
- 5.3 step 5 with `one_format`: when no format fits both directions, the model's first format is used even if another shared format would have a resampler path, so such a transport gets E103. This follows the text.
- 7.4 mentions 8 kHz from Twilio for gemini-live-1, while 5.3 step 5 picks the model's first format (16 kHz) when nothing is shared. 5.3 is followed.
- The Azure row's 'tolerant of missing client_event_id' has no field in Capabilities and is not encoded.
- Bridge settle depends on patience, but the Bridge and RequestBuilder constructors in the spec take no patience. Signatures are left as printed; WP3 and WP4 must decide.
- Section 4 lists langgraph>=1.3, but langchain 1.7.0 needs langgraph>=1.3.2. pyproject.toml follows the spec and the CI floor job pins 1.3.2.

## Notes from the engineers who wrote the foundation

- resolve() and the table need errors.error(), text.did_you_mean and audio.resample.can_convert, which other packages own. I implemented those three, plus EasyV2VError, the 5.16 code registry and LANGUAGE_NAMES. The rest of those files is stubbed for WP0b or WP1.
- resolve() by shipped name ("openai/gpt-live-1.2") raises NotImplementedError until WP6 and WP7 implement the adapter constructors. Until then, tests must pass a VoiceModel object or use register_model.
- EasyV2VError.code holds the full form (EASYV2V_E404). error() accepts the short or full code and takes message= and fix= to override the registry text.
- The bridge's settle time depends on patience, but the Bridge and RequestBuilder constructors in the spec take no patience. Signatures were left as given; WP3 and WP4 must decide.
- Event fields that can be unknown are typed float | None (CallerStopped.last_voiced_at, ReplyTimed.first_word_ms and answer_ms, AnswerTold.answer_ms), although the spec's rule reads as plain float. ProviderNotice.code is str | None.
- Behaviour cells with no printed grade are graded design. n/a cells store the nearest row's value, graded design, with a source starting "n/a: ", and Resolved.setup() sends None for them.
- Turn-based capability cells marked "configurable" keep the conservative defaults (False or none).
- The azure-openai and scripted providers have rows but no adapter that can be built from a name, so voice_model() raises E102 with an explanation.
- The Azure row's "tolerant of missing client_event_id" has no field in Capabilities, so it is not encoded.
- thinking_level on GPT-Live is n/a in the table; setting it raises E110. ack_delay_ms on a row with no range raises E103.
- Section 7.4 speaks of 8 kHz from Twilio, while 5.3 step 5 picks the model's first shared format. I followed 5.3.
- The memory transport's ground truth needs testing/vox.py, but library modules may not import easyv2v.testing. WP1 should inject the decoder; the stub constructor has no parameter for it yet.
- The spec gives no constructor signatures for the Browser, Twilio and Memory transports or for session internals (Core, LinkSupervisor) and the server. I used minimal ones; modules with no spec code block hold only a docstring.
- "L3 components never import each other" is read as between packages; prompts.text and steering.receipts are the shared exceptions.
- easyv2v.testing exports `at` next to the on_* script helpers. `rehearse` is both a submodule and a function, so the package class keeps the function visible after the submodule is imported.
- The numeric thresholds in conveys() (half of the key words, or at least 3 words when there are none) are how I read the prose.
- Section 4 floors cannot be installed together: langchain 1.7.0 requires langgraph>=1.3.2, so langgraph 1.3.0 is unreachable. The CI floor job pins langgraph==1.3.2; pyproject.toml still says >=1.3 as the spec does. Suggest changing the spec to >=1.3.2.
- 5.5: the code block shows AnswerLine, QuestionLine, StatusLine, GreetingLine, ReofferLine, IdleLine, StopOrder and HeardNote with an empty body, while the prose fixes their retry and trust defaults. The source follows the prose. ReofferLine and IdleLine with retry=0, and StopOrder with lifetime 'once', are part 1's reading rather than explicit text.
- 5.3: in the *_via rows `none` is the literal value "none", while elsewhere it means None. The table follows the Literal types.
- 5.3: the text says every P cell names 'a probe', but several cells name two, or one arm of a probe. Treated as valid.
- 2.8: the on_session example uses `app` and `Session` without importing them; read as a continuation of the example before it.
- Section 4 rule 3 bans loop.time everywhere, but testing/loop.py has to call super().time() to define the virtual clock. The rule test exempts exactly super().time().
- Part 1 reported these and they stay open: 7.4 mentions 8 kHz from Twilio for gemini-live-1, while 5.3 step 5 takes the first shared format (5.3 followed); bridge settle needs patience but its constructors take none; the Azure row's tolerance for a missing client_event_id has no field.

## Open points handed to later packages

- test_profile_and_row_combine_by_and cannot test the real AND: no WP0a code combines the two flags, and Resolved does not carry the profile. It proves that profile and row stay independent and that each can switch the feature off. WP3 must test the real sweep and re-offer.
- NOTICE now states that EasyCat belongs to the same copyright holder. I inferred that from the previous NOTICE and the spec's word 'sibling'; the owner should confirm it and say whether a repository URL belongs there.
- Shipped model names (for example "openai/gpt-live-1.2") cannot be resolved until WP6 and WP7 implement the adapter constructors. Until then tests must pass a VoiceModel or use register_model.
- The Expect builders and `Clip.from_wav` call functions that are stubs until WP0b and WP1. Their WP0a tests run on the `simple_text` stand-ins.
- ci.yml has never run on GitHub. Its docs, wheel and frameworks jobs will fail until WP8 and WP9 land.
- I did not review the support kit line by line beyond FakeTransport. It passes mypy --strict and its own tests.
- The smoke uses of the fakes and the per-package mypy stub files were temporary (tests/zz_ready and scratch files, now deleted); their lasting equivalent is tests/foundation/test_readiness.py plus the existing test_support_kit tests, which cover the kit but not one test per package directory.
- The new seams (open_websocket, serve, VoiceApp.model/agent, Session._journal, needs_live_model, the Rule encoding, the contract class names) are readings chosen by the WP0a owner, not text from the spec. docs/design/SPEC.md was not edited; the lead may want to add them to the spec so the conformance test compares them.
- test_spec_contract_blocks_typecheck does not guard the additions that have no spec block (open_websocket, serve); only test_readiness checks that they exist and name their owner.
- End-to-end and CLI tests of WP9, and WP5's rehearse tests against a real Session, cannot pass until the packages they exercise land; the stand-ins only make unit-level tests of one package independent of the others.

## Integration decisions

Taken when the packages were first run together. From here on `SPEC.md` is edited in step with the frozen files:
every change below that touches a contract block is in the specification too.

### Contracts (frozen files)

- `_clock.perf()`: real monotonic seconds, only for timing our own synchronous code. The 5 ms inline rule uses it (stages, oversight).
- `FloorState.voice_heard_at`: when the first voiced frame of the newest unfenced model segment was played; `voice_audible` also covers audio that is only about to play. `FloorTracker.voice_played(segment, now)` fills it, the session calls it at every played onset.
- `FloorState.caller_rev` rises once per non-backchannel transcript fragment (6.1, 6.2), not per utterance.
- `ActionRecord.arguments`: the arguments as admitted, for "Already done by an earlier attempt" (5.10).
- `prompts/text.correction(tag, heard, text)`: the fix of a `correct` where the model is told in the same message what was heard (6.5 step 5). Added to the block of 5.10.
- `BrainTask.addendum`: "" means the built-in voice addendum, None none, any other text replaces it. The bridge fills it from `BridgePolicy.agent_addendum`.
- `BrainInfo.notes`: startup warnings of an agent adapter, each `"W105: <message>"`. An adapter does not print them; the session and `check()` show each once.
- A brain that runs ToolSpecs itself may carry the attribute `tool_specs`; the session and the app take each spec's rule unless `tool_rules=` names the tool. The specs are not declared to the voice model.
- `SessionSetup.vad_prefix_ms`, `vad_sensitivity`, `repair_tool_names`, `language`: filled by `Resolved.setup()` from the resolved row and its new `language=` argument, so `behaviour=` overrides reach the wire.
- `Disconnected.resumable`: False tells the supervisor to forget the resume token. `ResumeToken(None)` still means only "this moment cannot be resumed".
- `conveys()` and `carries()` ignore a possessive ending on both sides; `carries()` skips values without a word and, with none left, asks for at least three words. `words_of()` stays exact.
- `Runtime.submit()` returns True for "accepted": inside a step the op is written after the step's playback effects.
- `brains/_shared.py` is a new private module for what the three framework adapters share (section 4, section 11, import rules).
- Tests: `tests/conftest.py` removes proxy variables as well as provider keys; `StubLink.ack` does nothing on an ended link; `tests/foundation/test_readiness.py` no longer expects stubs.
- `Player.on_transcript()` returns the segment the piece was put in; `DirectorLike` admits a director class (one object per call); warning `W111` for a session language without a phrase table.

### Clarified in the specification when the end-to-end tests first ran

No signature changed. Each is written into the section named.

- 5.4: on BURST and AHEAD rows a held frame leaves at `arrival + hold_ms`, always, so an armed hold is one delay and not many.
- 5.4: an earlier playing of a clip proves nothing about the next playing of the same clip.
- 5.5: on rows without transcript times an utterance that was under way counts only with text that came after the placement, at LOW confidence.
- 6.4: the waiting clip is exempt from rule 2; the fix of a `correct` leaves after the notes; an answer also waits while the caller is talking.
- 6.5: the alarm for untranscribed speech on BURST rows. Speech that waits behind older speech is not untranscribed.
- 6.8: a hand-off after the question has closed is still the reply, while the caller has said nothing new.
- 6.9: the turns of the meantime follow as an ordinary note, under the rules of 6.4.
- 3.1: in a line that was under way when the answer left ("Let me check that. Friday is free."), the answer clock ends at the first words after the answer had left.
- 9: the sample of the demo is the real output.

### Leaves (errors, text, tools, view, socket)

- `stop_phrase`: "wait", "hold on", "hang on", "one second", "one moment", "be quiet", "shut up" are pause words: at most "begins", never "only". "only" already ignores fillers and repeats and needs under five words.
- `reply_to` reads a reply with its question. Endings are ignored, and cancel, delete, remove, stop and end count as one act: "yes, cancel it" is a yes to "Shall I go ahead with cancelling the order?". "Cancel it" alone is unclear there. To a question that named no such act "yes, cancel it" is a no.
- `carries()` compares an amount by its value: 49.9 is "49.90". The question to the caller shows 50.0 as "50".
- `yes_no` fails closed: "okay", "fine", "do it" are a yes only alone; a stop phrase inside a reply is a no; "no problem" is unclear.
- In a language without a phrase table `has_content_word` is true for any word; text without a word is a backchannel.
- `Facts.on_change` always runs on the loop thread; the session calls the private `Facts._attach(loop)` at start.
- `SocketClosed.code`: 1000-4999 a close code, 100-599 the HTTP status of a refused upgrade, None never opened or unwritable. `open_websocket` raises only `SocketClosed`.
- `WireEngine`: `send_audio` never drops the frame it was just given, and only later `send_audio` calls push out queued audio. The GPT-Live close relies on both.
- `@tool` accepts a parameter without a JSON form and says so in the schema; `tool_spec()` raises E103 for it. `end_call` ends the call itself and keeps `effect="write"`.
- `error()` appends plain context values to the message; never pass a secret as context.

### Audio, playback, transports

- `PlaybackLedger` keeps the constructor of 5.4; the player sets the sample rate through the private `_count_at(rate)`. `PlaybackLedger.fates()`, `Caller.hangs_up()`, `MemoryTransport(decoder=, faults=, network_ms=)`, `BrowserTransport(socket)` and `TwilioTransport(socket, stream_id, *, caller_id=None)` are part of the surface. The socket transports do not touch the socket in their constructors.
- `PlayedText` confidence is MEDIUM when both the anchor and caller silence are missing; LOW only for the listed reasons and for text on rows without times or ids that may belong to the fenced sentence before it.
- `MemoryTransport.gone()`, `BrowserTransport.gone()` and `TwilioTransport.gone()` are public. The socket is read from the first call of `gone()` or `open()`; caller audio older than 1 s is dropped at `open()`.
- Twilio's placeholders for a withheld or unknown number ("Anonymous", "+266696687" and others) give `caller_id=None`, so such a call gets a conversation of its own.
- `player.cut()` and `close()` also end a playing clip; after `clip_done` the EXCLUSIVE claim stays until released or expired. The hold counts from when a frame is due to play. `play_clip` raises E404 or E103 before anything is stopped.
- An OFFSET edge comes only from `on_audio` and `on_generation_ended`; when frames just stop, `producing` turns false after 250 ms. The session ends the player's open generation when the link is lost, and passes caller transcripts to the player.
- `serve()` raises E204 for a non-loopback host without `token=`, and in Twilio mode on every host without `auth_token=` or `token=`. Without a token the browser mode answers 403 on `/` and `/ws` when the `Host` header does not name this computer. `Caller.quiet(for_s=)` is caller silence; `says()` without `over=True` first waits for 300 ms without the voice.

### Steering, prompts, oversight

- `derive()` reads exact plus WRITTEN as PLAYING (the diagram of 5.5). A REFUSED plan gives a receipt that is settled at once and emits no directive events.
- Delivery rule 2 (speech owed) also holds a GUIDE or STAGE at its cap; only a guaranteed SAY at its cap passes. A keyed replacement keeps the queue place of the item it replaces and its own cap.
- With a VAD, words within `transcript_tail_s` of a committed utterance do not reopen the turn.
- `Profile.hold == "always"` holds with no hold monitor. Monitor directives carry no `based_on`. `truth()` uses the sentences of 3.6.
- `store.state_card()` returns the card without `[app {tag} state] `; `lower()` or the link adds it.
- `lower()` sets `AnswerWork.is_error` from the truth-table prefix; `AnswerLine` has no such field.
- gemini-live-1 keeps `replace_tools` supported because tools travel inside `ReplaceInstructions`; a standalone `ReplaceTools` is E402 there (7.4). The planner does not emit it on a row that replaces instructions.
- A stage refusal already ends in "It has NOT run."; `denied()` adds no second closing sentence (5.7).
- `Steering.issue` lets a directive with a `work_id` pass while closed; `FloorTracker.work_answered()` ends an owed acknowledgement when the session itself answers that hand-off.
- Surface beyond the class listings: `ReceiptBook.waiting_for / in_force / on_withdraw / on_change`, `Verifier.allows`, `DirectiveStore.holds()`, `StageMachine.view_now / on_problem / off_loop`, `Steering.closed`, `Oversight.blocked_by / passed() / hold_stages`, the private `Receipt._observe`.

### Bridge and agents

- A by-ear answer (a batch, or a voice-tool result, which have no receipt) is HEARD only after a played onset later than the last quiet moment after it was sent (`voice_heard_at`).
- A failed or unknown write is not run again for the same arguments in the same task. At the 3 s cap of the commit guard a plain write proceeds and an irreversible tool is denied. `after_heard` clips lock `any_stage` tools too. A tool with `ends_call` ends the call after success.
- A question with `timeout_s == 20.0` uses `BridgePolicy.question_timeout_s`. `revise()` on an ended task reopens it as SETTLING.
- On function-call rows, after LOST, or on a new link, the re-offer sends the fenced answer again; `ReofferLine` is used only on delegation rows on the same link. Receipts travel as `AnswerWork(form="receipt")` with the JSON of `receipt_object()`.
- Two equal calls of one step: the newer one runs, and `run()` of the older raises `ToolRefused` ("made twice"). A provider request that equals an earlier one follows that task, and shares its keys, only when its answer was not heard.
- Overlapping voice-tool calls share one task. A second hand-off with no new words while an answer is held is closed with the "revised" sentence and the answer leaves on the older id. Each id is closed exactly once.
- A claim with no completed write behind it is unbacked, also in the agent's own answer (5.1).
- The default status label is `running <tool>`. `ScriptedBrain` goes on after a refused `Call`.
- `ToolControl.ABORT`: admission is one step without waiting. A synchronous gate or confirm function decides inline, also in an asynchronous node or a ToolNode (the private `Gateway._admit_now`); whatever still waits, an approver included, is refused with a `ToolDenied` event (rule `timeout`) and ends the run.
- E107 for a `confirm=` template: parameter names are checked only when the top level of the tool's schema lists them all (it has `properties`, and no `$ref`, `allOf`, `anyOf`, `oneOf`, `patternProperties` or open `additionalProperties`). The template syntax is always checked.
- LangGraph: every run carries the metadata key `easyv2v_run`, which a checkpointer stores with each checkpoint. A cancelled run is rolled back by it, also in subgraphs with a memory of their own. A checkpointer without async methods is E104.
- `allow_ungated=` names are left out of `BrainInfo.ungated`. `question=` of `LangGraph()` may return a `Question`. `stateless()` uses the private `_windowed(turns)` of a built brain.
- Surface beyond the class listings: `Gateway.ask(task_id, revision, question, *, tool=None, arguments=None)`, `Approvals.on_asking`, `TaskLedger.set_request`, the mutable `revision` of `for_task()`, the attributes `Bridge.patience / language`, `Results.language`, `RequestBuilder.stages / language`.

### Session and journal

- Wire records are written only with `EASYV2V_WIRE=1`; `rehearse()` and the demo set it.
- The session keeps `Session._journal`, `_hooks` and the overridable `_parts()`; it sets `journal.clock` and `journal.fences`, gives the uplink `deaf=`, and calls `Results.on_floor` and `gateway.on_floor` after every input. `LinkSupervisor` has `fenced_ms`; `Core` uses it directly.
- Journal names beyond the first list of 5.15 (`setup`, `usage`, `wire_out`, `wire_in`, `unsent`, `stale_conn`, `late_words`, `answered_by_voice`, `status_reoffered`, `handler_failed`, `internal`) are now listed there.
- `assistant_started` is journaled when the first voiced frame is played. `hold_changed` milliseconds are increments.
- A greeting counts as observed when anything is said in its window; its word count follows a short greeting.
- On a later connection, rows with an app role get the state card and "Do not greet. Say nothing until the caller speaks or a result arrives." as the last seed message (6.9, 7.3); other rows keep them in the instructions. `report_from()` applies `answer_told` records. The session language goes into every setup. Startup clips are checked against the transport's formats.
- The final report and the end of the journal are done in four threads of their own, so blocked synchronous tools cannot keep a finished call open.
- An op for a link that is closing is dropped and journaled `unsent`.

### Models and probes

- Duplex row: an `AnswerWorkBatch` is one `function_result` per answer (7.5), an exception to rule 4 of 5.2.
- Bidi: a standalone `ReplaceTools` and a `CallerTurn` are E402 (7.4). After `goAway` a close with 1000, 1001 or 1008 is expired/now. The start timeout is 10 s on both Gemini wires.
- Live Interactions: 1007 after `created` is transient/now with `resumable=False`. The language sent with a voice follows the session (`en-US` for English or none).
- GPT-Live: an error before `session.started` is E302, except a non-fatal `server_error` (E301); `session.closed` before the start is E304 for content, E301 for a lost or expired connection. An ack without `client_event_id` settles the oldest waiting op of its channel.
- A redirect of the provider socket is not followed: HTTP 3xx on the upgrade is E302. A key that no header can carry is E201, without its value. The websockets library logs to `easyv2v.websockets.client` and `.server`, fixed at INFO.
- `OpRejected(..., "work_withdrawn")` names the answer inside a batch, or the op itself for a single answer.
- A probe module exports the tuple `PROBES`. `ProbeContext.session()` returns a session that is not started and passes every option to `Session`; `caller_audio()` is pcm16 at 24 kHz.

### Test kit and app

- `rehearse()` uses the transport of its own `Caller`; without a journal path of the app it writes the journal to a temporary directory that is removed when the rehearsal ends.
- `acts=` takes `unprompted_via`, `untrusted_unprompted_via`, `correction_via`, `greeting_via`, `stage_via`, `rule_cuts_speech`. `yield_ms` applies in full only with the quirk `yields_slowly`. `obedience=0.0` still speaks the answer to its own hand-off.
- The `assert_every_*` functions pass when there was nothing to check; `assert_receipt` and `assert_tool_ran` compare exact counts. `run_scenario` rates are `missed_handoffs`, `unheard_answers`, `false_claims`, `forced_sends`.
- `VoiceApp()` itself raises only E101, E102, E106, E111 and E112; everything else is raised by `session()`, `run()` and `serve()` and listed by `check()`. With several blocking problems `run()` and `serve()` raise the first and carry the others as notes. `VoiceApp._options` holds the options as given.
- `cli/demo.py` and `cli/replay.py` each define `run(args) -> Output`.

## Known limits

What v0.1 does not do, or does only roughly. None of these makes a receipt, a told state or a report claim more than
the evidence, with one exception: `conveys` does not notice a negation ("was not approved" for "was approved"), nor values that
change places ("March 10 at 5" for "March 5 at 10"). Give `expect=` where that matters.

### Not verified against the real thing

- No adapter and no probe has run against a provider. Wire details of the three providers come from their references and from hand-written fake servers.
- Local audio, the echo canceller, Twilio, the browser page and the `soxr` resampler were never run on real systems.
- Probe output: openai:G uses 8 sessions of 5 notes, openai:B tries one slot on a quiet line, openai:C replays missed turns offline, cost figures are flat estimates, and `--max-usd` compares the estimate, not the spend. `--write` skips verdicts that are not plain values.
- Whether Live Interactions accepts a bare two-letter language code is unknown. Bidi usage numbers are passed on as they come.

### Language and text

- Phrase tables (stop words, yes/no, promises, claims, farewells) exist for English only. In another language the phrase checks are off, every spoken confirmation counts as a no (W111), and `conveys` uses numbers and names. Number words are not known there: a line whose number was not heard as digits ends `inconclusive`, not `failed`, and is not repeated.
- The token estimate is conservative by design but unproven against a tokenizer. Instruction and seed token limits are not checked before connecting; an oversize prompt is refused by the provider (E302).
- `conveys` compares numbers in one spelling each. It knows "15:00" and "three pm", "09:30" and "nine thirty", "two oh four", "twenty twenty-six", "four point two five" and "BA 117", but not "half past four", "twelve fifty" for $12.50, a code with spelled-out letters ("A B 1 2 3 4"), an ISO date read aloud, or "a day" for "1 day", and not a name that is written in one word and spoken in two. The line is then said once more.
- A yes with a word that easyv2v does not know is asked again and then denied: "yes, half past three", or "yes, March 5th" to a question that shows 2026-03-05. A yes that picks one of two values of the question counts as a yes: "yes, Monday" to "Shall I move it from Monday to Friday?". So does "yeah, right", and "yes, order it" to "Shall I cancel order 7?".
- Thai is not split into words, so word matching is weak there.

### Tools and agents

- When a framework pauses for an approval, a `gate` on that tool that allows it answers in place of the caller: a `confirm=` on the same rule is then not asked. A tool that easyv2v itself calls asks both.
- A `confirm=` template for a tool inside a framework agent is checked only in the call: a wrong parameter name denies the call.
- An adapter of your own that uses `admit()` and `finished()` without `run()` gets no protection against two equal calls in one step: both are allowed.
- An agent whose framework can only be stopped (LangGraph and LangChain graphs under the tripwire) cannot wait: a write within 700 ms of caller speech, an asynchronous gate, a spoken confirmation or an approver that waits is refused, and the refusal ends the run. Inside such a tool there is no `ToolCall`, so no idempotency key.
- Approvals by keypad and approvals on an open speaker (`echo="open"`) are not supported.
- A synchronous tool, gate, guard or check that was cancelled or timed out keeps running in its thread; its result is dropped.
- The argument check ignores JSON Schema keywords such as `pattern` and `format`.
- Provider tools given to LangChain as plain dicts, tools bound to the model and tools of nested agents are not reported as ungated. `LangGraph()` has no `output=`: a state without `messages` is answered with its JSON. LangChain logs each tripwire refusal at WARNING.
- Two calls at the same time with one `conversation_id` are not kept apart: with a LangGraph checkpointer, a request of one call fails while a tool of the other is still running.
- A LangGraph handoff tool (`Command(goto=...)`) hands over once per request unless it has `ToolRule(repeatable=True)`. Without `EasyV2VGate` a repeat ends the run with the stored text of the first call.
- `end_call` needs `behaviour={"allow_writes": True}` on a row that does not allow writes.

### Timing and evidence

- Whether caller words came after a hand-off is decided by arrival time; provider transcript times are not used for it.
- On the duplex row late text of a fenced sentence can be credited to the next one: one word at LOW confidence in about 1 of 3,000 stress calls. A stale progress report can under-claim heard text by up to 100 ms. When frames are lost inside a segment the count of heard words holds but the words may differ.
- On rows without transcript times (both Gemini models), text is placed by its arrival. Late words of a speech that was silenced before any of its text had come can be credited to the next speech. When the text lags by more than the pause between two speeches, words that were heard can be reported as unheard.
- `MonitorTripped.escaped_ms` of an asynchronous monitor covers only the newest piece of text, so it can be too low. What the caller heard is in the report.
- `DeadAir.seconds` starts when our voice detection noticed the silence. The report uses the exact edges, so the two can differ by about 0.3 s.
- `AudioGap` is reserved and never emitted.
- `scripted/turn-based` does not keep two requests to speak apart: a `tell` in the same moment as the greeting may count as sent twice, although the caller hears it once.
- `EnergyVad` can report a false offset for quiet speech without dips.
- A note or an untrusted guide issued on a quiet GPT-Live line waits for the next activity. On Bidi with `stage_via="none"` new tools reach the model with the next instruction update.
- On the duplex row, caller speech shorter than 1.2 s that was lost with a connection and never got a transcript is not known to need a reply. A connection lost within 250 ms after a complete reply looks like a reply that was cut off: the caller may hear it again.
- `CallerTurn` (manual turns) is never requested.
- After a close with 1007 the last written message is blamed and not sent again; an older message may have been at fault.
- `Turn.started_at` is loop time while `Event.at` is session time.
- "Explained" silence accepts any line heard since the caller's last words while a task is open. `recovery_missed` is a keyword heuristic and misses paraphrases. A reply that is never matched to a caller turn is not counted as missing in the first-word figure.
- After `generationComplete` a monitor on Bidi sees late text only at `turnComplete`, `interrupted` or a tool call.

### Operations

- An unauthenticated socket can hold a call slot for up to 10 s. Per-call bookkeeping is not trimmed during a call, and the conversation view is built again for each piece of transcript, so its cost grows with the length of the call.
- With a provider that accepts connections and never answers, a caller who stays on the line hears nothing for up to about 80 s (six attempts of 12 s and the waits between them) before E303.
- `check()` and `easyv2v doctor` validate against the local transport only; option errors of `serve()` appear after the banner.
- The live console prints a silence when it ends and has no "holding the answer" line.
- `rehearse()` sets the running loop through a private asyncio function; nested rehearsals are unsupported. `vox.decode` joins a repeated word across two utterances unless the encoder alternates.
- The fake servers treat a `silence` trigger like `at`, and their transcript timing is more exact than a provider's. Some checkers of the random interleavings test have no self-test.
