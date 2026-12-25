# Addendum to the v0.1 specification: readings fixed by the foundation package

The foundation package (WP0a) was built and reviewed against `SPEC.md`. Where the specification was silent,
ambiguous or inconsistent, the reading below was chosen and is now embodied in the tree. Every engineer codes
against these readings. `SPEC.md` itself is unchanged.

## Seams and conventions added for the parallel packages

- Rule data encoding is not in the spec (8.4 gives only the builders). The tree pins it in comments in testing/script.py and WP5, WP6 and WP7 must all use it: says -> Reaction('say', text, after_ms, {'transcript': transcript}); hands_off -> Reaction('hand_off', ack or '', after_ms); promises -> Reaction('promise', text); calls -> Reaction('call', tool, 0, arguments); obeys -> Reaction('obey', '', after_ms); ignores -> Reaction('ignore'); reads_aloud -> Reaction('read_aloud'); claims -> Reaction('claim', text); keeps_talking -> Reaction('keep_talking', '', ms, {'pause_ms': pause_ms}); always -> repeat=True; on_start/on_caller/on_note/on_guide/on_tell/on_answer/on_stop_order/on_silence/at -> Trigger kinds 'start', 'caller', 'note', 'guide', 'tell', 'answer', 'stop_order', 'silence', 'at' with contains/seconds in the fields of the same name. Rule.__init__ is now implemented in the skeleton (data only); WP5 should keep it as is.
- Deviation: models/socket.py has a function the spec's code block does not show, open_websocket(url, headers) -> JsonSocket, owned by WP0b. The spec says only that the default Connector 'opens a real websocket'. WP6/WP7 write `connector or open_websocket`. Reading for failures: a closed or failed socket surfaces as SocketClosed(code, reason) / WireEngine.closed; adapters map close codes to Disconnected themselves (7.3/7.4).
- Deviation: transports/server.py has a signature the spec does not give (section 4 lists only its purpose): serve(mode, on_call, *, host, port, token, max_calls, **transport_options), owned by WP1, called by WP9's VoiceApp.serve for 'browser' and 'twilio' with on_call = a function that builds app.session(transport) and runs it. It serves until cancelled, builds one transport per accepted call, raises E204 for a non-loopback host without a token, and refuses calls beyond max_calls.
- rehearse(app, like=, agent=) has no specified way to replace an app's model and agent: VoiceApp.session(transport, **overrides) cannot override either. Reading implemented: VoiceApp stores `model` and `agent` as plain attributes that session() reads on every call (WP9 must keep them and must not copy them elsewhere at construction); rehearse (WP5) makes copy.copy(app), replaces both attributes, and calls app.session(MemoryTransport(), profile=...).
- E116 needs to know whether an agent uses a live model, and BrainInfo has no such field. Reading implemented (comment in brains/protocol.py): a framework adapter (WP8) sets a plain attribute needs_live_model = True on the Brain object unless it recognises the framework's key-free test model; WP5 reads getattr(adapt_agent(app.agent), 'needs_live_model', False). PlainBrain and ScriptedBrain do not set it. BrainInfo is unchanged.
- The spec does not say how the test kit reaches the journal of a live session when journal=False (asserts use the played_words record). Reading implemented: Session keeps its Journal as self._journal (WP4); WP5 reads records() from it and otherwise falls back to journal_path with read_journal().
- Contract suites: the spec names the three files but not the class names. Convention now in tests/contract/base.py: model_contract.py defines VoiceModelContract(base.VoiceModelContract) (WP5), transport_contract.py defines TransportContract(base.TransportContract) (WP1), brain_contract.py defines BrainContract(base.BrainContract) (WP3). Subjects in WP1/WP3/WP5/WP6/WP7/WP8 write `contract = pytest.importorskip('tests.contract.model_contract')` and derive from contract.<Name>; their subject classes are skipped until the suite's owner has written it. No placeholder suite files were created.
- Stand-ins are deliberately not the spec's behaviour. Wrapper stand-ins return '<name> ' plus their arguments, not the texts of 5.10; plan() returns one plausible plan per directive kind regardless of the row; lower() emits one bare op per batch; the audio stand-ins handle PCM16 only (G.711 only as silence, nearest-sample rate change); detect() accepts only a Brain or a registered adapter. Tests in other packages must assert on what their own code passed in, not on stand-in text, and each owner's own tests must not use the stand-in for its own functions. A stand-in steps aside as soon as the real body exists.
- A module first imported while a stand-in fixture is active keeps the stand-in after that test (it bound the name during the test). The effect lasts only while the real function is a stub; import the modules under test at the top of the test file to avoid it.
- resolve('openai/gpt-live-1.2') and the other shipped names construct the adapter, so they raise NotImplementedError until WP6/WP7 land. Tests elsewhere must pass a VoiceModel object (StubModel, later ScriptedVoiceModel). Also: the scripted turn-based row cannot be resolved against a twilio transport (E103: no mulaw 8 kHz to pcm16 24 kHz path), which follows from the table and the conversion paths as written.
- Carried forward from the WP0a conformance review and still true: error(code, **context) accepts message= and fix= to replace the registry text until WP0b fills the registry; the Deps and Memory aliases live in brains/protocol.py and are re-exported by easyv2v.brains; testing/vox.py is over its section-4 size budget; Bridge and RequestBuilder take no patience argument.

## Readings of the contract sections

- 5.3: the comment on Setting.source gives the example "N01 (gpt-live-1.1 only)", while the table's Source cell for that key reads "N01 (1.1 only), P22". The table is stored word for word, and a dash is stored as "".
- 5.8 against section 9: the 5.8 block places the aliases Deps, Memory and Chat in `easyv2v/brains/__init__.py`, but section 9's list for easyv2v.brains omits them. They are now exported lazily in addition to the section 9 names.
- 5.16: `error(code, **context)` has no documented way to carry a message. The frozen files pass `message=` and `fix=`, which replace the registry text. WP0b owns errors.py and must keep this; a foundation test pins it.
- 5.8 against section 4: `BrainTask.render()` is in an L1 file, but task rendering is `prompts/text.render_task`, an L3 module. It is called by name inside the method, so import-linter sees no edge.
- Section 4: the 60-line budget for testing/vox.py cannot be met with what 8.3 requires. The owner should raise the budget or accept the overage.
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

- testing/vox.py is 125 lines against a budget of 60 (ceiling 75), so WP0a misses the per-file size gate on this one file. A readable rewrite lands near 90 lines, so I left the tested codec alone.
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
