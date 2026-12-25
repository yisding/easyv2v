# Contributor guide

easyv2v puts a speech-to-speech model in front of your own text agent and keeps the conversation steerable.
`docs/design/SPEC.md` is the single source of truth. Where the code and the specification disagree, one of them is a
bug: say which, do not work around it.

## Layout

| Path | Holds |
|---|---|
| `src/easyv2v/` | the package; every file and its purpose is listed in section 4 of the specification |
| `src/easyv2v/testing/` | the test kit that ships in the wheel |
| `tests/support/` | the support kit: fakes of what a component is given, and builders for data |
| `tests/fakes/` | the in-memory socket pair, and the fake provider servers |
| `tests/contract/` | shared suites that every model, transport and agent adapter must pass |
| `tests/foundation/`, `tests/test_rules.py` | the contracts and the model table against the specification; the import rules |
| `tests/<package>/` | the tests of one work package |
| `tests/e2e/` | whole calls: the real session and its real parts, with a scripted voice or a fake provider server; the random-order test (`EASYV2V_SEEDS`, 2,000 by default); the demo from a built wheel |
| `tests/cli/`, `tests/docs/` | the app and the commands; the README, every example with `--scripted`, and the generated documents |
| `examples/` | one runnable file per topic; without a key with `--scripted`. Two recipes are type-checked only |
| `probes/` | live probes; they need provider keys and never run in CI |

## Run the gates

```bash
uv sync
uv run ruff check
uv run mypy --strict src probes tests/support tests/contract tests/fakes
uv run lint-imports
uv run pytest
```

Run one package's tests with `uv run pytest tests/steering`, and Python 3.11 with `uv run --python 3.11 --isolated pytest`.
`README.md` (the demo), `llms.txt`, `docs/latency.md`, `docs/models.md` and `docs/reference/` hold generated text: after a change of the
demo, the model table, the errors or the events, run `uv run easyv2v docs --write .`.
When several people share one checkout, give mypy its own `--cache-dir=.mypy_cache/<name>` and pytest
`-p no:cacheprovider`. `ruff format` is not a gate, and short fields may share a line.

## Import rules

A module imports, at run time, only from lower layers. A name used only in an annotation goes under `TYPE_CHECKING`.

| Layer | Modules |
|---|---|
| L0 leaves | `errors`, `types`, `text`, `_clock`, `_lazy`, `audio/*` |
| L1 contracts, in this order | `models/protocol`, `models/capabilities`, `transports/protocol`, `profiles`, `steering/directives`, `tools`, `view`, `brains/protocol`, `events`, `session/ports` |
| L2 tables and engines | `models/table`, `models/socket` |
| L3 components | `playback/*`, `steering/*`, `prompts/*`, `oversight`, `bridge/*`, `journal/*`: never each other, except `prompts/text` and the value types of `steering/receipts` |
| L3 adapters | the model, transport and agent adapters: L0-L2 and their own package; imported only lazily, by name |
| L4 session | the rest of `session/*`: the only place that builds L3 components |
| L5 surface | `app`, `cli/*`, `testing/*` |

1. Only `cli/demo.py` imports `easyv2v.testing`.
2. Only `models/table.py` compares against a provider, model or surface name. Elsewhere, read a field of the row.
3. Only `_clock.py` reads a clock.
4. `steering/{planner,floor,delivery}`, `bridge/ledger`, `playback/{gate,ledger}`, `prompts/*` and `*_wire` do not import
   `asyncio`.

`.importlinter` and `tests/test_rules.py` check all of this.

## Who may change what

Every path has one owner, listed in section 11 of the specification.

- **Frozen files** hold data and signatures that every package depends on: `_clock.py`, `_lazy.py`, `types.py`, `events.py`,
  `profiles.py`, `audio/formats.py`, `models/{protocol,capabilities,table}.py`, `transports/protocol.py`,
  `steering/directives.py`, `brains/protocol.py`, `session/ports.py`, `testing/{loop,vox}.py`, `probes/api.py`, every
  package `__init__.py`, `tests/conftest.py`, `tests/support/*`, `tests/contract/base.py`, `tests/foundation/*`,
  `tests/test_rules.py` and the tooling files. Only the owner of WP0a changes them. Need a change? Ask for it and say why.
- **Every other source file** belongs to the package that fills it in. Add private names freely. Do not change a public
  signature, a constructor, a dataclass field or an enum member that the specification shows:
  `test_spec_contract_blocks_typecheck` compares them.
- A new empirical value about a voice model goes into `models/table.py` with its grade and the probe that would settle it.

## Writing tests

- No test uses the network or a provider key. `tests/conftest.py` blocks both; sockets on this machine work.
- Mark an async test `@pytest.mark.virtual_time` and its clock jumps to the next timer. Never sleep in real time.
- Test a component against `tests.support`, not against another package's implementation:

```python
from easyv2v.models.protocol import AppendFact
from tests.support import FakePlayer, FakeRuntime, make_floor, make_row

runtime = FakeRuntime()
player = FakePlayer(log=runtime.log)       # one order across playback, wire and events
runtime.arm("cap", 5.0)
runtime.advance(5.0)                       # posts TimerFired, as the session would
runtime.submit(AppendFact("op_1", "x"))
assert runtime.ops == [AppendFact("op_1", "x")]
```

- Another package's function may still be a stub that raises `NotImplementedError`. These fixtures fill such stubs for
  one test, each with a plain stand-in from `tests/support`, and step aside as soon as the real function exists:

  | Fixture | Fills |
  |---|---|
  | `simple_text` | `easyv2v.text`: every helper, with small English word lists |
  | `simple_calls` | `easyv2v.view`: `current_call`, `bind_call`, `unbind_call`, `Facts`, the methods of `ConversationView` |
  | `simple_audio` | `easyv2v.audio`: `rms`, `silence`, gain, `Resampler` and `EnergyVad`, PCM16 only |
  | `simple_wrappers` | `easyv2v.prompts`: every wrapper returns `<name> ` and its arguments; `compose`, `tool_decls` |
  | `simple_planner` | `plan()` and `lower()`: a plausible plan per kind, one bare op per batch |
  | `simple_agents` | `adapt_agent()` takes a `Brain` or a registered adapter |
  | `simple_tools` | `@tool`, `tool_spec()`, `ToolSpec.decl()` |
  | `stand_ins` | all of the above |

  Assert on what your own code passed in, not on a stand-in's exact text: the text changes when the real function lands.
- `double(Class, log)` gives a recording object of any component class, and `make_parts(runtime)` a `Parts` made of
  them, with a `FakePlayer` whose `ledger` is a `FakeLedger`. `calls_to(fake, "method")` lists the calls;
  `script(fake, method=answer)` sets an answer.
- A shared suite in `tests/contract/` is a class with the name of its base class in `base.py`. A subject written before
  its suite imports it with `pytest.importorskip("tests.contract.model_contract")`, so its class is skipped until the
  suite exists (see the docstring of `tests/contract/base.py`).
- Until the adapters exist, a test passes a model object (`StubModel`, later `ScriptedVoiceModel`), not a model name:
  `resolve("openai/gpt-live-1.2")` constructs the adapter.
- The sound of a test is `easyv2v.testing.vox`: speech whose words can be decoded from the samples that were played.
- `receipt.proven` is the only sign of success. `acked` and `delivered` are not.

## Style

Comments and docstrings are plain, short and factual. No personal names, email addresses or tool credits in files. New
dependencies go into an extra; the core depends on `websockets` alone.
