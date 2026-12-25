# Architecture

**How is it built, and what always holds?**

```text
 caller <--> transport <--> player and gate <--> link <--> voice model
                                  |
                          synchronous core <--> bridge and tool gateway <--> your agent
                                  |
                              journal --> report, replay
```

The audio passes through your process. This costs time on every turn, and it is what makes the rest possible: we know which sample was
played, and can stop the next one.

## One synchronous core

All state of a call changes in one place, on one thread, one input at a time. Audio, transcripts, timers, agent results and your
`steer` calls are all inputs. There is no `await` between a check and its effect, so a check that passed cannot become false before it
is used. Within a step, the sound changes first, then messages go to the model, then events are published.

Waiting happens in separate tasks: the socket, the agent run, directors, slow checks, your event handlers. They change nothing
themselves; they post their result as a new input. A failure in one of them cannot end the call.

## Fences

Work that started under old circumstances comes back late. Each kind carries a number that is compared at the moment of effect:

| Number | Goes up when | Rejects |
|---|---|---|
| connection | the provider connection is replaced | messages of the old one |
| segment | speech is cut | audio and transcript of the cut sentence |
| stage revision | the stage changes | tools and directives of the old stage |
| caller revision | the caller says something new | a director's line about what was said before |
| task revision | the request changes or is stopped | writes and answers of the outdated run |

## What always holds

These are the rules that the engine is built to keep. Unit tests check them, and so does a test that shuffles the events of thousands of
generated calls. **That test does not pass yet with all real parts connected**: around a replaced connection it has found answers that
counted as heard with too little proof.


- A tool that the current stage does not allow does not run.
- A write under an outdated request does not start. A write that has started runs to its end once, whatever happens to its agent run.
- The same write does not run twice in one task, unless you marked it repeatable.
- "Heard", "observed" and "enforced" need audio that was played or an act of our own code. An acknowledgement never sets them.
- A question is approved only by words that began after the whole question was played.
- After a cut, nothing of the cut sentence reaches the caller's queue.
- With no hold armed and nothing silenced, steering adds no delay to the audio.
- Talking over the voice never changes a task.
- Text from an agent or a tool never travels as an instruction to the voice.
- Each answer is offered at most twice.

They hold for tools that run through the gate, and for a transport that reports truthfully. Wire formats come from the providers'
references and have not been tried on a live connection.

## Where to look

| Path in `src/easyv2v/` | Holds |
|---|---|
| `app.py`, `session/` | the public surface, and the core |
| `steering/` | directives, plans, delivery, receipts, stages |
| `bridge/`, `brains/` | tasks, tool gate, questions to the caller; one adapter per agent framework |
| `playback/`, `transports/` | what the caller hears; microphone, browser, Twilio |
| `models/` | one adapter per provider, and `table.py`: every assumption about a model, with its grade |
| `oversight.py`, `journal/`, `testing/` | directors and monitors; records and reports; the scripted voice |

Each call is recorded in `.easyv2v/sessions/<id>.jsonl`: transcripts, tool arguments, directives and timings, but no audio and no
keys. **It holds what callers said**, so treat it as personal data. `EASYV2V_JOURNAL=off` or `journal=False` turns it off.
`easyv2v replay FILE` reads it.

The full design is in [design/SPEC.md](design/SPEC.md), and what changed since in [design/ADDENDUM.md](design/ADDENDUM.md).
