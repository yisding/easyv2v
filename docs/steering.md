# Steering

**How do I steer a voice while it talks, and how do I know that it worked?**

Six verbs on `session.steer`. Each returns a **receipt** at once: the live record of what happened to that one directive.

| Verb | Use it for | Certain? |
|---|---|---|
| `note(text)` | a fact, normally not spoken | requested |
| `guide(text)` | how to behave from now on | requested |
| `tell(text)` | something to say, in the model's own words | requested, then checked against what the caller heard |
| `say(clip)` | exact words, as your own recording | enforced: our player plays it |
| `silence()` | stop what the caller hears | enforced |
| `correct(text)` | stop, then put it right | the stop is enforced, the correction is requested |

```python
# steer.py
from easyv2v import ReceiptState, Session, VoiceApp, mentions

app = VoiceApp("You are the receptionist for Bright Dental.")


@app.on_session
async def each_call(session: Session) -> None:
    session.steer.note("The caller is a premium member.", key="tier")
    session.steer.guide("Speak more slowly.", key="pace", lifetime="session")
    receipt = await session.steer.tell("The three o'clock slot just opened.", expect=mentions("three"))
    if receipt.proven:
        print("the caller heard it", receipt.timing.steer_latency_ms, "ms after we asked")
    elif receipt.state is ReceiptState.FAILED:
        print("not said:", receipt.why)
    else:
        print(receipt.state, receipt.why)
```

Inside a tool, use `current_call().steer`. A verb never blocks, and may be called from any handler, tool or thread. Steering text
never limits what tools may do. That is the job of [stages](stages.md) and [tool rules](agents.md#who-approves-a-tool).

## Read the receipt

`receipt.proven` is the only property that means success. There is no `ok`.

| | States | Meaning |
|---|---|---|
| **proven** | `enforced`, `observed` | our code or player did it; or words that match the check were heard |
| **unknown** (`receipt.unknown`) | `delivered`, `inconclusive`, `lost` | handed over, and nobody can say more |
| **did not work** | `failed`, `cut_off` | nothing like it was heard; or it was cut before the caller heard it |
| **never took effect** | `superseded`, `expired`, `cancelled`, `refused` | replaced, too late, withdrawn, or impossible here |
| in progress | `held`, `sent`, `acked`, `playing` | not over yet |

- `acked` means that the provider accepted the text. It does not mean that the voice read it or followed it.
- `await receipt` waits for the final state and never raises. `receipt.raise_if_failed()` raises E409 unless it is proven.
- `receipt.why` is one plain sentence. `receipt.plan` tells, before anything happens, how strong the mechanism is and what it costs.
- `observed` proves that matching words were transcribed and played. It does not prove that the directive caused them.

A `note` or `guide` without `expect=` can end only as `delivered`: nobody looked. Give `expect=` to have it checked:
`mentions("three")`, `matches(r"\bthree\b")`, `judged("polite", fn)`, or `never(mentions("refund"))`, which can be broken but never
proven. `tell` has a check of its own: at least half of the key words of the text must be heard in one utterance. A good paraphrase can
miss it, and then the line is offered a second time.

## When it leaves

With `when="soon"`, the default, the **delivery engine** waits for a moment that suits the verb and the model:

- A note waits while the caller's turn is undecided. In one project, a note at that instant made an earlier GPT-Live model forget
  its hand-offs. On a quiet GPT-Live line it goes along with the next message, because the voice may read it aloud. **That may be
  never.** If the next reply depends on the fact, use `tell`, `briefing=` or an agent, which has every fact at once.
- A guide waits until nobody talks. After 8 s it is sent anyway, and the receipt says `forced`. This may cut the sentence.
- A tell waits until nobody talks, and expires after 15 s: late speech is usually wrong speech.
- A clip waits at most 15 s, and then takes the floor.
- Right after a hand-off nothing unrelated is sent for up to 3 s on GPT-Live, so that "let me check" survives.

`max_wait_s=` shortens the wait. `when="now"` does not wait and may cut the voice off. `silence` and `correct` always act now. The
exact moments for each model are in [models.md](models.md#every-verb-on-every-model).

## Options that the verbs share

| Option | Does |
|---|---|
| `key="pace"` | a newer directive of the same verb and key replaces the older one |
| `lifetime="once" \| "stage" \| "session"` | for `note` and `guide`: how long it is stated again after a reconnect. A guide lasts for the stage by default |
| `retry=1` | send it again after `failed` or `cut_off`. `tell` does this once by default |
| `otherwise=Say(clip)` | what to issue when the retries are used up |
| `min_strength=Strength.ENFORCED` | refuse rather than use a weaker mechanism (E405) |

`silence` and `correct` take fewer of these: they always act now, and there is nothing to retry in a silence.

## Exact words

| Level | Call | Guarantee |
|---|---|---|
| own words | `tell(text)` | requested, and checked for its key words |
| checked | `say(text, exact="checked")` | the model is asked to read it, and the transcript is compared word for word. Errors are found after the caller has heard them |
| guaranteed | `say(clip)` | our player plays your audio |

```python
# exact.py
from easyv2v import Clip, Session

DEPOSIT = Clip.from_wav("deposit.wav", text="Your deposit is non-refundable after 24 hours.", id="deposit")


async def disclose(session: Session) -> bool:
    receipt = await session.steer.say(DEPOSIT, interruptible=False)
    return receipt.proven                    # true only after a confirmed report that the last sample was played
```

`say("text")` without a clip needs `speaker=`, your own text-to-speech function `async (str) -> Clip`. Without one it raises E404
on the spot. It never falls back to asking the model.

## Silence

`silence()` stops what the caller hears in the same call, then asks the model to stop where the model takes such text. The model
may still believe that it spoke. The caller hears the voice again when it begins something new; with `until="resume"` only after
`session.steer.resume()`.

## Give the system a fact

| | Voice | Agent | Guards, gates, directors |
|---|---|---|---|
| `briefing="..."` | yes, from the start | no | no |
| `session.facts["k"] = v` | **no** | no | yes |
| `session.facts.set("k", v, share=True)` | yes, at the next safe moment | yes | yes |
| `session.steer.note("...", key="k")` | yes, at the next safe moment | yes | through `view.in_force` |

## Limits

- `gemini-live-duplex-1` takes no text during a call: `note`, `guide`, `tell` and `correct(text)` end `refused` (E403).
- `gemini-live-1` has no channel for instructions during a call, so a guide travels as a fact.
- Text that an agent, a tool or another model wrote is never sent as an instruction. A guide from `agent_director` therefore
  travels as a fact, which is weaker.
- After speech was cut, the model is told how much of it was heard. On GPT-Live that note can fall into a silence and be read aloud.
  The scripted voice does this after a `correct`.
- One message to GPT-Live may hold about 250 words (E406). A rule is never split.
- `await session.rebase()` is not a verb. It opens a new provider session and carries the conversation over.
