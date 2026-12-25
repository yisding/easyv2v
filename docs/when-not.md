# When not to use easyv2v

**When should I not use this?**

A speech-to-speech model writes its own words while it speaks. easyv2v decides what it may *do*, checks what it *said*, and can stop
it. It does not write the sentence.

| If you need | Use instead |
|---|---|
| every word approved before it is heard | a cascade |
| a call that is mostly a fixed script | a cascade, or recordings |
| a text model of your choice to word each reply | a cascade |
| a voice that only transcribes, or only reads text aloud | speech-to-text or text-to-speech |
| spoken approvals, or recovery of forgotten hand-offs, in another language than English | a cascade, or approvals by your code (`ToolRule(gate=...)`) |
| something proven in production today | wait: this is 0.1.0, and it has not been run against a live provider |

A **cascade** is a pipeline of speech-to-text, your text model, and text-to-speech. It usually answers later and sounds less natural, but
every sentence exists as text before anyone hears it. Your agent, its tools and your gate functions carry over, because they never touch
the voice model.

## Before you switch

You may need exact words in only a few places:

- **A few fixed sentences**, such as a legal notice: `steer.say(clip)` plays your recording, and `Stage(after_heard=[clip])` refuses every
  tool until it was heard.
- **One risky step**, such as quoting a price: `Stage(hold=True)` with a hold-mode [monitor](oversight.md). It costs up to 1.1 s per
  utterance, in that stage only.
- **The whole call checked before it is heard**: `profile="strict"`. It covers speech that has a transcript, and nothing more.

## When you need no framework

If the voice has no tools and nothing it says matters, connect to the provider directly. A relay through your server costs time on
every turn ([latency](latency.md#fixed-costs)), and pays only when you use what it makes possible.
