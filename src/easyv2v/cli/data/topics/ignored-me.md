The voice ignored my instruction.

1. Read the receipt: receipt = await session.steer.guide("..."). acked and delivered mean that it arrived, not that it was
   followed. failed means that we checked, and it was not.
2. Must it happen? Then do not ask a model. Tools: stages= or ToolRule(gate=...). Exact words: steer.say(clip). An end to
   speech: steer.silence().
3. Should it be checked? Pass expect=, as in steer.guide("Offer Thursday.", expect=mentions("Thursday")).
4. superseded: a newer directive had the same key. expired: no safe moment came in time; when="now" does not wait.
5. A note is silent on purpose, and on a quiet line it reaches a GPT-Live voice only with its next turn. Use tell for words.
6. Is the instruction in the voice persona, but about the backend's work? The voice cannot do that work. See W103.

See also: easyv2v explain receipts
