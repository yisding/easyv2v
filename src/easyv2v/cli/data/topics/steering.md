How do I steer a voice while it talks?

Six verbs, on session.steer and on current_call().steer. Each returns a receipt at once; await it for its final state.

  note("...")      a fact, silently. Costs nothing. Requested: the model may use it from its next turn on
  guide("...")     a rule for how to behave. Lands at a safe moment, within 8 s; when that time is up it may cut a sentence
  tell("...")      have it said in the model's own words, then checked against what the caller heard. Offered twice at most
  say(clip)        exact words, as our own audio. Enforced: our player plays it and knows how much was heard
  silence()        stop now. Enforced locally: the caller hears nothing more within one transport clear
  correct("...")   silence, then a correction. The silence is enforced, the correction is requested and checked

when="soon" (the default) waits for a safe moment. when="now" may cut the sentence that is being spoken.
await session.rebase() is no verb: it replaces the provider's session and carries the conversation over.
Steering text never limits what an agent can do. Use stages, ToolRule(confirm=...) or ToolRule(gate=...): code decides those.

A directive on each voice model:
