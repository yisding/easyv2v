Is a finished task also told?

No. "Done" is what the agent did. "Told" is what the caller knows, and only audio that was played can change it:

  nothing    no answer yet, or nothing to tell
  ready      the answer exists and waits: the caller is talking, or something else goes first
  sent       written to the provider
  heard      words of the answer were heard by the caller
  cut_off    spoken, but cut before the part that mattered; offered once more
  gave_up    still unheard after the second offer, or impossible to deliver
  silent     kept quiet on purpose, because the stage or the request has changed since

session.tasks.all has both for every task. In a test: assert_every_answer_told(call).
An answer that nobody heard is normally offered again once. report.handoffs counts unheard, re-offered and given up.
