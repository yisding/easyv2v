The voice answers too slowly.

1. Find the clock: easyv2v replay FILE shows "first word" and "answer" for the call. They have different causes.
2. The first word takes 1.5 to 2 s on every path that was measured. Steering cannot shorten it. A stage that holds speech, or
   profile="strict", adds up to 1.1 s: look at "added hold".
3. The answer is mostly your agent. Extra model steps are the largest part that you control. Put likely answers in briefing=,
   so that no hand-off is needed; on Gemini, pass tools= without agent= to save a model step.
4. If the wait itself is the problem, fill it: BridgePolicy(waiting_clip=...) plays your own audio after 12 s, and status_label
   makes the spoken updates say what is going on.
5. patience="brisk" helps on Gemini only a little, and cuts callers off at pauses. Compare the cut-ins.

See also: easyv2v explain latency
