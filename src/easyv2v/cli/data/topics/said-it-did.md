The voice said that it had done something, and it had not.

1. This is why permission is code. No tool ran, whatever was said: the ledger in easyv2v replay FILE --tasks shows what did.
2. easyv2v notices such a claim (ClaimUnbacked), starts the missing task when there is none, and in profile="strict" also
   corrects the voice. BALANCED.with_(on_false_claim="correct") does only that.
3. Declare the effect of every tool. The check compares what the voice said with the writes that finished.
4. Test it: rehearse(app, script=[on_caller("book").claims("I've booked that for you.")]) must not run the tool.
5. If the tool did run and failed, the voice is told what is known: "started, and its result is unknown" is not a failure.

See also: easyv2v explain told
