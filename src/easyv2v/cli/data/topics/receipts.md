What does a receipt tell me?

Every directive returns a receipt. `receipt.proven` is the only property that means success.

  in progress
    held          waiting here for a safe moment; nothing was written
    sent          written to the socket; the provider has not confirmed it
    acked         the provider placed it on its timeline. Not applied, not spoken
    playing       a clip is being played
  proven
    enforced      our code or our player did it, and our ledger shows it
    observed      the check matched words that the caller heard
  not proven
    delivered     handed over; nobody claims that the model complied
    failed        the check missed, although we could hear everything
    cut_off       the model said it, but the audio was cut before the caller heard it
    inconclusive  the evidence was impaired (no transcript, for example), so nobody can say
    lost          the connection died before we learned whether it had arrived
  never took effect
    superseded    replaced by a newer directive with the same key
    expired       no safe moment came in time, or its lifetime ended first
    cancelled     withdrawn, stale, or the call ended
    refused       impossible here, weaker than min_strength, or rejected by the provider; the receipt carries the code

A voice can accept an instruction and ignore it. So never treat acked or delivered as success. raise_if_failed() raises E409.
Await receipts outside audio handlers: some settle only after the caller has heard the words.
