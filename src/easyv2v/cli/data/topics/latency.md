What does the caller wait for?

Fixed costs first. They are not steering, and every turn pays them:

  server relay            50-100 ms per turn in one build, 250-300 ms against SIP direct in another. It is the only
                          topology in which we own playback, and so know what the caller heard
  playback reserve        100 ms at each onset on GPT-Live, growing by 40 ms per underrun to 240 ms; 250 ms on
                          gemini-live-duplex-1
  end-of-speech silence   Gemini only: 800 ms inside the model's own latency (500 with patience="brisk", 1,200 with "patient")

No steering mechanism delays the voice on an ordinary turn, unless a hold is armed. "p" marks a provisional figure, "d" a
design value; easyv2v doctor names the probe that settles each provisional one.

