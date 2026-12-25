The voice went silent.

1. easyv2v replay FILE prints a line for each silence of more than 3 s, with its reason.
2. Waiting for the agent: a spoken update comes after 6 s, but a model may skip it. Only BridgePolicy(waiting_clip=...) or
   speaker= puts a hard limit on silence. The startup banner says whether you have one.
3. An answer was ready and is not heard: look for told: gave_up. On gemini-live-duplex-1 an answer can be spoken only while a
   tool call is open; pass speaker=.
4. Nobody was asked anything. On a phone call the voice asks again after 8 s; elsewhere set idle=IdlePolicy().
5. The link was lost: the timeline shows link lost and link restored. E303 means that the retries were used up.
6. With a hold on all speech, a sentence without a transcript is dropped in strict.
