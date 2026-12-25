The voice cut the caller off, or stopped in the middle of a sentence.

1. It spoke while the caller paused: that is a cut-in, and report.latency.cut_ins counts them. Use patience="patient" for forms,
   dictation and slow speakers. Avoid patience="brisk" and high eagerness.
2. It stopped in the middle of its own sentence. easyv2v replay FILE says why: a barge-in, a monitor, silence(), a guide that
   was forced at its cap, or a directive with when="now".
3. A noise stopped it: a cough or a voice in the background ducks the audio and is let go when no words follow.
4. On a laptop's speakers the voice hears itself. Use a headset with echo="headset", or echo cancellation: easyv2v doctor
   prints the command that installs it.
5. An important line should not be cut: steer.say(clip, interruptible=False).
