Which profile do I need?

One keyword: profile="fast" | "balanced" | "strict". Start with balanced, the default.

  fast      a small step: a shorter wait for the hand-off, and on Gemini for the end of speech. No hold, so hold-mode monitors
            only observe. Real speed comes from the shape of the app: likely answers in briefing=, or on Gemini tools= without
            agent=, which saves a whole model step
  balanced  adds nothing to an ordinary turn. Speech is held only while a monitor has armed the hold
  strict    all speech waits for its transcript (up to 1.1 s), and every write needs the caller's yes

No profile changes what is enforced: stages, tool gates, revision checks, approval of irreversible tools and clips.
Derive your own with BALANCED.with_(hold="always"). How patiently the voice listens is patience=, a separate keyword.

