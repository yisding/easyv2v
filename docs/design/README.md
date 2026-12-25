# Design documents

- `SPEC.md` is the v0.1 implementation specification. It was synthesized from three independent
  architecture proposals and revised after four adversarial reviews. Section 11 assigns every file to
  one work package.
- `../research/usage-patterns.md` is the study of how developers build with GPT-Live and Gemini Live
  (88 patterns, with sources, prevalence and verification status). It governs the defaults.
- `../research/gpt-live-wire-reference.md` and `../research/gemini-live-wire-reference.md` are the wire
  references the model adapters are written against.

Nothing in these documents was checked against a live model: no provider API keys existed where they
were written. Behaviour figures are other people's measurements, mostly on older model versions. Every
default that rests on them is marked provisional in the spec's behaviour table and names the live probe
that would settle it.
