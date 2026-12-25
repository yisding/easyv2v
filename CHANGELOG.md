# Changelog

## 0.1.0 (unreleased)

The first version. Nothing in it has been verified against a live provider.

- `VoiceApp` and `Session`: a speech-to-speech model in front of your own text agent, on the local microphone, in a web page or
  on a Twilio phone line.
- Voice models: `openai/gpt-live-1.2`, `gemini/gemini-live-1`, and experimentally `gemini/gemini-live-duplex-1`.
- Agents: OpenAI Agents SDK, PydanticAI, LangGraph and LangChain, plain functions, and a tool loop for agents without a framework.
- Steering while the call runs: `note`, `guide`, `tell`, `say`, `silence` and `correct`. Each returns a receipt that says whether it
  was proven.
- Enforced by code: stages, tool rules, approvals by the caller or by your code, writes that run once, exact recordings.
- Tasks that keep "the agent is done" apart from "the caller has heard it", and rules that recover forgotten hand-offs.
- Directors and monitors, three latency profiles, a journal of each call, reports and events.
- `easyv2v.testing`: a scripted voice and caller on a virtual clock.
- Command line: `demo`, `init`, `doctor`, `explain`, `replay`, `docs`. Live probes in `probes/`.

Known limits are listed in [docs/design/ADDENDUM.md](docs/design/ADDENDUM.md).
