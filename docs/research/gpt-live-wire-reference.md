# 14. GPT-Live API: implementation reference (adapter + fake server)

Checked 2026-12-25. **Nothing here was run against the live service (no API key).**

Evidence tags:

| Tag | Meaning |
|---|---|
| [SDK] | `openai` 3.76.1 types, resources and docstrings |
| [DOC] | developers.openai.com guide or API reference |
| [3P] | third-party code, docs, forum reports or benchmarks (source named) |
| [INFERRED] | my reasoning; verify live before relying on it |

Versions read: openai 3.76.1, openai-agents 0.30.0, livekit-agents and livekit-plugins-openai 1.9.7, pipecat-ai 1.19.0. All were the newest on PyPI on the check date.

Contents: 0 essentials, 1 models, 2 connection, 3 audio, 4 client events, 5 session config, 6 server events, 7 errors, 8 appends, 9 exact speech, 10 stopping speech and what was heard, 11 delegation, 12 triggers, 13 missing Realtime features, 14 turn boundaries, 15 latency, 16 lifecycle, 17 capability profile, 18 adapter design, 19 fake server, 20 third-party integrations, 21 live checks to run, 22 sources.

---

## 0. The essentials

1. **The voice model is not directly controllable.** It is full duplex and decides alone when to speak, stop and delegate. The voice layer has no cancel, truncate, tool choice, turn detection, item ids or turn-done event. [SDK][DOC]
2. **Voice instructions are append-only.** `session.update` changes only `delegation` and `triggers`. [SDK][DOC]
3. **There are three steering channels**, each up to 500 tokens per append:
   - `instructions`: trusted rule. **It can cut off current speech, and there is no non-interrupting mode.** [DOC][3P]
   - `thinking`: silent context.
   - `commentary`: something to say, paraphrased.
4. **An append ack means "on the timeline".** It does not mean obeyed, spoken or heard. [SDK][DOC]
5. **The only certain stop is local.** Drop queued and incoming audio in your player. The model still believes it said the discarded words. [DOC][3P livekit]
6. **The hard steering point is the tool boundary.** With client delegation, all tools, approvals and results pass through your code. [DOC]
7. **`gpt-live-1.2` has a reported defect.** If a verbatim reading is interrupted, it may improvise for 8-11 s with no transcript, so a transcript monitor sees nothing. Seen in 2 of 5 replays, versus 0 of 5 on 1.1. [3P, F3]

---

## 1. Models, price, limits

| Model | Status | Notes |
|---|---|---|
| `gpt-live-1.2` | current (Dec 2026) | audio, text; video in over WebRTC only. **Project target.** |
| `gpt-live-1.1` | current (Nov 2026) | audio, text |
| `gpt-live-1` | deprecated, shuts down 2027-06-01 | needed `<\|SpawnThinking\|>` prompt tokens instead of plain-language delegation wording |

[DOC]

- Price per minute: $0.05 active, $0.07 active with video, $0.02 standby (WebRTC only). Billed per second. Backend tokens and tools are billed separately. [DOC]
- Silence, input mute and waiting on a backend all bill as active. [DOC][3P vercel]
- WebRTC creation bills 15 s up front, credited against duration. [DOC]
- Rate limit unit is **concurrent sessions per model**. The `gpt-live-1` page lists Build 50, Launch 300, Grow 500, Free unsupported. Read the account's own limits page for other models. [DOC]
- Voice context is 128k tokens with automatic compaction (section 8.6). [DOC]
- The voice model does not support structured outputs. [DOC]

---

## 2. Connection

### 2.1 Endpoints

| Purpose | Endpoint |
|---|---|
| **Primary WebSocket** | `wss://api.openai.com/v1/live/sessions` |
| Sideband WebSocket | `wss://api.openai.com/v1/live/sessions/{id}/attach` |
| Fork WebSocket | `wss://api.openai.com/v1/live/sessions/{id}/fork` |
| WebRTC / outbound SIP create | `POST /v1/live/sessions` |
| WebRTC Instant Connect | `POST /v1/live/connections`, refresh at `POST /v1/live/connections/{id}` |
| WebRTC fork | `POST /v1/live/sessions/{id}/fork` |
| Recording | `GET /v1/live/sessions/{id}/content` |
| SIP control | `POST /v1/live/sessions/{id}/{accept,reject,refer,hangup}` |

[SDK][DOC]

### 2.2 Primary WebSocket handshake

```
GET /v1/live/sessions   (WebSocket upgrade, no query parameters)
Authorization: Bearer $OPENAI_API_KEY
```

- The model goes in the first message, not in the URL. [DOC]
- pipecat sends only `Authorization`. LiveKit may add `OpenAI-Service-Tier: auto|default|flex|priority|ultrafast`. [3P]
- Azure: `api-key` header or an Entra bearer token, and `model` is the deployment name. Azure may omit `client_event_id` and error ids. [3P livekit]
- An accepted upgrade can still be followed by an admission `error`. Upgrade success is not session success. [DOC]
- No WebSocket close codes are documented. LiteLLM's 1008 and 1011 codes are that proxy's own. [3P]
- SDK client settings: `max_size=None`, compression off, no application heartbeat (the `websockets` library's default ping applies). **Set `max_size=None` or a large limit.** [SDK]
- SDK reconnect is opt-in (5 tries, 0.5-8 s backoff). The reconnected socket is a **new session** needing a new `session.start`. [SDK]

### 2.3 Start sequence

```
client                                   server
  |-- WS upgrade ------------------------->|
  |-- session.start {session:{...}} ------>|   must be the first message
  |<------------- session.started ---------|   or error
  |-- session.input_audio.append (paced) ->|   continuous, silence included
  |<-------- session.output_audio.delta ---|   continuous, silence included
```

- Send nothing else until `session.started`. [DOC]
- `session.started.session` holds the **resolved** config plus `id`, `expires_at` (Unix seconds) and `status:"active"`. Store it as the truth. [SDK][DOC]
- No WebSocket startup timeout is documented (Instant Connect allows 30 s). Use 10-15 s. [INFERRED]
- LiveKit queues at most 4 s of audio before start and reports that the service rejects an input burst over 5 s. **Drop pre-start audio older than about 1 s** to avoid added lag. [3P / INFERRED]

### 2.4 Sideband

- Attaches to an existing WebRTC or SIP session. A WebSocket backend uses its primary socket instead. [DOC]
- Never send `session.start` or `session.input_audio.append` on it (exception: Instant Connect without `session`, which uses `session.warm` -> `session.warmed` -> `session.start` within 30 s). [DOC]
- Each attach replays the last 3 s. Dedupe by `event_id`; reflected audio has none. [DOC]
- Reflected audio is always mono PCM16LE 24 kHz. Reflected output has `start_ms`/`end_ms`; reflected input has no times and is captured before mute. [SDK][DOC]
- A 503 on attach means retry with backoff. [DOC]
- A sideband cannot control what the caller's device plays. [DOC]
- Attaching a sideband to a primary-WebSocket session, to obtain timed output, is not documented. Test it. [INFERRED]

### 2.5 Framing

- Every message is one JSON **text** frame. No binary frames. Audio is base64 inside JSON. [DOC]
- `event_id` on client commands: optional, max 512 characters. Exception: `decision.create` requires it, 1-256 characters, never reused in the session. [DOC ref]
- Always send a unique `event_id` on commands other than audio, so acks and errors can be matched.

---

## 3. Audio

### 3.1 Formats

One format covers both directions and is fixed at start. [DOC]

| `audio.format` | Bytes per 20 ms | Bytes per 100 ms |
|---|---|---|
| `{"type":"audio/pcm","rate":24000}` (default) | 960 | 4800 |
| `{"type":"audio/pcm","rate":16000}` | 640 | 3200 |
| `{"type":"audio/pcmu","rate":8000}` | 160 | 800 |
| `{"type":"audio/pcma","rate":8000}` | 160 | 800 |

- Mono, raw, no container. PCM is signed 16-bit little-endian.
- A PCM chunk needs an even byte count. Other chunk boundaries are arbitrary. [DOC]

### 3.2 Input rules

- Send at real-time pace and **never stop, even when the mic is off: send silence**. The model advances, and so speaks, only as input advances. [DOC][3P livekit]
- Audio appends have no ack. End of input does not end the session. [DOC]
- Published chunk sizes: 100 ms (docs, LiveKit), 20 ms (cookbook, Vercel, promptfoo).
- **Recommendation: 20-40 ms.** 100 ms chunks add up to 100 ms of delay. [INFERRED]
- Drive the sender from a clock. If capture underruns, insert silence. If it bursts, cap the backlog well below 5 s and drop the oldest audio. [INFERRED]

### 3.3 Output behaviour

- `session.output_audio.delta` on the primary socket has **no `event_id`, no times, no sequence number and no "done" event**. [SDK][DOC]
- The stream runs continuously and contains silence between utterances. [3P pipecat, livekit]
- LiveKit's observations: silence is exactly zero apart from a tick of about 0.4 s at connect. It uses RMS 0.0006 as its silence floor and 0.8 s as minimum silence. Its docs describe an adaptive noise gate, and audible laughter with no transcript. [3P]
- **Frames can go missing.** One report on `gpt-live-1` measured 72.8 s delivered in 95 s while input speech was playing, with the stored recording complete. Service tier made no difference. The primary socket cannot reveal a gap. [3P, F5] The reference confirms that "Dropped output frames leave gaps between reflected ranges" on the sideband. [DOC ref]
- Frames in that report arrived 100 ms apart (p99 110-130 ms). [3P, F5]
- A jitter buffer of 60-120 ms is a reasonable start. The cookbook uses 400 ms, which is too slow for a default. [INFERRED]

---

## 4. Client events

`event_id?` is accepted on all. Reply events carry it back as `client_event_id`.

| Event | Payload | Success reply |
|---|---|---|
| `session.start` | `session: SessionConfig` | `session.started` |
| `session.update` | `session: {delegation?, triggers?}` | `session.updated` |
| `session.input_audio.append` | `audio: b64` (min length 1) | none |
| `session.input_audio.mute` | - | `session.input_audio.muted` |
| `session.input_audio.unmute` | - | `session.input_audio.unmuted` |
| `session.output_audio.fixture.play` | `audio: b64` (max 1,920,000 chars) | `.fixture.playing`, then `.fixture.played` |
| `session.instructions.append` | `content`, `delegation_id` | `session.instructions.appended` |
| `session.thinking.append` | `content`, `delegation_id` | `session.thinking.appended` |
| `session.commentary.append` | `content`, `delegation_id` | `session.commentary.appended` |
| `decision.create` | (`event_id` required) | `decision.event` |
| `decision.item.create` | `item` | `decision.item.created` |
| `decision.item.delete` | `item_id` | `decision.item.deleted` |
| `response.item.create` | `item` (Responses input item) | **none** |
| `response.create` | no body | `session.delegation.created` / `response.event` |
| `session.close` | - | `session.closed` |

Sideband only: `transport.dtmf.send {event:"0-9A-D*#"}` -> `transport.dtmf.sent`. [SDK][DOC ref]

`delegation_id` is a **required key** that may be `null`. Omitting it is an error. [SDK]

```json
{"type":"session.start","event_id":"evt_1","session":{
  "model":"gpt-live-1.2",
  "instructions":"...",
  "input":[{"type":"message","role":"developer","content":[{"type":"input_text","text":"Greet the caller now, then pause and listen."}]}],
  "audio":{"format":{"type":"audio/pcm","rate":24000},"output":{"voice":"marin"}},
  "speech_eagerness":"medium",
  "delegation":{"type":"client","acknowledgement_delay_ms":600},
  "store":false}}

{"type":"session.input_audio.append","audio":"AACAAIAAAIAAAP9/AIAAgA=="}

{"type":"session.instructions.append","event_id":"evt_2","delegation_id":null,"content":"The caller prefers outdoor seating."}

{"type":"session.commentary.append","event_id":"evt_3","delegation_id":"del_abc123","content":"There is a table for two at 7 PM. Ask whether to reserve it."}

{"type":"session.update","event_id":"evt_4","session":{"delegation":{"type":"responses","responses":{"tool_choice":"required"}}}}

{"type":"response.item.create","event_id":"evt_5","item":{"type":"function_call_output","call_id":"call_1","output":"{\"ok\":true}"}}

{"type":"response.create","event_id":"evt_6"}
```

**Mute.** The model hears silence. Output, delegations and billing continue. **Mute does not stop speech.** [DOC ref]

---

## 5. Session configuration

| Field | Type and limits | Mutable |
|---|---|---|
| `model` | required | no |
| `instructions` | up to 16,384 tokens; blank means server default | **no**, append only |
| `input[]` | up to 128 messages, 8,192 rendered tokens; one text part each | no |
| `audio.format` | section 3.1 | no |
| `audio.output.voice` | string, or `{id}` for a custom voice; default `marin` | no |
| `audio.output.gain_db` | -12 to 12, default 0; in the API reference, **absent from SDK 3.76.1** | no |
| `speech_eagerness` | `low`, `medium` (default), `high` | no |
| `delegation` | section 5.1 | settings yes, **type no** |
| `triggers[]` | max 2, one per event type | yes; list replaces, `[]` clears |
| `store` | default false | no |
| `safety_identifier` | max 128 characters | no |
| `client.data_channel.*` | event allowlists, WebRTC only | no |
| `wake_policy`, `idle_timeout_s` (5-60) | standby, WebRTC only | no |

[SDK][DOC ref]

`input` content parts by role:

- `developer`, `user`: `{"type":"input_text","text":...}`
- `assistant`: `{"type":"output_text","text":...}` (`"text"` is also accepted)
- There is **no `system` role**. Map system messages to `developer`. [SDK]

`speech_eagerness`: `low` gives the caller more time. `high` may reply sooner or interrupt a caller who pauses to think. [DOC ref]

### 5.1 Delegation variants

```jsonc
null                                   // same as client mode
{"type":"client","acknowledgement_delay_ms":0}
{"type":"responses","acknowledgement_delay_ms":0,"responses":{
   "model":"...",                      // required
   "instructions":"...", "tools":[...], "tool_choice":"auto",
   "parallel_tool_calls":true,
   "reasoning":{"effort":"low"},       // none|minimal|low|medium|high|xhigh, model dependent
   "text":{...}, "service_tier":"priority",
   "max_output_tokens":1024,           // minimum 16
   "include_input_audio":false}}       // create only; up to 15 s of the latest user turn
{"type":"decisions","acknowledgement_delay_ms":400,"decisions":{
   "model":"...","questions":[...]}}   // 1-64 questions
```

- `acknowledgement_delay_ms`: 0-800. Default 0, or 400 for decisions. Updates apply to later delegations. [DOC ref]
- `session.update` is sparse; omitted fields keep their value. [DOC]
- Sending `delegation: null` to a responses session means "switch to client", so it fails with `immutable_field_update`. [DOC]
- Function tools exist **only** in `delegation.responses.tools`: `{type:"function", name, description?, parameters?, strict?}`. [SDK]

---

## 6. Server events

All carry `event_id` and optional `client_event_id`, except audio deltas.

| Event | Key payload |
|---|---|
| `session.started`, `session.updated` | full resolved `session` |
| `session.input_transcript.delta` | `delta, start_ms, end_ms` |
| `session.output_transcript.delta` | `delta, start_ms, end_ms` |
| `session.output_audio.delta` | `delta` (b64); times on sideband only |
| `session.instructions.appended`, `.thinking.appended`, `.commentary.appended` | `start_ms, end_ms` (may be equal) |
| `session.input_audio.muted`, `.unmuted` | - |
| `session.output_audio.fixture.playing`, `.played` | - |
| `session.delegation.created` | `offset_ms, delegation:{id,type,target,response_id?,video_frame_count?}` |
| `session.delegation.video.delta` | camera frame chunks for client delegation |
| `response.event` | `delegation_id?, event:{Responses stream event}` |
| `decision.event` | section 12 |
| `decision.item.created`, `.deleted` | `item` / `item_id` |
| `session.usage.updated` | `usage, context_window?` |
| `session.closed` | `reason, session, usage` |
| `info` | `code, message` |
| `error` | section 7 |
| `session.paused`, `session.resumed` | WebRTC standby |
| `transport.ringing/answered/failed/dtmf.*` | SIP |

[SDK][DOC ref]

```json
{"type":"session.started","event_id":"evt_s1","client_event_id":"evt_1","session":{
  "id":"live_abc123","model":"gpt-live-1.2","status":"active","expires_at":1788555600,
  "instructions":"...","speech_eagerness":"medium","input":[],
  "audio":{"format":{"type":"audio/pcm","rate":24000},"output":{"voice":"marin"}},
  "delegation":{"type":"client"}}}

{"type":"session.output_transcript.delta","event_id":"evt_t1","delta":" Would you like","start_ms":5400,"end_ms":5600}

{"type":"session.instructions.appended","event_id":"evt_a1","client_event_id":"evt_2","start_ms":1200,"end_ms":1400}

{"type":"session.delegation.created","event_id":"evt_d1","offset_ms":3600,"delegation":{"id":"del_abc123","type":"delegation","target":"client"}}

{"type":"session.usage.updated","event_id":"evt_u1","usage":{"seconds":32},"context_window":{"usage_ratio":0.12}}

{"type":"session.closed","event_id":"evt_c1","client_event_id":"evt_9","reason":"close_requested","session":{"...":"same resource"},"usage":{"seconds":45}}
```

Notes:

- **Transcripts.** Intervals are half-open, on the session timeline, and approximate. They can arrive late, have no "done" event or item id, and must be concatenated verbatim, spaces included. [DOC] Boundaries fall on roughly 200 ms steps. [3P]
- **Delegation ids are opaque.** Docs show `del_...`; other sources show `item_...`. Do not parse them.
- **Usage is cumulative.** Use the latest value and never sum. LiveKit sees updates about once a minute. [DOC][3P]
- `session.closed.session.status` still says `active`. [DOC ref]
- `usage_ratio` falls after compaction. [SDK]
- Ignore unknown event types; log them once.

---

## 7. Errors

```json
{"type":"error","event_id":"evt_e1","error":{
  "type":"invalid_request_error","code":"unknown_parameter",
  "message":"Unknown parameter: 'session.voice'.","param":"session.voice",
  "client_event_id":"evt_4"}}
```

Match on **`error.client_event_id`**, then fall back to the top-level field. `code`, `param` and both ids may be missing or null in practice. [SDK][DOC]

| Code | Meaning | Handling |
|---|---|---|
| `unknown_parameter` | bad field | bug; surface it |
| `immutable_field_update` | changed a fixed field | surface; session continues |
| `invalid_model` | bad model | fatal at start |
| `responses_validation_failed` | backend config rejected **after** started/updated; settings are **not** rolled back | non-fatal; resend good config |
| `tool_outputs_required`, `function_call_outputs_required` | `response.create` or item sent with calls unanswered | send the missing outputs |
| `insufficient_quota`, `credit_balance_exhausted`, `billing_hard_limit_reached`, `invalid_api_key`, `account_deactivated`, `forbidden` | LiveKit's fatal list [3P] | do not reconnect |

[DOC unless marked]

An `error` does **not** by itself mean the session ended. Moderation can cut the rest of the current speech with an `error` while the session continues, or end it with `session.closed` reason `content`. [DOC]

Documented outcomes with **no published code string**: append over 500 tokens, append during a fixture, non-null `delegation_id` under responses mode, unknown delegation id, second fixture, append pending at close. Do not branch on a guessed code.

---

## 8. The three appends

### 8.1 Comparison

| | `instructions` | `thinking` | `commentary` |
|---|---|---|---|
| Purpose | trusted rule or command | silent facts, progress | something to tell the caller |
| Speech | can trigger or **interrupt** speech | none requested; may influence later speech | model speaks it, paraphrased |
| Untrusted text | **never** | allowed, but not a secrecy boundary | allowed, assume it is spoken |
| Survives compaction | documented to remain in history | not stated | not stated |
| Reaches backend delegations | yes | not stated | not stated |
| Cancels pending automatic acks | not stated | **yes, all of them** | **yes, all of them** |

[SDK][DOC ref]

Shared limits: 500 tokens, plain string, rejected while a fixture is active, no documented rate limit.

### 8.2 The ack

- It arrives when the session timeline reaches the estimated end of injection. [DOC]
- If input stops, the timeline stops, and acks stay pending. **Always give append futures a timeout.** [DOC / INFERRED]
- On close, pending appends get errors. [DOC]
- The model may answer before using the whole update. [DOC]

### 8.3 Reliability

Production users of `gpt-live-1` report [3P, F1]:

- "Say this" instructions are often ignored or partly followed.
- `instructions.append` cuts the model off mid-sentence. Adding "do not speak in response to this" did not help.
- `commentary` is also inconsistent. The first greeting is inconsistent.

OpenAI's reply (Oct 2026): instructions can interrupt speech, and the ack does not confirm speech. No timeline was given for a non-interrupting mode. I found no evidence of whether 1.2 improves this.

### 8.4 Scheduling rule for easyv2v [INFERRED]

This is the most useful steering policy to build in:

| Update | Channel | When |
|---|---|---|
| Background fact, UI state, stage data | `thinking` | now |
| Tool result to tell the caller | `commentary` with the delegation id | now |
| New rule, not urgent | `instructions` | **hold until assistant output is quiet**, with a deadline (about 2 s), then send |
| Correction or stop | `instructions` | now, together with a local flush |

Offer it as `steer(text, urgency="next_pause" | "now")`, with `next_pause` the default. It is a client-side version of the feature users ask OpenAI for.

### 8.5 Verify and retry

For a must-happen instruction, watch the output transcript for expected content. If it is missing, retry once, then fall back to local audio. Report `sent`, `acked`, `observed`, `failed` as separate states.

### 8.6 Compaction

- Above 90% of 128k, a replacement engine starts with the original instructions plus up to 8,192 tokens of recent history or summary. [DOC]
- The SDK docstring says appended instructions remain in history through compaction, but older rules may survive only as a summary. Treat the two as unresolved. [SDK][DOC]
- **Keep durable state in the app.** When `usage_ratio` drops sharply, re-append a compact snapshot of current stage and rules at the next pause. [INFERRED]

### 8.7 Suppressing "let me check"

Right after `session.delegation.created`, append `thinking` with that `delegation_id`; docs show empty content. Set `acknowledgement_delay_ms` (say 600-800) so the append arrives first. It cancels **every** pending acknowledgement, and cannot stop audio already generated or independent speech. [DOC]

---

## 9. Exact speech

### 9.1 Options

| Method | Exact? | Barge-in | Model knows? |
|---|---|---|---|
| **Local audio** (app plays TTS or a recording; model output held) | yes | app decides | only if told |
| `session.output_audio.fixture.play` | yes | **no**, input is dropped | only if told |
| Prompted verbatim read | **no** | yes, but see the 1.2 defect | yes |
| `commentary` | no, paraphrased | yes | yes |

### 9.2 `fixture.play`

- Base64 raw mono PCM16LE at **24 kHz whatever the session format**, at most 30 s (1,440,000 bytes, 1,920,000 base64 characters). [DOC ref]
- Works on the primary WebSocket or a sideband. One at a time. [DOC ref]
- Sequence: whole payload validated -> model speech interrupted, input muted -> `playing` -> mixer drains, inference resumes -> `played`. [DOC ref]
- `playing` means accepted. `played` means server mixer drained. **Neither means the listener heard it.** [DOC ref]
- No `played` if cancelled or failed. No cancel command is listed. [DOC ref]
- Caller audio during playback is **dropped, not replayed**. It emits no muted/unmuted events, and an independent mute persists. [DOC ref]
- All appends are rejected meanwhile. [DOC ref]
- It is absent from the guides, and a web search found no third-party use. Capability-detect it. [INFERRED]
- Fixture audio presumably arrives as ordinary `output_audio.delta`. Not stated. [INFERRED]

Tell the model afterwards, as the reference advises:

```json
{"type":"session.instructions.append","delegation_id":null,"content":"The caller has just heard this recorded disclosure: \"...\". Do not repeat it."}
```

### 9.3 Local audio (recommended default for exact text)

1. Gate model output (discard deltas, flush the queue).
2. Play local audio. Keep sending input, or mute it if the text must not be interrupted.
3. When the **player** finishes, append the "already heard" instruction.
4. Reopen the gate at the next silence-to-speech onset, so the caller never hears half a sentence.

The model may speak into the closed gate meanwhile and will remember those words. LiveKit documents the same limit for `say()`. [3P / INFERRED]

### 9.4 Prompted verbatim

`Read the following exactly, without an introduction or explanation: <say>...</say>`, or `Immediately say the following disclosure exactly and in full before responding to the caller: ...` [DOC]. Check the transcript. On 1.2, avoid long readings that can be interrupted (section 0, item 7).

### 9.5 Greeting

Put a trailing `developer` message in `session.input` and keep silence flowing. It helps but is not guaranteed; OpenAI support says the same. [DOC][3P F1] For certainty, play a recorded greeting locally and seed it as an `assistant` message.

---

## 10. Stopping speech, and what the listener heard

### 10.1 Barge-in

- The model yields by itself, but slowly. Agora measured about 1.4 s median from the start of a deliberate interruption to the last audible frame. That was the ChatGPT app on a phone with `gpt-live-1`, n=30, end to end, **not the API**. It rejected 30 of 30 background-speech probes. [3P, B1] API users report 1.5-2 s. [3P, F4]
- I found no published yield figure for 1.1 or 1.2.
- OpenAI suggests prompting it to stop at once when interrupted, and notes that some overlap may remain. [3P F4, staff post]

So the delay buys robustness to noise and "mm-hm". A naive local cut throws that away. Balanced policy [INFERRED]:

```
local VAD speech onset while assistant audible
  -> duck output (about -12 to -18 dB) immediately, reversible
  -> at 250-400 ms of continued speech, or an input transcript that is not a backchannel:
        flush the player and close the gate          (committed barge-in)
  -> speech ends early / backchannel:  restore gain  (no cut)
  -> reopen gate at the next silence->speech onset in model output,
     or after a cap (about 3 s) so the agent cannot be muted for good
```

### 10.2 Certain stop

1. Close the output gate, clear the player and any transport buffer.
2. Append `instructions`: `Stop speaking immediately. Do not continue or act on the last request. Refuse briefly, then wait.` [DOC wording]
3. Reopen on your own policy. **The append ack is not a resume signal.** [DOC]

Discarded speech stays in the model's context. Correct it if it matters: `The caller did not hear anything after "...".` That sentence is a hint, not a truncation. [INFERRED]

### 10.3 Estimating heard text

No server support exists on the primary socket. [INFERRED algorithm]

```
rx_samples     total output samples received, silence included
played_samples total samples confirmed played by the sink
offset_ms      session_ms - rx_ms

on output delta:  tag the chunk with [rx_start, rx_end); advance rx_samples
on output transcript [start_ms, end_ms): store the fragment
calibrate: at a silence->speech onset in the audio (RMS above floor, after >=0.5 s quiet),
           pair rx_ms(onset) with start_ms of the first transcript fragment after the gap;
           offset_ms = start_ms - rx_ms(onset)
heard = fragments with end_ms <= played_ms + offset_ms
```

Rules:

- Muted, ducked-to-silence or flushed chunks count as received but **not heard**.
- Missing frames only push `offset_ms` upward. Re-anchor at each onset. Treat a jump over 200 ms as a detected gap.
- Fragments are approximate, so round **down** to the last whole fragment.
- Return a confidence: `high` (anchored in this utterance, no input speech), `medium`, `low` (caller was speaking, or audio without transcript).
- Transport buffers (telephony, WebRTC) need a mark or ack. Without one, subtract the known buffer time.

---

## 11. Delegation

### 11.1 Choosing a mode

| | `client` | `responses` | `decisions` |
|---|---|---|---|
| Who runs the work | your app | OpenAI-hosted model plus your function tools | OpenAI Decision model, then your app |
| Task text supplied | **no**, id and offset only | service supplies context | service evaluates questions |
| Tool gating | complete, in code | via `session.update` tools, plus your executor | fixed question set |
| Cancel | yes, yours | hosted run cannot be cancelled | no |
| Appends with `delegation_id` | yes | **no**, must be `null` | yes, for the follow-up |

[DOC][SDK]

**For easyv2v, `client` is the default.** It is the one place where steering is enforced instead of requested. [INFERRED]

### 11.2 Client mode

```
session.delegation.created {id, offset_ms}
  -> build the request from transcripts up to about offset_ms, plus app state
  -> optional thinking.append(id, "Checking availability...")    silent; cancels the auto ack
  -> run policy, tools, approvals
  -> commentary.append(id, "result for the caller")              several are allowed
```

- The event has **no task text**. Late transcript fragments can belong before `offset_ms`. Wait 100-200 ms, or start at once and amend. [DOC / INFERRED]
- pipecat renders a labelled transcript: the whole conversation the first time, then only what is new since the last delegation. Copy this. [3P]
- **Always answer, including on failure or timeout.** Otherwise the voice model may wait or make something up. [3P / INFERRED]
- Barge-in does not cancel work. Track a revision per delegation and drop stale results. [DOC]
- Do not run side effects twice: key them on delegation id plus arguments. [INFERRED]
- LiveKit believes one delegation runs at a time; docs refer to "other delegations" pending. **Support several.** [3P][DOC]

### 11.3 Responses mode

```
session.delegation.created {target:"responses", response_id}
response.event {event:{type:"response.output_item.done", item:{type:"function_call",call_id,name,arguments}}}
   -> run every call
   -> one response.item.create {function_call_output} per call
   -> ONE response.create after all are answered
response.event {... text ...}   -> the voice model speaks the result
```

- Lifecycle snapshots arrive with `output:[]`, `tools:[]`, `instructions:null`. **Never read calls from `response.completed`.** [DOC][3P F2]
- `response.item.create` has no success ack. Duplicate or mismatched outputs are rejected. [DOC]
- A failed response discards its pending calls. [DOC]
- `response.completed` can appear twice per delegation. Count by response id. [3P F2]
- App-initiated work: `response.item.create` (message) then `response.create`. The resulting `session.delegation.created` echoes `client_event_id`. [DOC]
- Tool changes: `session.update`, wait for `session.updated`, then still expect a possible late `responses_validation_failed`. **Also enforce the allowlist in the executor.** [DOC / INFERRED]

### 11.4 What is said while waiting

- After `acknowledgement_delay_ms` the service requests a spoken acknowledgement. The model may speak earlier by itself. [DOC ref]
- "A spoken promise such as 'I'm checking that' does not confirm that backend work has started." [DOC] Only `session.delegation.created` does.
- A result within the delay window can skip the filler entirely, which makes the delay a useful latency setting. [INFERRED]

### 11.5 Getting more or fewer delegations

There is no delegation tool choice. Use prompt sections with these exact headings: `Backchannel policy`, `Interruption policy`, `Delegation policy`. [DOC]

```
Delegation policy:
The backend can: look up orders, change bookings, end the call.
Delegate to the backend when: the caller asks for account data, any change, or to end the call.
Do not delegate when: greeting, clarifying, or repeating a result already given.
Do not guess the result while waiting.
```

- Known miss: the model says goodbye without delegating, so an `end_call` tool never fires. [3P F2] Detect closings from transcripts in the app.
- LiveKit's `delegation_recovery` runs a detector over undelegated turns. In client mode it invents a local id, so the result must be appended with `null`. [3P]
- Put facts the voice must answer instantly in `instructions`. [3P F2]

---

## 12. Decisions and triggers (server-side monitors)

Question types [DOC ref]:

```jsonc
{"type":"choice","name":"intent","instructions":"...","choices":[{"value":"cancel","description":"..."},{"value":"other"}]} // 2-255
{"type":"predicate","name":"promised_refund","instructions":"Has the assistant promised a refund?"}
{"type":"score","name":"anger","instructions":"...","levels":[{"label":"calm"},{"label":"angry"}]}                       // 2-10
```

`instructions` may also be an array of `input_text`, `input_image` or `input_json` parts.

Trigger config, valid in any delegation mode:

```json
{"triggers":[{"type":"decisions","event_type":"session.output_transcript.delta",
  "decisions":{"questions":[{"type":"predicate","name":"promised_refund","instructions":"..."}]}}]}
```

Result:

```json
{"type":"decision.event","event_id":"evt_x","delegation_id":null,"trigger_id":"trg_1",
 "source_event_type":"session.output_transcript.delta","source_event_id":"evt_t1",
 "event":{"type":"decision.completed","decision":{"model":"gpt-6-luna",
   "answers":[{"type":"predicate","name":"promised_refund","probability":0.95}],
   "usage":{"input_tokens":42,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},
            "output_tokens":0,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":42}}}}
```

Answer shapes: [DOC ref]

| Type | Fields |
|---|---|
| `predicate` | `name, probability` (no boolean; **you choose the threshold**) |
| `choice` | `name, choice, confidence, probabilities:[{value, probability}]` |
| `score` | `name, score, confidence, probabilities:[{label, value, probability}]` |
| `refusal` | `name` (any question may refuse) |

- The service picks the trigger model and id. It may coalesce deltas, and results can arrive **out of order**. Keep only the newest per direction, ordered by `source_event_id`. [DOC]
- `decision.item.create/delete` add or remove shared evidence without changing the voice context. [DOC ref]
- Needs the `api.decisions.write` permission. [DOC]
- Triggers only observe. Acting on one is your job. They are blind to untranscribed speech.
- No latency or trigger price was found.

---

## 13. What Realtime had and Live lacks

| Need | Live has | Emulation | Strength |
|---|---|---|---|
| Replace instructions | append only | `Stage 3 (rev 7) replaces all earlier stage guidance: ...`, plus app-side allowlist | soft, with a hard tool gate |
| Clean context reset | none | new session seeded through `input`; output gap while it starts | hard |
| Tool gating | none on voice | executor allowlist; responses `tools` update | **hard** |
| Force a tool | none on voice | app runs the tool itself and appends the result; responses mode can use `tool_choice:"required"` once delegated | hard for the work, soft for speech |
| Turn detection settings | `speech_eagerness`, fixed at start | prompt; input mute for push-to-talk | soft |
| Block reply until approved | none | local output gate until a check passes | hard for the listener, adds latency |
| Cancel response | none | local flush plus instruction | hard for the listener |
| Truncate history | none | "caller did not hear..." instruction | soft |
| Say exact text | fixture | local audio or fixture | hard |
| Trigger a reply | none | `commentary` or `instructions` | soft |
| Typed input | none | `thinking`: "The caller typed: ... Reply aloud now." [DOC] | soft |
| Turn events, item ids | none | section 14 | estimate |
| Text-only output | none | not available | - |

**Stage changes.** Do these in order: (1) switch the app allowlist atomically, (2) bump the revision so older results are dropped, (3) append the stage note at the next pause. Step 1 holds even if the model ignores step 3.

Forking keeps the original instructions and voice, so it is **not** a stage change. [DOC]

**Monitoring.** Default flow, with no added latency:

```
output transcript delta -> cheap local rules, then small model or trigger
   violation -> block related tool action -> flush locally -> instructions.append correction
```

The caller may have heard part of the violation. Only an output hold prevents that, and the hold delays **every** utterance by its length. Make it opt-in per stage.

**Audio with no transcript.** If output is above the speech floor for more than about 1.5 s with no transcript delta, raise `untranscribed_speech`. In strict stages, close the gate. This covers the 1.2 defect. Laughter also triggers it, hence the time threshold. [INFERRED]

---

## 14. Turn boundaries

The API has none. Three implementations exist:

| Source | Rule |
|---|---|
| OpenAI SDK `openai.lib.live.TranscriptGrouper` | separation 500 ms; assistant silence 2000 ms; backchannel at most 1000 ms, isolated by 2000 ms; acknowledgement word list [SDK] |
| LiveKit | 0.8 s audio gap; 2 s quiet fallback [3P] |
| pipecat | 0.8 s **wall-clock** timer that ignores `start_ms`/`end_ms` [3P] |

Recommended [INFERRED]: group on session-time `start_ms`/`end_ms`, use audio RMS for `assistant_started/stopped`, emit provisional turns fast (about 500 ms) and finalise late (about 2 s), and allow overlap. Mark every such event `estimated=True`.

---

## 15. Latency

### 15.1 Evidence

| Measurement | Value | Source and caveat |
|---|---|---|
| Time to first audio, 1.2 | 1.40 s | Artificial Analysis, via a secondary article; statistic type not stated [3P] |
| Turn-taking, `gpt-live-1` | 0.798 s | launch-thread post; which benchmark is not clear [3P F2] |
| Response, `gpt-live-1` | about 1.1 s median, P90 about 104 ms above it | Agora, phone app [3P] |
| Response, `gpt-live-1` | 1.513 s mean | cookbook run; includes a 400 ms playback reserve [DOC] |
| End of user turn -> `delegation.created` | 300-480 ms | cookbook run [DOC] |
| Same, 1.1 after interrupting a reading | 0.5-1.1 s | forum replays [3P F3] |
| `delegation.created` -> spoken ack | 1.3-1.4 s | cookbook run [DOC] |
| Barge-in to silence | about 1.4 s median | Agora, phone app [3P] |
| `session.close` -> `session.closed` | about 1.3 s | one developer [3P F2] |

These use different methods. **Do not compare rows.** No source gives latency per append channel, and OpenAI publishes none.

### 15.2 Cost of each steering action [INFERRED]

| Action | Added latency on normal turns |
|---|---|
| App-side tool gate, `thinking`, transcript monitor | none |
| `instructions` at next pause | none, but takes effect later |
| `instructions` now | none, but may cut speech |
| Local duck and flush | none; makes stopping faster |
| Client delegation | one app round trip on delegated turns only |
| Output hold for checking | hold length on **every** utterance |
| New session for a hard reset | connect plus start plus reseed |

### 15.3 Levers

Keep the uplink moving in 20-40 ms chunks; keep the playback buffer small; start read-only lookups speculatively from input transcripts; answer inside the acknowledgement delay; keep instant facts in `instructions`; use a low-effort or priority-tier backend and a persistent backend connection. [DOC/INFERRED] OpenAI recommends WebRTC even server to server. [DOC] A primary WebSocket is simpler and gives direct control of output audio.

### 15.4 Suggested default profile [INFERRED]

| Setting | Default | Why |
|---|---|---|
| Model | `gpt-live-1.2` | project choice |
| Transport | primary WebSocket, PCM 24 kHz | full control of playback |
| Delegation | `client`, ack delay 600 ms | hard tool gate; fast results skip the filler |
| Eagerness | `medium` | service default |
| Steering | `next_pause` | avoids cutting speech |
| Barge-in | duck at once, flush when confirmed | fast feel, keeps backchannels |
| Monitoring | parallel, no hold | zero added latency |
| Exact text | local audio | certain, interruptible by policy |
| Untranscribed-speech watchdog | on | covers the 1.2 defect |

Two alternative presets: **fast** (high eagerness, ack delay 0, monitors log only) and **strict** (low eagerness, output hold, exact text for sensitive stages). Eagerness is fixed at start, so a preset cannot be fully changed mid-call.

---

## 16. Lifecycle

### 16.1 Close

```
stop sending audio -> session.close -> keep reading -> session.closed -> close the socket
```

- The server may drain up to 10 s. [3P pipecat] Docs examples wait up to 15 s; stored sessions take longer. [DOC] **Use 15 s.**
- Close cancels queued backend work and rejects further commands. An active response may finish. [DOC]
- A socket that closes without `session.closed` leaves final usage **unconfirmed**. [DOC]

| `reason` | Reconnect? |
|---|---|
| `close_requested` | no |
| `expired` | yes, seeded new session |
| `content` | no; surface it |
| `remote_hangup` | no |
| `connection_lost` | yes, if the caller is still there |

(Reasons [SDK]; policy [INFERRED].)

### 16.2 Duration

`expires_at` is the authority. No numeric WebSocket or WebRTC maximum is documented. SIP allows 3 min of ringing and 2 h connected. [DOC] Rotate about 60 s before expiry, at a pause. [INFERRED]

### 16.3 Recovery

There is no resume on WebSocket. [DOC]

- **Seeded new session** (default): current rules and stage in `instructions`; recent turns in `input` (128 messages, 8,192 tokens); truncate assistant turns to what was **heard**. This also gives a true context correction. Do not replay a greeting.
- **Fork**: source needs `store:true` and a finalised recording; unavailable under zero data retention. Model, voice, instructions and eagerness cannot change. `audio.format` is not inherited; `store` is. An empty `session:{}` is valid. [DOC]
- Delegation ids from the old session are invalid. Append unfinished results with `null`.
- Re-apply mute and triggers.

### 16.4 Storage and standby

- `store:true` keeps a stereo WAV (left input, right output) for 30 days. It is the best offline check of missing frames. [DOC]
- Standby (`session.paused`, `session.resumed`) is WebRTC only. A WebSocket call bills as active throughout. [DOC]

---

## 17. Capability profile

```python
GPT_LIVE_1_2 = dict(
    provider="openai-live", model="gpt-live-1.2",
    full_duplex=True,
    replace_instructions=False,
    append_instructions=True,            # may interrupt speech; no quiet mode
    append_max_tokens=500,
    silent_context=True,                 # may leak into speech
    say_paraphrased=True,
    say_exact_server="fixture",          # <=30 s, input dropped, unverified live
    say_exact_prompted=False,            # best effort only
    voice_model_tools=False,
    delegation_modes=("client", "responses", "decisions"),
    delegation_mode_mutable=False,
    delegation_carries_task_text=False,
    tool_update_midsession="responses",  # client mode: app-owned, always possible
    cancel_generation=False,
    truncate_history=False,
    turn_gate=False,
    turn_detection_config=("speech_eagerness",),   # start only
    turn_events=False,                   # estimated client-side
    output_audio_timing=False,           # sideband only
    output_audio_may_drop=True,
    transcript_timing=True,
    transcript_complete=False,           # 1.2 defect, non-speech sounds
    server_monitors=("input_transcript", "output_transcript"),
    seed_history=dict(messages=128, tokens=8192, text_only=True),
    resume=False, fork=True,
    pause="webrtc",
    video_in="webrtc",
    input_must_be_continuous=True,
    voice_mutable=False,
)
```

---

## 18. Adapter design

### 18.1 Tasks

| Task | Duty |
|---|---|
| reader | parse, dispatch; **never** await tools or playback here |
| audio sender | clocked; inserts silence |
| command writer | ordered, non-audio commands |
| append scheduler | section 8.4 |
| playback ledger and gate | sections 10.1-10.3 |
| delegation runners | one task per delegation, with revision |
| watchdogs | start timeout, append ack timeout, untranscribed speech, expiry, stalled output |

A single socket writer lock is enough. Do not let a large fixture payload block audio for long.

### 18.2 States

`CONNECTING -> STARTING -> ACTIVE -> CLOSING -> CLOSED`, plus `FAILED`. `FIXTURE` is a flag inside `ACTIVE` that queues appends instead of sending them.

### 18.3 Delivery status of a steer

`queued -> sent -> acked -> observed`, or `rejected`, `timed_out`, `superseded`. Only `observed`, taken from the transcript, is evidence of behaviour.

### 18.4 Append splitting

500 tokens is the server's count, and the tokenizer is not stated. Estimate conservatively and cap near 400. Split facts on sentence boundaries. **Do not split one rule across two `instructions` appends**, because the model may act between them; reject it with a clear error instead. [INFERRED]

### 18.5 Parsing tolerance

Accept unknown event types and fields, null `code`, missing `client_event_id`, and transcript deltas arriving after a turn was finalised.

---

## 19. Fake server

### 19.1 Core

- Accept a WebSocket at `/v1/live/sessions`. Record headers. Text frames only.
- First message must be `session.start`. Otherwise send `error` and close.
- Reply with `session.started` holding resolved defaults (`voice: marin`, `speech_eagerness: medium`, `input: []`, `delegation: {"type":"client"}`, `store: false`) and `expires_at`.
- **Timeline:** `session_ms` advances with received input audio duration, not wall time. This exposes adapters that stop sending silence. [INFERRED model of documented behaviour]
- Emit `output_audio.delta` for each step of timeline in the session format. Zeros when quiet, a tone when "speaking".
- Emit output transcript deltas in 200 ms steps with a configurable lag.
- Keep a **ground-truth ledger** of generated audio and text, to assert the heard-text estimate.
- Use a virtual clock so tests run fast and repeatably.

### 19.2 Per command

| Command | Normal | Reject when |
|---|---|---|
| audio append | advance timeline | odd PCM length, bad base64, empty, burst over 5 s |
| any append | ack with times once the timeline passes the injection point | over 500 tokens; missing `delegation_id` key; unknown id; non-null id in responses mode; fixture active |
| `instructions` | ack; optionally interrupt current speech | as above |
| `commentary` | ack; then speak a scripted paraphrase | as above |
| `thinking` / `commentary` | cancel all pending automatic acks | - |
| `session.update` | merge; send full `session.updated` | delegation type change; any field except `delegation`, `triggers` |
| fixture | `playing`, output the audio, drop input, `played` | over 30 s, odd length, another active |
| mute / unmute | ack; treat input as silence, timeline still runs | - |
| `response.item.create` | silent on success | not responses mode; duplicate or unknown `call_id` |
| `response.create` | continue the response | not responses mode; outputs missing |
| `decision.create` | `decision.event` | missing or reused `event_id` |
| `session.close` | drain, error the pending appends, `session.closed` | later commands rejected |

The official code string is unknown for many rejections (section 7). Use placeholders such as `fake_append_too_long`, so tests cannot depend on them by accident.

### 19.3 Script API

```python
FakeLive(script=[
    on_start(greet="Hello, how can I help?"),
    on_input_speech(text="Book a table", then=delegate(offset_ms="now")),
    on_commentary(contains="7 PM", say="There is a table at seven."),
])
```

### 19.4 Fault list

| Fault | Adapter must |
|---|---|
| Slow or missing `session.started` | time out cleanly |
| `error` straight after upgrade | fail start, no hang |
| Quota or auth error | not reconnect |
| Append ack delayed or never sent | time out; keep the session |
| Instruction acked but ignored | report not observed; retry or fall back |
| Instruction cuts speech mid-word | recover; no duplicate turn |
| Yield delayed 1.4 s after barge-in | already be silent locally |
| Output frames missing during input speech | re-anchor; lower confidence |
| 8-11 s audio with no transcript | raise the watchdog |
| Transcript late, or after turn end | amend the right turn |
| Speech before `delegation.created` | not treat it as a result |
| Two overlapping delegations | route by id |
| Delegation never answered (tool timeout) | send a failure commentary |
| Stale result after a stage change | drop it |
| Verbal promise, no delegation | detect it |
| Empty `response.completed.output`; duplicate `response.completed` | use `output_item.done`; dedupe |
| `responses_validation_failed` after `session.updated` | mark the config bad; resend |
| Decision results out of order, or a refusal answer | keep newest; no crash |
| Fixture fails after `playing`, no `played` | time out |
| Moderation `error` mid-speech | stay connected |
| `session.closed` reason `content` | not reconnect |
| `usage_ratio` drops | re-assert state |
| `expired` | seeded new session |
| Socket drop without `session.closed` | mark usage unconfirmed; recover |
| Close drain of 10 s | wait for it |
| Unknown event, null code, no `client_event_id` | tolerate |

### 19.5 Limits of the fake

It proves protocol handling, ordering and policy. It cannot show whether the real model obeys, how fast it is, or whether my timeline model is right. Section 21 covers that.

---

## 20. How others integrate it

### LiveKit 1.9.7 (`livekit/plugins/openai`, core `llm/_realtime/gpt_live.py`)

Copy: queued pre-start commands with a cap; silence feeding; mute re-applied after reconnect; reseeding history; audio-based turn segmentation; delegation recovery; a warning that barge-in needs a client VAD; a 10 s timeout that marks a generated reply as refused.

Avoid:

- Default model is the deprecated `gpt-live-1`.
- Close timeout is 5 s, shorter than the reported 10 s drain, so final usage can be lost.
- Append acks are only logged.
- System messages become `instructions.append`, which can interrupt speech.
- Other context goes as one unsplit `thinking` append that can exceed 500 tokens.
- No `store`, `safety_identifier` or fixture support.
- Tools are rejected in client mode.

### pipecat 1.19.0 (`services/openai/live/`)

Copy: labelled transcript request; delta transcript for later delegations; append chunking (450 estimated tokens); always resolving a delegation, with a 120 s timeout.

Avoid:

- Default model is `gpt-live-1.1`.
- No automatic reconnect.
- Turn grouping uses wall time and ignores the supplied `start_ms`/`end_ms`.
- No local flush on barge-in.
- Client delegations are serialised.
- Opening instruction goes as `commentary`; docs advise a `developer` message in `input`.
- No `speech_eagerness` or trigger settings seen.

### openai-agents 0.30.0

No GPT-Live support in `agents/realtime`; only the transcription model name appears. The base SDK ships `TranscriptGrouper`.

### Shared gap

None of the three combines heard-text estimates, append verification, pause-aware instruction scheduling, stage-revisioned tool gating and an untranscribed-speech watchdog. That is the space easyv2v can fill. [INFERRED]

---

## 21. Live checks to run first

In priority order, on `gpt-live-1.2`:

1. Does `instructions.append` still interrupt speech, and how often is it followed? 30 or more trials per wording.
2. Barge-in yield time over the API; duck-then-flush versus model only.
3. Rate of missing output frames, by matching received audio against the stored recording.
4. How often the untranscribed-speech defect occurs, and whether shorter readings avoid it.
5. Is `fixture.play` enabled? Does its audio arrive as normal deltas? What are its error codes?
6. Does the session timeline follow input audio or wall time?
7. Ack-to-effect latency for each channel.
8. Can a sideband attach to a primary-WebSocket session?
9. Can delegations overlap in client mode?
10. `expires_at` minus start time.
11. Do appended rules survive compaction in detail?
12. Trigger latency and cost.
13. Real error codes for the unnamed rejections; WebSocket close codes.

---

## 22. Sources

Official guides, `https://developers.openai.com/api/docs/guides/`: `live-conversations.md`, `live-delegation.md`, `live-prompting.md`, `live-migration.md`, `decisions-voice.md`, `voice-websockets.md?api=live`, `voice-server-controls.md?api=live`, `voice-webrtc.md?api=live`, `voice-sip.md?api=live`, `voice-latency-cost.md?api=live`.

Official reference, `https://developers.openai.com/api/reference/resources/live/`: `primary-websocket.md`, `sideband-websocket.md`, `fork-websocket.md`. Model pages: `https://developers.openai.com/api/docs/models/gpt-live-1.2.md` (also `-1.1`, `-1`). Cookbook: `https://developers.openai.com/cookbook/examples/audio/voice_agent_evaluation`.

Forum:

- F1 append reliability: https://community.openai.com/t/important-feedback-improvements-for-gpt-live-1-api/1402227
- F2 launch thread and migration notes: https://community.openai.com/t/introducing-gpt-live-1-in-the-api/1396471
- F3 1.2 untranscribed speech: https://community.openai.com/t/gpt-live-1-2-speaks-untranscribed-improvised-audio-when-the-caller-interrupts-a-verbatim-reading-gpt-live-1-1-does-not/1443785
- F4 slow barge-in: https://community.openai.com/t/gpt-live-1-delayed-speech-cancellation-during-user-interruptions-1-5-2-seconds/1423664
- F5 missing output frames: https://community.openai.com/t/gpt-live-gpt-live-1-output-audio-frames-generated-and-recorded-but-not-delivered-to-the-client-websocket-and-webrtc/1410537

Benchmarks: B1 https://prod.agora.io/en/blog/openai-didnt-publish-gpt-lives-latency-so-we-measured-it ; Artificial Analysis figure via https://www.remio.ai/articles/gpt-live-1-2-latency-results-put-speed-in-focus

Integrations: https://docs.livekit.io/agents/models/realtime/plugins/gpt-live.md , https://docs.pipecat.ai/api-reference/server/services/s2s/openai-live.md , https://www.promptfoo.dev/docs/providers/openai-live/ , https://docs.litellm.ai/docs/live_sessions , https://vercel.com/docs/ai-gateway/modalities/realtime/gpt-live

SDK source read: the `openai` package, `openai/{types/live,resources/live,lib/live}`.
