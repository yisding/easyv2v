# 15. gemini-live-1 and gemini-live-duplex-1: wire-level reference

Research date 2026-12-25. Enough detail to write (1) a raw-WebSocket client adapter without the SDK and (2) an offline fake server.

## 0. How to read this

**Nothing here was tested against Google.** No API key existed. Every claim carries a tag:

| Tag | Meaning |
|---|---|
| **[SDK]** | Read in google-genai 3.12.0 source or generated types |
| **[SDK-RUN]** | I ran google-genai 3.12.0 against a local dummy WebSocket server and recorded the frames. Proves what the *client* sends and how it parses. Proves nothing about Google's server |
| **[DOC]** | Google docs, or Google's published discovery document (v1beta, revision 20261223) |
| **[3P]** | LiveKit / Pipecat source, GitHub issue, or forum post. Issue and PR pages were read through a summarising fetcher, so quotes are short and second-hand |
| **[INFERRED]** | My conclusion |

| Item | Version |
|---|---|
| google-genai (Python and JS) | 3.12.0, latest on PyPI/npm on the research date |
| livekit-agents / livekit-plugins-google | 1.9.7, repo HEAD `a1e3c41` (2026-12-24) |
| pipecat-ai | 1.19.0 |
| google-gemini/gemini-live-api-examples | HEAD `de12a6f` (2026-12-23) |
| Docs | `https://aistudio.google.com/docs/...md`, fetched 2026-12-25 |
| Discovery | `https://generativelanguage.googleapis.com/$discovery/rest?version=v1beta` |

Names: **Bidi** = classic `BidiGenerateContent`. **LI** = Live Interactions API.

Machine-readable schemas: the discovery document fully describes the Bidi messages. Google's public OpenAPI file (`https://ai.google.dev/static/api/interactions.openapi.json`) has **no live path and no live events** (checked: 221 schemas, none for `input`, `output.audio.*` etc.). For LI, the SDK types and the prose docs are the only sources.

---

## 1. Decision summary

### 1.1 Which model is on which surface [DOC]

| | Bidi | LI over WebSocket | LI over WebRTC |
|---|---|---|---|
| gemini-live-1 | yes | yes (v1beta) | yes |
| gemini-live-duplex-1 | **no** | yes (v1beta) | yes (docs recommend it) |

### 1.2 Recommendation [INFERRED]

1. **gemini-live-1: use Bidi by default**, `thinkingLevel` MINIMAL.
2. **gemini-live-duplex-1: use LI over WebSocket.** There is no alternative server-side surface.
3. **Do not force both into one wire adapter.** Build one provider interface with two codecs. Write the LI codec with a per-model capability profile, so gemini-live-1 can later run on it as an experimental option.

Why Bidi for gemini-live-1, given the steerability/latency goal:

| Need | Bidi | LI |
|---|---|---|
| Silent mid-session note | Documented: `clientContent` + `turnComplete:false` | `input.mode:"silent"` exists only in SDK types. Docs never mention it |
| Control over when a tool result is spoken | Documented: `scheduling` INTERRUPT / WHEN_IDLE / SILENT (MINIMAL only) | No such field |
| Progress results from a long tool | `willContinue` | No such field |
| Know a tool call was cancelled | `toolCallCancellation` (BLOCKING tools only) | No event |
| Instruction and tool replacement | Documented `contextUpdate` | Documented `interaction.update` |
| 8 kHz telephony input | Documented | 16 kHz documented default; other rates unverified |
| "User stopped talking" hint under server VAD | `audioStreamEnd` | `input.audio.stop` is documented for mute, not as an endpoint hint |
| Production use by frameworks | LiveKit, Pipecat | Docs tell partner integrations to use Bidi |
| Stability | v1beta, long-standing | SDK warns "experimental" on every connect |

What Bidi costs for gemini-live-1: no assistant history at session start, handle-based resumption, 120 s inactivity close, no event IDs. LI is better at all four.

**Revisit if** a live test shows `input.mode` = `silent` / `queue` / `immediate` works on gemini-live-1. LI would then match Bidi on most steering, with a better lifecycle, and one codec could serve both models.

### 1.3 The three findings most likely to change the design

1. **Tools versus tool scheduling may conflict on gemini-live-1.** Docs: tools work at MINIMAL, and `scheduling` / `BLOCKING` work *only* at MINIMAL. LiveKit's shipped code warns the opposite about calling: gemini-live-1 "calls tools only with thinking_level LOW, MEDIUM or HIGH; at MINIMAL (or unset) it answers without them" [3P]. If LiveKit is right, no setting gives both reliable tool calls and tool-result scheduling. **This is the first thing to test live.**
2. **Duplex tool use has two reproduced bugs** [3P]: action commands produced 0 function calls in 10 of 10 trials while the model claimed success (python-genai #3577), and the model spoke invented steps while holding the real result (#3589). Google staff said both were reproduced. Do not rely on duplex for side effects or facts without client-side checks.
3. **Duplex instructions are frozen.** The server refuses a mid-session `system_instruction` update with an `error` and keeps the socket open [DOC, 3P live test]. There is also no mid-session text input. Steering duplex means: strong setup prompt, tool swaps, tool results, or a new seeded session.

---

## 2. LI: connection

### 2.1 REST calls [DOC + SDK]

Base `https://generativelanguage.googleapis.com/v1beta`. Pin `v1beta`; the SDK default `v1` gives 404.

| Call | Body → response |
|---|---|
| `POST /interactions` | Same fields as `interaction.create` (§3.1) → `{"id": "..."}`. Needs an API key |
| `POST /interactions/{id}/auth_tokens` | `{"expire_time": RFC3339?}` → `{"auth_token":"auth_tokens/<64 hex>","expires_at":...}`. Default 30 min, max 20 h. Reusable, for this interaction only |
| `DELETE /interactions/{id}/auth_tokens/{token}` | Revokes |
| `POST /interactions/{id}:webrtc` | `{"offer_sdp"}` → `{"answer_sdp"}`; events travel on a DataChannel named `events` |
| `POST /interactions/{id}/cancel`, `GET`, `DELETE` | Lifecycle |

### 2.2 WebSocket

`wss://generativelanguage.googleapis.com/v1beta/interactions/live` [DOC, SDK-RUN path]

| Header | Notes |
|---|---|
| `x-goog-api-key` | API key **or** `auth_tokens/...`. With a token, drop `Authorization` [SDK] |
| `api-revision: 2026-05-20` | The SDK always sends it [SDK-RUN]. Whether it is required is unknown; send it |
| `x-goog-user-project` | Optional [SDK] |

Browsers use `?auth_token=...` [DOC]. Vertex is rejected by the SDK.

A token session cannot send `interaction.update` (PERMISSION_DENIED) [DOC]. Run easyv2v's server leg with the API key.

### 2.3 Handshake

Two options. The first client frame must be one of:

**A. Create on the socket** (documented; LiveKit does this; saves one REST round trip)
```json
{"event_type":"interaction.create","model":"models/gemini-live-duplex-1","store":false,
 "system_instruction":"...","tools":[...],"generation_config":{...}}
```
→ `{"event_type":"interaction.created","interaction_id":"int_..."}`

**B. Attach to an existing interaction** (REST create first, or a reconnect)
```json
{"event_type":"interaction.connect","id":"int_..."}
```
→ `{"event_type":"interaction.connected"}` (carries no id)

- `model` appears with the `models/` prefix (LiveKit) and without (docs). Accept both in the fake.
- The SDK does **not** wait for `connected` before returning [SDK-RUN: it sent `input` straight after `connect`]. LiveKit waits up to 10 s for `created` and drops earlier audio. **Wait for the ack**, and buffer early audio within a bound.
- SDK connect timeout: 30 s.

**Recommended:** A for the first connection, B for reconnects.

### 2.4 Framing

- JSON text frames, one event per frame, compact separators [SDK-RUN].
- A server frame may also be `{"events":[...]}`, and may arrive as **binary UTF-8**. The SDK unpacked both in my run. The decoder must handle all four combinations.
- Every event has a non-empty `event_type`. An empty batch is invalid [SDK].
- Unknown event types must be ignored. The SDK passes them through as untyped objects.
- SDK docstrings mention sequence numbers (`next_output_seq_num`, ...). They are not in the public types; do not depend on them.

---

## 3. LI: client events

**D** = documented. **S** = only in SDK types.

### 3.1 `interaction.create`

| Field | Type | Status | Notes |
|---|---|---|---|
| `model` | str | D | |
| `store` | bool | D | Must be `false` |
| `system_instruction` | str | D | |
| `tools` | [Tool] | D | §3.5 |
| `generation_config` | object | D | §3.4 |
| `input` | str, Content, [Content] or [Step] | D | With `input_mode:"silent"` it seeds context without a reply |
| `input_mode` | `"immediate"` \| `"silent"` | D for `silent` | |
| `previous_interaction_id` | str | D: not supported live | |

Seed history as steps (LiveKit's shape):
```json
"input":[
 {"type":"user_input","content":[{"type":"text","text":"..."}]},
 {"type":"model_output","content":[{"type":"text","text":"..."}]},
 {"type":"function_call","id":"c1","name":"f","arguments":{}},
 {"type":"function_result","call_id":"c1","name":"f","is_error":false,"result":{}}],
"input_mode":"silent"
```

### 3.2 Session control

| Event | Fields | Behaviour |
|---|---|---|
| `interaction.connect` | `id`; `background` bool (S) | Attach |
| `interaction.update` | `system_instruction` str; `tools` [Tool] | Omitted = unchanged. `""` clears instructions. `[]` clears tools. A non-empty list **replaces all** tools. **No ack is sent on success** [3P live test]. A refusal arrives as `error` with the socket open |
| `interaction.complete` | none | Finish; wait for `interaction.completed` |
| `interaction.cancel` | none | **Ends the whole interaction.** Not a "stop speaking" command |
| `interaction.disconnect` | none | Detach; the interaction survives (§5) |

`interaction.update` acceptance:

| | gemini-live-1 | gemini-live-duplex-1 |
|---|---|---|
| `system_instruction` | yes | **no**: "Mid-session system_instruction updates are not supported for this model." [3P] |
| Custom function tools | yes. Above minimal thinking, only if ≥1 custom function was declared at creation; otherwise later tools are ignored | yes: add, remove and replace each worked in LiveKit's live probes [3P] |
| `google_search` | documented | adding it is refused: "This mid-session tools update is not supported for this model." [3P] |
| Auth | API key only | API key only |

Not tested by anyone I found: an update while a tool call is pending, and how fast an update lands mid-sentence.

### 3.3 Media, text, tools

| Event | Fields | Models | Status |
|---|---|---|---|
| `input` | `content` [Content]; `mode` `"queue"`\|`"immediate"`\|`"silent"` | live-1 only | event D; **`mode` S** |
| `input.audio.append` | `data` base64 | both | D |
| `input.audio.activity_start` | none | live-1, WebSocket, manual VAD | D |
| `input.audio.activity_end` | none | same; triggers the reply | D |
| `input.audio.stop` | none | live-1: pause ingestion, no reply. Avoid on duplex, which needs continuous audio | D |
| `input.video.append` | `mime_type` `"image/jpeg"`, `data`, `stream_id?` | both; ≤1 FPS, faster frames dropped silently | D |
| `function_result` | `call_id`, `name`, `is_error` bool, `result` JSON (use an object) | both | D |

Captured frames [SDK-RUN]:
```json
{"event_type":"input","content":[{"type":"text","text":"note"}],"mode":"silent"}
{"event_type":"input.audio.append","data":"AAAA"}
{"event_type":"interaction.update","tools":[]}
{"event_type":"function_result","call_id":"c","name":"f","is_error":false,"result":{"a":1}}
```

Without `mode`, `input` is a discrete user turn that gets a reply [DOC]. Whether it interrupts speech in progress is not documented; the SDK docstring for `output.interrupted` says "by user speech or an immediate input".

### 3.4 `generation_config`

| Field | live-1 | duplex |
|---|---|---|
| `thinking_level` (lowercase) | `minimal` (default), `low`, `medium`, `high` | `low`, `medium` (default), `high`. `minimal` → INVALID_ARGUMENT |
| `speech_config` | `[{"voice":"Fola","language":"en-US"}]`. **Always send an array.** Docs also show a flat object; Google's own sample and LiveKit say the array is required | same; English-optimised |
| `audio_config.input_stream` | `"audio/pcm;rate=16000"` (default) | 16 kHz only |
| `audio_config.vad_mode` | `auto` \| `manual` | auto only |
| `audio_config.start_of_speech_sensitivity`, `end_of_speech_sensitivity` | `high` \| `low` | rejected |
| `audio_config.prefix_padding_ms`, `silence_duration_ms` | int | rejected |
| `audio_config.activity_handling` | `start_of_activity_interrupts` \| `no_interruption`. Documented, **missing from the SDK type** | rejected |

- Auto-VAD tuning fields plus `vad_mode:"manual"` → INVALID_ARGUMENT [DOC].
- `tool_choice`, `transcription_config`, `proactivity_config`, `max_output_tokens`, `seed` exist in SDK types but are not documented for live. Treat as unsupported.
- Transcripts need no setting; docs say they are always streamed.

### 3.5 Tools

```json
{"type":"function","name":"get_order","description":"...","parameters":{"type":"object","properties":{},"required":[]}}
{"type":"google_search"}
```

Docs say explicit BLOCKING works on LI for live-1 at minimal thinking, but neither the SDK type nor the OpenAPI `Function` schema has a `behavior` field. Assume LI tools are always non-blocking.

---

## 4. LI: server events

| Event | Fields | Notes |
|---|---|---|
| `interaction.created` | `interaction_id` | Reply to `create` |
| `interaction.connected` | none | Reply to `connect` |
| `interaction.status_update` | `interaction_id`, `status`, `usage?`, `event_id?`, `continuation_token?` (S) | Documented statuses: `in_progress`, `requires_action`, `idle`, `completed`, `failed`, `cancelled`. SDK adds `incomplete`, `budget_exceeded`, `queued`, `requires_continuation` |
| `interaction.requires_reconnection` | none | Then a clean close, code 1000 |
| `interaction.completed` | `status?` `{code,message,details}`, `usage?`, `created?`, `updated?` | Terminal |
| `interaction.cancelled` | `usage?` | Terminal. Also accept `interaction.canceled` |
| `output.audio.start` | `mime_type` `"audio/pcm;rate=24000"`, `stream_id` `"out_0"` | **Not re-sent after a warm reconnect** |
| `output.audio.append` | `data`, `stream_id?` | |
| `output.audio.stop` | `stream_id` | Ends a stream, not necessarily the whole turn |
| `output.transcript.start` | `transcript_id`, `source` `user`\|`model`, `stream_id?` | `source:user` is the nearest thing to a speech-started event. Compare case-insensitively |
| `output.transcript.delta` | `transcript_id`, `text`, `transcription_type` `final`\|`interim` | Final text is incremental. An interim replaces the tail; `""` clears it |
| `output.transcript.stop` | `transcript_id` | |
| `output.interrupted` | none | **live-1 only, never on duplex** |
| `function_call` | `call_id`, `name`, `arguments` **object** | LiveKit also tolerates a missing `arguments` and de-duplicates repeated `call_id` |
| `step.start` / `step.delta` / `step.stop` | `index`, `step` / `delta` / `usage?` | Informational; may echo user input. Ignore |
| `media.standby` / `media.active` | `reason` | Opt-in, WebRTC only for now |
| `usage_update` | shape undocumented | live-1 only. Not in the SDK union. Google's sample reads `event.usage ?? event` |
| `error` | `error:{code,message}`, `event_id?` | `code` documented as a string. LiveKit also handles integers and a `status` string |

**No LI event exists for:** update accepted, tool call cancelled, playback position, response id, speech-start VAD.

**Turn end on live-1:** `output.audio.stop`, then `status_update` with `idle` [DOC]. Above minimal thinking, several spoken segments can precede `idle`.
**Turn end on duplex:** there is none. Audio is continuous; infer from transcripts and signal level.

**Usage** (`usage`): `total_input_tokens`, `total_output_tokens`, `total_thought_tokens`, `total_cached_tokens`, `total_tool_use_tokens`, `total_tokens`, `*_by_modality` `[{modality,tokens}]`, `total_audio_seconds`, `total_audio_video_seconds`, `total_standby_seconds`. On duplex it is cumulative, on `status_update` about every 15 s.

---

## 5. LI: lifecycle

| | live-1 | duplex |
|---|---|---|
| Fixed session cap | none; context compacts automatically | none |
| Socket drain | ≤60 min, often sooner | same |
| Idle while attached | model stream suspends, resumes on input | ends at **60 s** |
| Detached | state kept 1 h | ends at **60 s** |
| Maximum state age | 24 h | 24 h |
| Survives a host restart | no | no |

**Planned reconnect** [DOC]: receive `interaction.requires_reconnection` → old socket closes 1000 → open a new socket → `interaction.connect` with the same id → `interaction.connected`. One client per id, so close the old leg first. Do not wait for a new `output.audio.start`; keep the previous format.

**Unplanned drop**: docs allow the same-id connect. LiveKit never does this; it creates a **new interaction seeded with text history**. Recommended order [INFERRED]: same-id connect first (duplex: well under 60 s), then a seeded rollover on NOT_FOUND or a second failure.

**Unknown:** whether the server replays output missed during the gap. Assume it does not.

**Error handling, LiveKit's rules** [3P, developed against a fake socket]:

| When | Condition | Action |
|---|---|---|
| Handshake | HTTP 401 / 403 / 404 | fatal |
| Before `created` | INVALID_ARGUMENT, UNAUTHENTICATED, PERMISSION_DENIED, NOT_FOUND, FAILED_PRECONDITION (400/401/403/404; rpc 3, 5, 7, 9, 16) | fatal |
| After `created` | auth errors | fatal |
| After `created` | any other `error` | one request was refused; continue |
| Close 1008; 1002, 1003, 1009, 1010 | | fatal |
| Close 1007 | before `created` fatal; after, retry with a new interaction | |
| Quota | HTTP 429, close 1011, or `error` with `rate_limit_exceeded` / `quota_exceeded` / `too_many_requests` | back off |
| Retry counter | resets only after 10 s of stable interaction | |

---

## 6. Duplex specifics

### 6.1 Audio contract

- Input: 16 kHz s16le mono. The model processes 200 ms frames [DOC].
- **Send audio all the time**, including during tools and mute. When there is no caller audio, send zeros every 100–500 ms: 3200 zero bytes per 100 ms [DOC]. LiveKit fills after 200 ms without audio. Without it the model stalls or the session ends at 60 s.
- Output: continuous 24 kHz stream **including silence**, delivered 2–3 s faster than real time [DOC].
- Keep the playback buffer near 250 ms [DOC]. A deep buffer is the main cause of slow barge-in, because no flush signal exists.
- Signal gate: digital zeros at first, then faint noise up to RMS 0.0007 between turns (LiveKit, stated as measured). Use a fixed threshold just above that; an adaptive gate latched onto the zeros and treated the whole call as one reply [3P].

### 6.2 Interruption

There is no `output.interrupted`. The model hears overlap and yields in its own stream, possibly mid-sentence. Docs say not to hard-cut playback on client VAD, because backchannels and overlap are normal. Active tools persist through barge-in and cannot be cancelled.

### 6.3 Steering available

| Mechanism | When | Strength |
|---|---|---|
| `system_instruction` | creation only | native |
| Silent history seeding | creation only | native |
| Backchannel / interruption prompt blocks | creation only | advisory |
| Replace function tools | any time | native |
| Text in a tool result | only when a call is open | advisory |
| New seeded interaction | any time | emulated; audible gap |

**Not available:** text turns, instruction updates, manual VAD, VAD tuning, tool scheduling, tool choice, response cancel.

Google's prompt blocks go after the persona, separated by a blank line, backchannel block first [DOC]:

> Model backchannel frequency: LOW.
> - Do not emit mid-turn backchannels (e.g., "mm-hmm", "yeah", "right") while the user is speaking; remain completely silent until the user finishes their turn (unless explicitly asked to echo or confirm).

> Model backchannel frequency: HIGH.
> - Actively emit ultra-brief (1-3 words, <= 800ms), context-relevant verbal backchannels (e.g., "mm-hmm", "yeah", "got it", "oh nice") at natural clause boundaries while the user is speaking without spilling over into multi-word sentences or hijacking the floor.

> Model interruption frequency: LOW.
> - Never interrupt the user mid-turn, finish their sentences, or chime in during pauses or stalls—even if they state a factual error, planning contradiction, or safety hazard. Always wait until the user completely finishes their turn before responding (unless the user explicitly instructs you to interrupt or count down together).

> Model interruption frequency: HIGH.
> - Engage as an active, collaborative partner while the user is speaking: proactively chime in to flag factual, math, scheduling, or safety issues early, help finish a stalled word, offer brief encouragement, or join countdowns and unison phrases.

Presets (backchannel/interruption): warm listener HIGH/LOW, coach HIGH/HIGH, quiet LOW/LOW, balanced = omit both.

**Greeting first:** put it in `system_instruction` and start streaming silence. Seeding does not trigger speech.

### 6.4 Tools

- Same `function_call` / `function_result` events, always asynchronous.
- Keep tools under 15–20 s; beyond that expect filler or invented results [DOC].
- Reproduced failures: §10.
- No silent result delivery: any `function_result` may be spoken about.

### 6.5 Limits and price [DOC]

| | Free | Paid tiers |
|---|---|---|
| Concurrent sessions | 1 | 10 / 25 / 50 |
| RPM | 5 (5 per day) | 10 / 25 / 50 |
| TPM | 65k | 200K / 1M / 2M |

$0.09/min audio, $0.105/min with video, plus thinking tokens at $1.50 / $7.50 per 1M in/out. **Silence is billed**, so end sessions with `interaction.complete`.

---

## 7. Bidi for gemini-live-1

### 7.1 Connection

`wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent`, with `x-goog-api-key` (or `?key=`).

Ephemeral tokens (`POST /v1beta/auth_tokens`; default 1 use, 30 min, new session within 1 min) must use the method `BidiGenerateContentConstrained?access_token=...`. A token on the normal method → 1008 [DOC].

### 7.2 Framing and casing

- One JSON object per frame with **exactly one** top-level message key. The client sends text; the server may send **binary UTF-8 JSON**, so accept both.
- Send camelCase. The SDK really sends a **mix of camelCase and snake_case** (`client_content`, `realtime_input`, `tool_response`, `parameters_json_schema`) [SDK-RUN], so the server accepts both and a fake used with the SDK must too. Server frames are camelCase.

### 7.3 Setup (first frame)

```json
{"setup":{
  "model":"models/gemini-live-1",
  "generationConfig":{
    "responseModalities":["AUDIO"],
    "speechConfig":{"voiceConfig":{"prebuiltVoiceConfig":{"voiceName":"Fola"}}},
    "thinkingConfig":{"thinkingLevel":"MINIMAL"}},
  "systemInstruction":{"parts":[{"text":"..."}]},
  "tools":[{"functionDeclarations":[{"name":"f","description":"...","parametersJsonSchema":{"type":"object","properties":{}},"behavior":"NON_BLOCKING"}]}],
  "realtimeInputConfig":{
    "automaticActivityDetection":{"disabled":false,"startOfSpeechSensitivity":"START_SENSITIVITY_HIGH","endOfSpeechSensitivity":"END_SENSITIVITY_HIGH","prefixPaddingMs":100,"silenceDurationMs":500},
    "activityHandling":"START_OF_ACTIVITY_INTERRUPTS"},
  "inputAudioTranscription":{},"outputAudioTranscription":{},
  "sessionResumption":{},
  "contextWindowCompression":{"slidingWindow":{}}}}
```
→ `{"setupComplete":{}}` (may include `sessionId`). Send nothing else first.

| Setting | gemini-live-1 |
|---|---|
| `thinkingLevel` | MINIMAL (default) / LOW / MEDIUM / HIGH, **uppercase**; lowercase → 1007. XHIGH rejected |
| `thinkingBudget` | rejected, 1007 on connect |
| `historyConfig`, `role:"model"` turns | rejected |
| `proactiveAudio:false`, `enableAffectiveDialog`, `sessionResumption.transparent:true`, File URIs | rejected |
| `includeThoughts` | accepted, ignored |
| `behavior:"BLOCKING"` above MINIMAL | error |
| `behavior` default | NON_BLOCKING |
| `turnCoverage` default | `TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO` |

Always set both transcriptions, `sessionResumption` and `contextWindowCompression`. Without compression the session is limited to 15 min of audio.

**Changeable later:** `systemInstruction` and `tools` through `contextUpdate`. Everything else is fixed for the connection. Resuming may change config except the model [DOC].

### 7.4 Client messages

| Message | Shape | Effect |
|---|---|---|
| Audio | `{"realtimeInput":{"audio":{"data":b64,"mimeType":"audio/pcm;rate=16000"}}}` | Any declared rate; 16 kHz native. 20–40 ms chunks |
| Text | `{"realtimeInput":{"text":"..."}}` | Live text; gets a reply. LiveKit uses this to request a reply on live-1 |
| Video | `{"realtimeInput":{"video":{"data":b64,"mimeType":"image/jpeg"}}}` | |
| Manual VAD | `{"realtimeInput":{"activityStart":{}}}` / `{"activityEnd":{}}` | **Only when auto VAD is disabled.** Start interrupts; end triggers the reply with no added wait |
| Stream end | `{"realtimeInput":{"audioStreamEnd":true}}` | **Only when auto VAD is enabled.** Immediate end-of-turn hint |
| Turn | `{"clientContent":{"turns":[{"role":"user","parts":[{"text":"..."}]}],"turnComplete":true}}` | Starts a reply and interrupts current generation |
| Silent note | same, `"turnComplete":false` | "Append background context without ... triggering a turn" |
| Tool result | `{"toolResponse":{"functionResponses":[{"id","name","response":{},"scheduling":"SILENT","willContinue":false}]}}` | §7.5 |
| Update | `{"contextUpdate":{"systemInstruction":{"parts":[{"text":"..."}]},"tools":{"tools":[...]}}}` | Replaces. Note the **nested** `tools.tools`. `{"tools":{"tools":[]}}` clears [SDK-RUN shape] |

`realtimeInput` streams are concurrent and **unordered relative to each other and to `clientContent`** [DOC]. Do not rely on a note landing before audio sent just after it.

**Is `contextUpdate` real for gemini-live-1?** Evidence for: the session-management guide, the capabilities table, and the discovery document ("If set, overrides `BidiGenerateContentSetup.system_instruction`"). Evidence against: the Live API reference page omits it and says config cannot change, and LiveKit does not enable it for this model and lists it as unverified. I judge it **probably works**. Send it by default, have a fallback, test it early. Notes:
- No ack exists.
- Above MINIMAL, declare ≥1 custom function at setup or later tools are ignored.
- It invalidates the prefix cache, so the next turn may be slower and costs more.
- After resuming a handle, **send the current instructions and tools again**. LiveKit does so for models where it uses `contextUpdate`, because the handle restores the config the session was created with.

**Does a `turnComplete:false` note interrupt speech?** The guide says it does not trigger a turn. The API reference says any `clientContent` interrupts generation. Until tested, hold non-urgent notes until the model is idle.

### 7.5 Tool-result scheduling (MINIMAL + NON_BLOCKING only)

| Value | Effect |
|---|---|
| `INTERRUPT` | Stop and speak about it now |
| `WHEN_IDLE` (default) | Speak after the current output |
| `SILENT` | Keep it for later |

`willContinue:true` means more results will follow for the same call. **Above MINIMAL, any `scheduling` value closes the session with 1007** [3P; docs say "returns an error"]. The adapter must strip it there.

### 7.6 Server messages

Each frame may have `usageMetadata` plus one of:

| Key | Contents |
|---|---|
| `setupComplete` | `{}` |
| `serverContent` | below |
| `toolCall` | `{"functionCalls":[{"id","name","args":{}}]}` |
| `toolCallCancellation` | `{"ids":[...]}`; only for BLOCKING tools at MINIMAL |
| `goAway` | `{"timeLeft":"50s"}` |
| `sessionResumptionUpdate` | `{"newHandle":"...","resumable":true}`; handle empty when not resumable |
| `voiceActivity` | VAD event; do not depend on it |

`serverContent` fields, **several of which can share one frame**: `modelTurn.parts[].inlineData{mimeType,data}`, `generationComplete`, `turnComplete`, `interrupted`, `interactionStatus` (`IN_PROGRESS`, `REQUIRES_ACTION`, `IDLE`), `turnCompleteReason`, `waitingForInput`, `inputTranscription{text,languageCode}`, `interimInputTranscription`, `outputTranscription{text}`, `groundingMetadata`.

### 7.7 Ordering

```
normal       audio/outputTranscription... → generationComplete → turnComplete
barge-in     audio... → interrupted → turnComplete          (no generationComplete)
             the answer may follow `interrupted` in the SAME server turn [3P]
tool         toolCall → (client) toolResponse → audio... → generationComplete → turnComplete
             the call can arrive mid-sentence; the rest follows the result [3P]
thinking     filler audio → generationComplete → [turnComplete + IN_PROGRESS] → answer → turnComplete + IDLE
```

- The last `outputTranscription` precedes `generationComplete` / `interrupted`. LiveKit still guards against late transcript fragments.
- `inputTranscription` has **no guaranteed order**. It can arrive after the reply starts.
- `turnComplete` waits for assumed real-time playback, so it is late. Use `generationComplete` for "all audio received".
- `interactionStatus`: the API reference and guides say it always comes with `turnComplete`; Google's own coding skill says it is not populated on gemini-live-1. Rule: **if present, wait for IDLE; if absent, `turnComplete` means idle.**
- On `interrupted`, flush playback at once.

### 7.8 Audio

- Output 24 kHz s16le mono, faster than real time. Drop a leading all-zero chunk of ≤4 bytes.
- Manual VAD: ≥300 ms pre-roll [DOC]; use a client VAD silence threshold of ≥500 ms before sending `activityEnd` [DOC].
- Default end-of-speech silence ~800 ms; recommended 500–800 ms [DOC]. This is the largest latency setting.

### 7.9 Lifetime and resumption [DOC]

| Item | Value |
|---|---|
| Connection | ~60 min on live-1 (GoAway ~57 min). One API page still says ~10 min, so obey `goAway.timeLeft`, never a constant |
| Inactivity | **120 s without client messages → 1008**, no `goAway`. WebSocket pings do not count. Stream silence |
| Resumption state | 1 h disconnected, 24 h total, lost on host restart |
| Model tokens | 131,072 in / 65,536 out |
| Concurrent sessions | 5 free; 100 / 250 / 1000 paid |
| Price | $3 in / $12 out per 1M audio tokens |

Rollover: keep the newest `newHandle` with `resumable:true`. On `goAway`, wait for a safe point (no open tool call, model idle), then reconnect with `sessionResumption.handle`, resend instructions and tools, and flush buffered mic audio.

If the handle fails, **assistant history cannot be restored on Bidi**: model turns are rejected. Emulate by putting a transcript summary in `systemInstruction` or in one user-role note.

### 7.10 Close codes [DOC]

| Code | Meaning | Action |
|---|---|---|
| 1000 | normal | |
| 1006 | transport lost | resume |
| 1007 | INVALID_ARGUMENT / FAILED_PRECONDITION | fix the request. During setup: fatal. Later: resume once without the offending message |
| 1008 | auth, unsupported model, inactivity, duplicate handle, ignored GoAway | read the reason. Inactivity: resume. Otherwise fatal |
| 1011 | 429 / 500 / 503 / 504 | back off, resume |

---

## 8. Steering matrix

Strength: **enforced** (client guarantees it), **native** (provider mechanism, model follows), **emulated**, **advisory** (prompt only), **none**.
Latency costs are reasoned from the protocol, not measured.

| Need | live-1 / Bidi | live-1 / LI | duplex / LI |
|---|---|---|---|
| Replace instructions | native: `contextUpdate`. Cache miss on the next turn | native: `interaction.update` | none mid-session. Emulated: new seeded interaction, costs a reconnect |
| Append instructions | emulated: full resend, or silent note (advisory) | same | none |
| Silent fact | native: `turnComplete:false` | unverified: `mode:"silent"` | none; rollover only |
| Behavioural nudge | advisory: silent note tagged as a director note | advisory; unverified mode | none, except text inside an open tool result |
| Speak now, own words | native: `realtimeInput.text` or a completed turn. One generation of latency | native: `input` | none. At start: prompt + silence |
| Speak exact words | advisory "say exactly". **Enforced only with separate TTS** | same | same; TTS over a live stream collides, so gate model audio |
| Stop speech | enforced: stop playback and drop audio until the turn ends. Server side: `activityStart`, manual VAD only | enforced locally; `activity_start` in manual mode | enforced locally only. The model believes it was heard |
| Correct what was said | emulated: stop, then a note with the heard text + a new turn. No truncate | same | none |
| Per-stage tools | native: `contextUpdate.tools` | native: `interaction.update` | native: function tools only |
| Tool gating | **enforced**: client refuses the call and returns an error result | same | same, and **necessary** |
| Turn gating | native: manual VAD | native: manual VAD, WebSocket | none |
| Tool-result timing | native at MINIMAL; none above | none | none |
| What was heard | emulated: playback clock + `outputTranscription` | emulated: playback clock + transcript | emulated, less precise |
| Session rollover | native: handle. Fallback loses assistant turns | native: same id. Fallback: full seeded history | native within 60 s. Fallback: seeded history |

Consequences:

- **No provider surface offers response cancel, truncate or exact speech.** "Stop" is always a client playback gate.
- Under Bidi auto VAD there is **no documented way to stop server generation silently**. A completed text turn interrupts but also asks for a reply.
- After a local stop, the server may believe the user heard everything. Add the heard text in the next note.
- Client-side tool refusal is the only guarantee. Tool swaps have no ack, so calls made under the old list can arrive after an update.

---

## 9. Suggested defaults [INFERRED]

| Setting | Default | Reason |
|---|---|---|
| Model | gemini-live-1 on Bidi | Most steering at low latency |
| Thinking | MINIMAL | Lowest latency; keeps scheduling and BLOCKING. Flip to LOW if the tool test fails (§1.3) |
| VAD | auto, 500 ms silence, high end sensitivity | Lower end of Google's range |
| Interruptions | on | |
| Tools | NON_BLOCKING, WHEN_IDLE | Provider defaults |
| Notes | sent when idle, coalesced | Avoids the possible interruption |
| Instruction replacement | on stage change only | Cache cost |
| Duplex | opt-in, thinking `low` | Conversational feel, weak steering |

**Capability profile per (model, surface):** `mutable_instructions`, `mutable_tools`, `silent_note`, `text_turn`, `manual_vad`, `tool_scheduling`, `tool_cancellation`, `interrupted_event`, `turn_end_event`, `needs_continuous_audio`, `history_seed` (`none` / `full`), `resume` (`handle` / `same_id`), `update_ack` (false everywhere). Some depend on thinking level, so compute the profile **from the resolved config, not the model name**.

A steering call should return what really happened (`sent`, `queued`, `emulated`, `unsupported`). Never report `applied`: neither surface confirms it.

---

## 10. Known problems

| Problem | Source | Client response |
|---|---|---|
| Duplex: 0 function calls in 10/10 direct action commands; model says it did them. gemini-live-1 handled the same audio correctly | python-genai #3577, reproduced by Google 2026-12-18 | Never treat speech as proof of an action |
| Duplex: result returned in ~1 ms, model filled 10–15 s, then spoke invented steps | python-genai #3589, reproduced 2026-12-22 | Do not use for scripted facts |
| live-1 Bidi: voice becomes unintelligible mid-session; output transcript stops after the first words; no error | forum 217351, 18–24 Dec | Watchdog: audio flowing with no transcript → roll over |
| live-1: tool call mid-sentence splits speech; LiveKit cut its own first half | livekit #9449; a contributor says fixed by #9210 in 1.9.6 | Do not treat a new model segment as a barge-in; queue it after current playback |
| live-1: tools not called at MINIMAL | LiveKit source warning; conflicts with docs | Test live |
| gemini-4-live: empty turns, no reply after a WHEN_IDLE result | forum 209407 | Reply timeout, one nudge |

More history on earlier models: `11-gemini-live.md` §10.

---

## 11. Fake server specification

Two endpoints on one local server, script-driven, no real audio needed. Validate strictly by default: refuse what the real server is documented to refuse.

### 11.1 LI state machine

```
OPEN     first frame interaction.create  → validate → {"event_type":"interaction.created","interaction_id"} → ACTIVE
         first frame interaction.connect → known id, no other client → {"event_type":"interaction.connected"} → ACTIVE
         otherwise → error, close
ACTIVE   live-1 reply:  status_update in_progress → output.audio.start → output.transcript.start(model)
                        → N×(append, delta) → transcript.stop → output.audio.stop → status_update idle
         live-1 barge-in: transcript.start(user) → output.interrupted → output.audio.stop → idle
         duplex: append continuously (zeros, then ≤0.0007 RMS noise, then speech); never interrupted
         tool:   function_call → wait for function_result → speech
DRAIN    requires_reconnection → close 1000 → accept connect for the same id, WITHOUT a new output.audio.start
END      complete → interaction.completed; cancel → interaction.cancelled; close 1000
```
The exact order inside a reply is [INFERRED]; make it configurable.

| Input | Must respond |
|---|---|
| `store` not false | INVALID_ARGUMENT |
| duplex + `minimal`, manual VAD or VAD knobs | INVALID_ARGUMENT |
| live-1 manual VAD + auto knobs | INVALID_ARGUMENT |
| flat `speech_config` | INVALID_ARGUMENT (strict option) |
| duplex + `input` event | error, socket stays open |
| duplex + `system_instruction` update | error with the text in §3.2, socket stays open |
| valid `interaction.update` | **no reply at all**; apply it |
| token session + `interaction.update` | PERMISSION_DENIED |
| duplex, no audio for 60 s (scalable clock) | end session |

The refusal's `code` value is not known. Emit `{"event_type":"error","error":{"code":"invalid_argument","message":"..."}}` and have client tests also cover integer codes and `status`.

### 11.2 Bidi state machine

```
OPEN     first frame must be setup → setupComplete → ACTIVE     (anything else: close 1007)
ACTIVE   reply on: clientContent turnComplete:true | realtimeInput.text | activityEnd | scripted VAD end
         reply = modelTurn frames + outputTranscription → generationComplete → turnComplete
         clientContent turnComplete:false → record, no reply
         interrupt → interrupted → turnComplete
         sessionResumptionUpdate after each turn; resumable:false while generating or with open tools
```

| Input | Must respond |
|---|---|
| camelCase and snake_case keys | accept both |
| `thinkingBudget`, lowercase level, `historyConfig`, `role:"model"` | close 1007 |
| BLOCKING or `scheduling` above MINIMAL | close 1007 |
| `activityStart` with auto VAD on; `audioStreamEnd` with it off | close 1007 (rule documented; the exact error is [INFERRED]) |
| `contextUpdate` | no reply; apply. Option: ignore it, to test the fallback |
| no client message for 120 s | close 1008, "Session closed due to client inactivity." |
| barge-in with an open BLOCKING tool at MINIMAL | `toolCallCancellation` |
| known / unknown handle | restore / close 1008 |

### 11.3 Faults worth scripting

1. Binary frames, and LI `{"events":[...]}` batches.
2. One Bidi frame with audio + transcript + `generationComplete`.
3. Unknown event types; `usage_update`; `step.*` echoes.
4. `inputTranscription` after the reply starts, or never.
5. Transcript fragment after `interrupted`.
6. New answer right after `interrupted`, with no `turnComplete` between.
7. Two segments with `turnComplete` + `IN_PROGRESS`, then `IDLE`; and the same with no `interactionStatus`.
8. Tool call mid-sentence.
9. Tool call for a tool removed by an update.
10. Duplicate `call_id`; missing `arguments`.
11. `goAway` while a tool is open; then a close before the client reconnects.
12. `requires_reconnection` mid-speech; reconnect refused while the old leg is attached.
13. Drop with no notice (1006); 1011 with a quota message; 1007 mid-session.
14. Resume fails, forcing a rollover.
15. No reply at all after a tool result or user turn.
16. Audio with no transcript for several seconds.
17. Audio arriving 10× faster than real time.
18. Duplex: model claims an action with no `function_call`.
19. Duplex: near-silent noise forever; the client must not see one endless turn.
20. `setupComplete` / `created` delayed past the timeout.

The SDK itself can be pointed at a fake for a cross-check. LI: `HttpOptions(base_url="http://127.0.0.1:PORT")` works directly. Bidi: the SDK forces `wss` when an API key is set, so override `_websocket_base_url` and clear `_websocket_ssl_ctx`.

---

## 12. Live tests to run first, when a key exists

1. live-1 at MINIMAL: are tools called? (§1.3; decides the default thinking level)
2. Bidi `contextUpdate` on live-1: do instructions and tools change, and by which turn?
3. `turnComplete:false` during speech: does it interrupt?
4. LI `input.mode` silent / queue / immediate on live-1. (Decides whether LI can replace Bidi)
5. Is `interactionStatus` sent on live-1?
6. Added first-audio latency after `contextUpdate`, versus a silent note.
7. After handle resumption, which instructions and tools are active?
8. LI same-id reconnect after an unclean drop: accepted? Output replayed?
9. Duplex: shape and code of a refused update; speed of a tool swap mid-sentence.
10. Does `activityStart` then `activityEnd` with no audio cause a reply?
11. LI: does live-1 accept `behavior` on functions, and `audio/pcm;rate=8000`?
