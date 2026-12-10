# Voice agent flow

Browser talks to the agent over **one WebSocket**. Text frames are JSON events. Binary frames are raw PCM audio. The agent never sends audio inside JSON.

```
Browser  ──ws/wss──►  agent (:8080 / :8443)
                         │
                         ├─ HTTP  STT           POST /v1/audio/transcriptions  (Hima server, or Whisper on vLLM: STT_ENGINE)
                         ├─ HTTP  Qwen LLM      POST /chat/completions  (stream)
                         └─ HTTP  Parler TTS    POST /v1/audio/speech   (stream PCM)
```

Code: `web/app.js`, `web/worklets.js`, `agent/server.py`, `agent/session.py`.

---

## 1. URLs

The agent listens twice (`agent/__main__.py`):

| What | URL | Why |
| --- | --- | --- |
| Web UI, this machine | `http://localhost:8080/` | Mic works on localhost without HTTPS |
| Web UI, another machine | `https://<lan-ip>:8443/` | Browsers block the mic on plain HTTP |
| WebSocket, this machine | `ws://localhost:8080/ws/voice` | Same host and port as the page |
| WebSocket, another machine | `wss://<lan-ip>:8443/ws/voice` | Must match the page scheme |

The page does not hard-code the host. On call start it opens:

```
ws://<page-host>/ws/voice     if the page is http
wss://<page-host>/ws/voice    if the page is https
```

See `startCall()` in `web/app.js`.

Other HTTP routes on the same server (not the voice socket):

| Method | Path | Use |
| --- | --- | --- |
| GET | `/` | `web/index.html` |
| GET | `/static/app.js`, `/static/worklets.js` | browser client |
| GET | `/api/health` | STT, LLM, TTS up or down |
| GET | `/api/customers` | demo callers |
| GET | `/api/account/{id}` | name and cases |
| GET | `/api/voices` | speakers for the language dropdown |
| GET | `/api/tools` | tool schemas given to the model |
| POST | `/api/reset` | restore demo SQLite data |

Defaults for the models behind the agent (`.env` / `agent/config.py`):

| Service | Default URL | Called by the agent as |
| --- | --- | --- |
| Whisper (vLLM) | `http://127.0.0.1:8092` | `POST {STT_URL}/v1/audio/transcriptions` |
| Qwen | `LLM_URL` (OpenAI-compatible `/v1`) | `POST {LLM_URL}/chat/completions` |
| Indic Parler-TTS | `http://127.0.0.1:8093` | `POST {TTS_URL}/v1/audio/speech` |

Health checks: `GET {STT_URL}/health`, `GET {LLM_URL}/models`, `GET {TTS_URL}/health`.

---

## 2. How the socket is used

One connection per call. Two kinds of frames:

- **Text frame** = one JSON object with a `type` field.
- **Binary frame** = raw audio, no JSON wrapper.

The browser sets `ws.binaryType = 'arraybuffer'`.

```
browser                          agent
  |---- text  session.start ------>|
  |<--- text  session.ready -------|
  |<--- text  account.updated -----|
  |<--- text  assistant.text.delta |   greeting
  |<--- binary PCM ----------------|   greeting audio
  |<--- text  assistant.audio.start|
  |<--- text  state: speaking -----|
  |<--- text  assistant.done ------|
  |<--- text  state: listening ----|
  |---- binary PCM (mic) --------->|   while you talk
  |<--- text  user.speech_started -|
  |<--- text  user.speech_stopped -|
  |<--- text  user.transcript -----|
  |<--- text  assistant.text.delta |   streamed reply
  |<--- binary PCM ----------------|
  |<--- text  assistant.done ------|
```

The first message must be `session.start`. Anything else is treated as “use defaults”, and a later `session.start` is an error.

---

## 3. Audio format

| Direction | Format | Rate |
| --- | --- | --- |
| Browser → agent | mono **int16 little-endian** PCM, ~40 ms chunks | mic context rate (often 48000) |
| Agent VAD / Whisper | same PCM, resampled if needed | **16000** |
| Agent → browser | mono **int16 little-endian** PCM | **24000** |
| Browser speaker | float32, played by an AudioWorklet | AudioContext at **24000** |

No WAV, no base64, no JSON around the samples. A binary WebSocket frame **is** the PCM.

### Mic → socket (`web/worklets.js` `mic-capture`)

1. `getUserMedia` with echo cancellation, noise suppression, auto gain.
2. An `AudioContext` at the device rate.
3. The worklet packs float samples into int16 and posts a buffer every **40 ms**, plus a loudness `level` for the orb.
4. `app.js` sends that buffer with `ws.send(pcm)` when the socket is open and the call is not muted.

The agent reads `sample_rate` from `session.start`. If it is not 16000, `soxr` resamples each chunk to 16 kHz before VAD (`agent/session.py`).

### Socket → speaker (`web/worklets.js` `pcm-player`)

1. Player `AudioContext` is created at **24000 Hz**, so the browser resamples to the device.
2. Each binary message is int16 → float32 (`sample / 32768`) and posted to the worklet as `{ type: 'pcm' }`.
3. Playback waits until about **120 ms** is queued (jitter buffer), then plays. If the queue runs dry it buffers again.
4. On `assistant.done` the page posts `{ type: 'end' }` so a short reply can start without waiting for 120 ms.
5. On `assistant.interrupted` the page posts `{ type: 'flush' }` and drops queued audio.

---

## 4. Events the browser sends

All of these are JSON text frames, except mic audio.

### `session.start` — first message only

```json
{
  "type": "session.start",
  "customer_id": 1,
  "sample_rate": 48000,
  "barge_in": true,
  "language": "auto",
  "voice": "Thoma",
  "description": "A clear female voice...",
  "tts_temperature": 1.0,
  "greet": true
}
```

| Field | Meaning |
| --- | --- |
| `customer_id` | Demo caller. Unknown id closes the session with an error. |
| `sample_rate` | Mic rate, 8000–96000. Agent resamples to 16000 for VAD. |
| `barge_in` | `true`: speech while the agent talks cancels the reply. `false`: mic is ignored until playback ends, plus 0.5 s. |
| `language` | `auto`, `en`, `hi`, `bn`, `kn`, `te`, `ml`, `ta`. |
| `voice` / `description` | Speaker and Parler description. Unknown speaker is ignored. |
| `tts_temperature` | 0–1.5. |
| `greet` | Speak the fixed greeting. No LLM call. |

Same fields can also be query params (`?customer_id=&sample_rate=&language=`). The JSON wins.

### `text` — typed message (skips STT)

```json
{ "type": "text", "text": "What is the status of my complaint?" }
```

### `interrupt` — Interrupt button

```json
{ "type": "interrupt" }
```

Stops the current reply the same way barge-in does.

### `set` — live settings (any subset)

```json
{ "type": "set", "muted": true }
{ "type": "set", "barge_in": false }
{ "type": "set", "language": "hi", "voice": "...", "description": "...", "tts_temperature": 1.0 }
```

`muted: true` also resets the VAD so a half-word is not finished later.

### `ping`

```json
{ "type": "ping", "t": 123456 }
```

Agent answers `{ "type": "pong", "t": 123456 }`. The page does not send this today.

### Binary — microphone

Raw int16 LE PCM. Dropped when muted, or when barge-in is off and the agent is still talking.

---

## 5. Events the agent sends

All JSON text frames, except reply audio.

### `session.ready`

Sent once after the caller is loaded.

```json
{
  "type": "session.ready",
  "model": { "stt": "voice-cascade-whisper", "llm": "...", "tts": "ai4bharat/indic-parler-tts" },
  "customer": { "id": 1, "name": "...", "individual_id": 21915, "biz_org_id": 45803 },
  "input_sample_rate": 48000,
  "output_sample_rate": 24000,
  "barge_in": true,
  "language": "auto"
}
```

The page enables the text box when this arrives.

### `account.updated`

```json
{
  "type": "account.updated",
  "account": { "customer": { }, "cases": [ ] }
}
```

Sent at start, and again after every tool call. The side panel re-renders if the customer id matches the dropdown.

### `state`

```json
{ "type": "state", "state": "listening" }
```

| `state` | When |
| --- | --- |
| `connecting` | socket accepted, before ready (internal; page sets this itself) |
| `listening` | waiting for the caller |
| `user_speaking` | VAD heard speech start |
| `thinking` | utterance ended, STT / LLM in progress, no audio yet |
| `speaking` | PCM is being sent |

Only sent when the value changes. The Interrupt button is enabled for `speaking` and `thinking`.

### `language`

```json
{ "type": "language", "language": "hi" }
```

Sent when the page changes language, or when the model calls `set_language`. The dropdown and voice list update if the value differs.

### `user.speech_started`

```json
{ "type": "user.speech_started" }
```

VAD crossed the speech threshold. If the agent was talking, it also sends `assistant.interrupted` and cancels STT, LLM, and TTS.

### `user.speech_stopped`

```json
{ "type": "user.speech_stopped", "turn_id": 2, "duration_ms": 1840 }
```

Silence lasted long enough (`VAD_SILENCE_MS`, default 600). `duration_ms` is the utterance length at 16 kHz. The page shows a pending user bubble (`…`) keyed by `turn_id`.

### `user.speech_discarded`

```json
{ "type": "user.speech_discarded", "speech_ms": 180 }
```

Utterance shorter than `MIN_UTTERANCE_MS` (default 250). Nothing is transcribed.

### `user.transcript`

```json
{
  "type": "user.transcript",
  "turn_id": 2,
  "text": "What is the status of my complaint?",
  "source": "speech",
  "language": "en",
  "stt_ms": 420
}
```

With `STT_ENGINE=hima`, a spoken transcript also has `reply_language` (the language the agent will answer in) and `reply_language_by` (`qwen`, `pinned`, or `script (Qwen did not answer)`); see `docs/stt-engines.md`.

`source` is `"speech"` or `"typed"`. Typed messages have no `language` or `stt_ms`. This fills the pending bubble. Empty Whisper text on a long utterance becomes a spoken “sorry, I didn’t catch that” instead of this event.

### `user.stt_unavailable`

With `STT_RETRY=true`, when the STT server was busy or too slow twice. `{"type": "user.stt_unavailable", "turn_id": 3, "reason": "HTTP 503 (after one retry)"}`. The agent then speaks "Sorry, could you say that again?" in the call's language as an ordinary assistant turn.

### `assistant.text.delta`

```json
{ "type": "assistant.text.delta", "turn_id": 2, "delta": "Your case ", "holding": false }
```

Appended to the assistant bubble as tokens arrive. `holding: true` is the filler (“One moment, please.”) spoken while a tool runs, before the real answer. The greeting is one delta with the full sentence.

### `assistant.audio.start`

```json
{ "type": "assistant.audio.start", "turn_id": 2, "latency_ms": 900 }
```

First PCM byte of this turn. `latency_ms` is time since the caller stopped speaking (or sent text). Shown in the metrics line. Binary audio frames follow (and may already have started in the same burst).

### Binary — assistant speech

Raw int16 LE PCM at **24000 Hz**. Several frames per sentence. The page plays them immediately; it does not wait for `assistant.done`.

### `assistant.done`

```json
{
  "type": "assistant.done",
  "turn_id": 2,
  "text": "Your case 7101 is still open.",
  "audio_ms": 3200,
  "tools": ["get_case"],
  "metrics": {
    "stt_ms": 420,
    "llm_first_token_ms": 610,
    "first_text_ms": 640,
    "first_audio_ms": 900,
    "generation_ms": 2100,
    "llm_ms": 1500,
    "tts_ms": 800,
    "tts_first_chunk_ms": 180,
    "language_ms": 310,
    "llm_ttft_ms": 190,
    "tts_first_ms": 240,
    "llm_rounds": 1
  },
  "reply_language": "hi"
}
```

Per-stage times, each on its own (not counted from the end of speech):
- `language_ms`: the separate reply-language call; null in inline mode or when pinned.
- `llm_ttft_ms`: the first LLM round, from request to first token.
- `tts_first_ms`: the turn's first TTS request, to its first audio chunk.
- `llm_rounds`: how many LLM requests the turn made (tool calls add rounds).

`reply_language` is the language the reply was spoken in.

Generation finished. Playback may still be running; `state` stays `speaking` until the playback clock runs out, then becomes `listening`. The page posts `end` to the player so the jitter buffer can drain.

### `assistant.interrupted`

```json
{ "type": "assistant.interrupted", "turn_id": 2, "heard_ms": 1100 }
```

Barge-in, Interrupt button, or a typed message while the agent was busy. `heard_ms` is how much of the reply the playback clock thinks was heard. The page flushes the player and marks the bubble as cut. History keeps only full sentences that were heard; the cut-off words go into a note on the caller’s next message.

### `tool.call` / `tool.result`

```json
{ "type": "tool.call", "turn_id": 2, "call_id": "call_2_0_0", "name": "get_case", "arguments": { "case_id": "7101" } }
```

```json
{ "type": "tool.result", "turn_id": 2, "call_id": "call_2_0_0", "name": "get_case", "result": { }, "duration_ms": 4.2 }
```

The page draws a collapsible card. Up to 6 tool rounds per turn, then the model is forced to answer with no tools.

### `error`

```json
{ "type": "error", "message": "Text frames must be JSON." }
```

Shown as an error bubble. The socket stays up unless setup failed (unknown customer, bad sample rate), in which case the agent closes it.

### `pong`

```json
{ "type": "pong", "t": 123456 }
```

---

## 6. One spoken turn, end to end

1. **Mic chunks** arrive as binary frames. If the rate is not 16 kHz they are resampled.
2. **Silero VAD** (`agent/vad.py`) runs on 32 ms frames at 16 kHz.
   - Speech probability stays above `VAD_THRESHOLD` (0.5) for `VAD_MIN_SPEECH_MS` (130) → `user.speech_started`, state `user_speaking`.
   - Silence for `VAD_SILENCE_MS` (600) and the utterance is at least 250 ms → `user.speech_stopped`.
3. **Speech to text** (`STT_ENGINE`, see `docs/stt-engines.md`). The utterance is wrapped as a 16 kHz mono WAV.
   - **Hima** (default): posted to `{HIMA_URL}/v1/audio/transcriptions` (`model=hima`, `response_format=json`; `language` only if pinned). The server limits Hima to our 7 languages. In `auto`, a short separate Qwen call (`agent/reply_language.py`, 5 s timeout) then decides the reply language from the conversation.
   - **Whisper**: posted to `{STT_URL}/v1/audio/transcriptions` (`response_format=verbose_json`). If language is pinned, that code is sent. In `auto`, a bad detection is re-run as Hindi or the current call language.

   Result is `user.transcript`. State becomes `thinking`.
4. **Qwen.** The transcript is appended as a user message (with the language and a gender hint). The agent streams `POST {LLM_URL}/chat/completions`. Each text delta is `assistant.text.delta`. A sentence splitter queues each finished sentence for TTS so speech starts before the full reply exists.
5. **Tools.** If the stream includes tool calls, the agent sends `tool.call`, runs the tool locally (SQLite) or `POST {TOOLS_URL}/tools/run`, sends `tool.result` and `account.updated`, then asks the model again. If nothing has been spoken yet, a short holding phrase is synthesised first.
6. **TTS.** For each sentence: `POST {TTS_URL}/v1/audio/speech` with `{ input, voice, sample_rate: 24000, temperature }`. The response is chunked raw PCM. The first chunk of the turn sends `assistant.audio.start` and state `speaking`. Every chunk is forwarded as a binary WebSocket frame.
7. **Done.** `assistant.done` with timings. After the estimated playback length, state returns to `listening`.

A **typed** turn skips steps 1–3. `user.transcript` is sent with `source: "typed"`, then the same LLM → TTS path.

The **greeting** skips STT and the LLM. A fixed string is sent as one text delta and synthesised.

---

## 7. Barge-in

With `barge_in: true` (default):

- VAD `speech_start` while a turn is generating or the playback clock has not finished → cancel the LLM stream and the TTS HTTP request, send `assistant.interrupted`, flush the speaker.
- If the caller starts again before any reply text or audio, the two utterances are joined (300 ms of silence between them) and transcribed once.

With `barge_in: false`, mic audio is ignored while the assistant is busy and for 0.5 s after playback ends, so speaker echo does not cut the agent off.
