# Speech-to-text engines

The agent has two speech-to-text paths, chosen with **`STT_ENGINE`** at start-up:

| `STT_ENGINE` | recognizer | server | reply language decided by |
|---|---|---|---|
| `hima` (default) | Hima ASR, `auto7-mixed`, pinned revision `7f7fd30` | batched STT server (Ray Serve), `HIMA_URL` (default `http://127.0.0.1:8040`) | Qwen, from the conversation |
| `whisper` | Whisper large-v3-turbo | vLLM, `STT_URL` (default `http://127.0.0.1:8092`) | Whisper's language and the script of the words |

To switch, change `STT_ENGINE` in `.env` (or the environment) and restart the agent. Nothing else changes: same VAD, same LLM prompt and tools, same TTS. The start-up banner, `GET /api/health` and the `session.ready` event all show the active engine.

## Why Hima

Hima was chosen in the STT evaluation (`stt_codeswitch_testing`, Phase 2 and Step 3b) for code-switched calls:

- It writes English words in Latin letters inside Indian-language sentences ("मेरा headphones का order कहाँ है").
- Its meaning scores were close to the best model's.
- With Qwen choosing the reply language, the reply was in the right language 96.9% of the time in a call already in that language, and 92.5% when the caller switched.

Whisper, by comparison, often translates or writes Hindi in Urdu script, so the agent had to re-run detections.

## The Hima path (`STT_ENGINE=hima`)

Code: `agent/session.py` `_transcribe_hima`, `_reply_language`, `_history`; `agent/reply_language.py`.

1. **The request.** The utterance from the VAD is posted as a 16 kHz mono WAV:
   ```
   POST {HIMA_URL}/v1/audio/transcriptions
     file=@speech.wav  model=hima  response_format=json  [language=<code> only if the caller pinned one]
   ```
   The timeout is 30 s.
2. **What the server returns:**
   ```json
   {"text": "smart watch वाला order cancel कर दो please", "language": "hi", "language_tag": "<hindi mixed>",
    "model_tag": "hindi", "language_by": "model", "duration": 2.9, "batch_size": 7, "latency_ms": 192}
   ```
   - **Languages:** the server limits Hima to our 7 languages (`auto7`). If Hima tags another language, such as Assamese, the server picks the closest of the 7 by scoring them against the audio. The agent therefore never re-transcribes.
   - **`batch_size`:** how many utterances the server decoded together. It is kept for debugging; batching can change a word or so in about 9% of transcripts without changing the meaning.
3. **The reply language.** In `auto` mode the agent makes a short separate Qwen call (`reply_language.payload`: temperature 0, at most 48 tokens, 5 s timeout) with:
   - the conversation so far, without the notes the agent adds for the model
   - the current reply language
   - the new transcript

   Qwen answers with one of the 7 languages, following these rules:
   - reply in the language of the caller's latest message
   - English words inside an Indian-language sentence don't make it English
   - a short "okay / yes / no" keeps the current language
   - a clear switch changes it

   If Qwen doesn't answer in 5 s, the dominant script of the transcript decides (`text.voice_for`).
4. **The agent's events.** The agent sends `user.transcript` with:
   - `language`: what the STT heard
   - `reply_language`: what the agent will answer in
   - `reply_language_by`: `qwen`, `pinned` or `script (Qwen did not answer)`
5. **The main LLM call** is told to reply in `reply_language`, as before.

**Pinned language.** When the caller pins a language (the UI selector or `CALL_LANGUAGE`), it is sent to the server as `language=<code>`, which forces Hima's language tag. The reply-language call is skipped.

**Typed messages** in `auto` mode also go through the reply-language decision.

**Call-language hint.** After the caller's first turn, the agent also sends `call_language=<the call's current language>`.
- **The rule:** when the server has `HIMA_KEEP_MARGIN` above 0, it keeps that language unless Hima's own tag scores higher by more than the margin.
- **Why:** this stops a mostly-English Malayalam line written in Telugu script from switching the call.
- **Off by default:** with the default margin of 0 the server ignores the hint.

**When the server is busy** (`STT_RETRY=true`): a 503, a 504 or no answer within `HIMA_TIMEOUT_S` is retried once after `STT_RETRY_DELAY_MS`. If that fails too, the agent sends `user.stt_unavailable` and says "Sorry, could you say that again?" in the call's language. The server answers 503 at once when its queue is full, and 504 when a request can't finish within its own timeout. It never computes requests whose client has gone.

## Reply language: separate or inline

`REPLY_LANG_MODE` (Hima, `auto` mode only):

| | `separate` (default) | `inline` |
|---|---|---|
| Qwen requests per turn | 2: the language decision, then the reply | 1 |
| How the reply language is set | the decision goes in the caller message's bracket, `[Hindi] (Reply only in Hindi. …)` | the system prompt carries the rules; the bracket only says the language so far, `[so far: Hindi]`, or `[so far: none yet]` on the first turn |
| How the agent learns the language | from the decision | from the script of Qwen's reply: the dominant Indian script, or English if only Latin letters (`reply_language.language_of_reply`) |
| TTS voice | the decided language | per sentence, from the reply's script. The first sentence with an Indian script fixes the turn's language; a holding phrase uses its own script. |
| Added time before the reply starts | 0.3 s p50 / 0.5 s p95 (Step 4 end-to-end) | none |

**The rules** are the same in both modes:
- reply in the language of the caller's latest message
- English words inside an Indian-language sentence don't make it English
- a filler, yes or no, a name or a number keeps the language
- a clear sentence in another language, or a request for another language, switches it

Inline mode is behind the flag until its test (the Phase 2a reply-language set, run as full agent calls) has been reviewed.

## The Whisper path (`STT_ENGINE=whisper`)

Unchanged from before the Hima work (`_transcribe`, `_whisper`): `verbose_json` from vLLM; a doubtful detection is re-run as Hindi or as the call's language; the reply language follows the script of the words.

## Running the Hima STT server

The server isn't part of this repo. It lives in the STT evaluation project:

```bash
cd stt_codeswitch_testing
serving/ctl.sh start      # waits for /health; logs/serve.log
serving/ctl.sh status
serving/ctl.sh stop
```

**Settings:** environment variables read by `serving/app.py`:

| setting | default | what it sets |
|---|---|---|
| `HIMA_MAX_BATCH` | 16 | largest batch |
| `HIMA_BATCH_WAIT_MS` | 10 | how long the batcher waits for more requests |
| `HIMA_REPLICAS` | 1 | model copies |
| `HIMA_MEM_GB` | 12 | GPU memory cap per copy |
| `HIMA_MAX_QUEUED` | 400 | queue limit before 503 |
| `STT_PORT` | 8040 | port |

**Errors the agent can get:**

| code | when |
|---|---|
| 400 | empty or unreadable audio, or an unsupported language |
| 413 | audio longer than 30 s |
| 503 | the queue is full |
| 504 | server timeout |

**Health check:** `GET /health` returns `{"status":"ok","models":["hima"]}`.

**Measured on the DGX Spark (GB10), Step 4.** At 100 simulated conversations, the server's p95 latency was:
- 0.82 s alone
- 3.1 s with Qwen under load on the same GPU

The latency target and the RTX Pro 6000 measurements are covered in the STT project's `REPORT_STEP4.md` and `stt_step4b_before_rtx.md`.
