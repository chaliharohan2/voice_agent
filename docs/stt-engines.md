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
