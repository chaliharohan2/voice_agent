# Voice agent (Theobroma complaints)

A phone-style voice agent for Indian-language callers. The caller speaks in a browser, and the agent answers aloud:

```
browser mic ──WebSocket──► agent ──► speech to text ──► LLM (with tools) ──► text to speech ──► browser speaker
```

- **Speech to text (STT):** **Hima ASR** on a batched STT server (default), or Whisper large-v3-turbo on vLLM. Chosen with `STT_ENGINE`; see [docs/stt-engines.md](docs/stt-engines.md).
- **LLM:** Qwen3.8-27B (AWQ INT4) on a vLLM server, streamed, with tools to look up and file complaint tickets.
- **Text to speech (TTS):** Indic Parler-TTS (`tts_server/`, PyTorch). It runs in batches and streams 24 kHz PCM.
- **Languages:** English, Hindi, Bengali, Kannada, Telugu, Malayalam and Tamil, including code-switched speech (e.g. Hindi with English words).

## How a turn works

1. The browser sends microphone audio (PCM) over one WebSocket (`/ws/voice`).
2. **Turn detection:** Silero VAD (`agent/vad.py`) finds the start and end of each utterance.
3. **STT:** the utterance goes to the STT server as a 16 kHz WAV.
   - **With Hima:** the server returns the text, written with English words in Latin letters, plus one of the 7 languages. Qwen then decides which language to **reply** in, from the conversation (`agent/reply_language.py`).
   - **With Whisper:** the language comes from Whisper's detection and the script of the words.
4. **LLM:** the transcript goes to Qwen with the conversation so far, the store prompt (`store/prompts.py`) and the tools (`store/tools.py`). The reply streams back as text, and tool calls run against a local SQLite store or a remote tool server.
5. **TTS:** each finished sentence goes to the TTS server as soon as it exists, so the agent starts speaking before the whole reply is written. The voice is picked from the script of each sentence (`agent/text.py`).
6. **Barge-in:** if the caller talks over the agent, the reply is cut off.

The full event-by-event protocol is in [FLOW.md](FLOW.md).

## Layout

| path | what |
|---|---|
| `agent/` | The agent: FastAPI app (`server.py`), one call (`session.py`), settings (`config.py`), VAD, text helpers, reply-language prompt |
| `store/` | The Theobroma store: prompt, tools, SQLite data |
| `tts_server/` | Batched Indic Parler-TTS server (`POST /v1/audio/speech`, streamed PCM) |
| `web/` | Browser test page (mic, speaker, transcript, timings) |
| `scripts/` | `start_models.sh` (Whisper + TTS), `start_agent.sh` |
| `models/silero_vad.onnx` | VAD model (MIT licence) |
| `docs/` | [STT engines](docs/stt-engines.md), [configuration](docs/configuration.md) |

**Not in this repo:** the Hima STT server. It lives in the STT evaluation project, `stt_codeswitch_testing/serving/` (Ray Serve), and is reached over HTTP at `HIMA_URL`.

## Running it

**Requirements:** Python 3.12, a CUDA GPU for the local models, and an OpenAI-compatible LLM server.

```bash
# 1. Environments
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt --torch-backend=auto
uv venv --python 3.12 .venv-tts && uv pip install --python .venv-tts/bin/python -r requirements-tts.txt --override requirements-tts-overrides.txt --torch-backend=cu130

# 2. Settings
cp .env.example .env          # then set LLM_URL and VLLM_API_KEY

# 3. Model servers
#    Hima STT (default engine), from the STT project:  serving/ctl.sh start       -> :8040
#    TTS (and Whisper, if STT_ENGINE=whisper):          scripts/start_models.sh    -> :8093 (TTS), :8092 (Whisper)

# 4. The agent
scripts/start_agent.sh        # http://localhost:8080/ and https://<this machine>:8443/
```

**Check it's up.** At start-up the agent prints which STT, LLM and TTS it uses:
```
Speech-to-text: http://127.0.0.1:8040  (hima, STT_ENGINE=hima)
```
`GET /api/health` reports whether each service is reachable.

**Open the page.** Open `https://<machine>:8443/` from a laptop: browsers only allow the microphone on a secure page. The certificate is self-signed and created on first start in `certs/`.

## Switching the STT engine

```bash
STT_ENGINE=hima    scripts/start_agent.sh   # default: Hima on the batched STT server (HIMA_URL)
STT_ENGINE=whisper scripts/start_agent.sh   # the original path: Whisper on vLLM (STT_URL)
```

Or set `STT_ENGINE` in `.env`, then restart the agent. Details, and how the reply language is chosen with each engine, are in [docs/stt-engines.md](docs/stt-engines.md).

## Configuration

Everything is an environment variable; `.env` in the project folder is read at start-up, and real environment variables override it. The full list is in [docs/configuration.md](docs/configuration.md). Only `LLM_URL` is required.

### Optional behaviour (all off by default)

| flag | what it does | details |
|---|---|---|
| `REPLY_LANG_MODE=inline` | No separate reply-language request to Qwen. The main prompt carries the language rules, and the agent reads the reply's language (and each sentence's TTS voice) from its script. One Qwen request per turn instead of two. | [stt-engines.md](docs/stt-engines.md#reply-language-separate-or-inline) |
| `STT_RETRY=true` | If the STT server is busy (503 / 504 / timeout), retry once, then say "Sorry, could you say that again?" in the call's language instead of failing the turn. | [stt-engines.md](docs/stt-engines.md) |
| `VAD_REFRESH_S=4` | Renew the VAD's state after 4 s of quiet. Without it, a short "yes" after the agent has been talking is often missed (56% caught, against 92%). | [configuration.md](docs/configuration.md#turn-detection-vad) |
| `SHORT_ANSWER_VAD=true` | After a question, the next turn starts on a shorter voiced run, so a quick "yes" / "no" isn't dropped. | [configuration.md](docs/configuration.md#turn-detection-vad) |

The agent also sends the call's current language to the Hima server as a hint. The server uses it only when its `HIMA_KEEP_MARGIN` is set.

## Known temporary code

- **`TEMP-CONCURRENCY-TEST` code** in `agent/`, `store/` and `server.py` (per-caller cases, `/api/test_metrics`, `/api/test_system`) supports a concurrency test and is meant to be removed later.
- **`store/registry.py`** imports a `voice_agent` package that isn't part of this repo. Nothing imports it.

## History

- **27 Nov 2026:** Whisper version, the first commit on `main`.
- **9 Dec 2026:** Hima STT engine behind `STT_ENGINE`. Chosen in the STT evaluation for code-switched Indian-language speech; see `REPORT_STEP4.md` in the STT project.
- **10 Dec 2026:** Step 4b flags, all off by default: inline reply language, STT retry and fallback, short-answer VAD, the call-language hint, and per-stage timings in `assistant.done`.
