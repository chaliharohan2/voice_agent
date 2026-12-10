# Configuration

All settings are environment variables, read once at start-up by `agent/config.py`.

- **Where they're read from:** `.env` in the project folder (`KEY=VALUE` lines, `#` comments). A real environment variable with the same name wins.
- **Changes need a restart.**
- **Template:** copy `.env.example` to start.

## Required

| variable | meaning |
|---|---|
| `LLM_URL` | OpenAI-compatible base URL of the LLM server, e.g. `http://<host>:8000/v1`. There is deliberately no default: the agent refuses to start without it. |

## Speech to text

| variable | default | meaning |
|---|---|---|
| `STT_ENGINE` | `hima` | `hima`: Hima ASR on the batched STT server. `whisper`: Whisper on vLLM. See [stt-engines.md](stt-engines.md). |
| `HIMA_URL` | `http://127.0.0.1:8040` | Hima STT server (used when `STT_ENGINE=hima`) |
| `HIMA_MODEL` | `hima` | `model` field sent to it |
| `STT_URL` | `http://127.0.0.1:8092` | Whisper vLLM server (used when `STT_ENGINE=whisper`) |
| `STT_MODEL` | `voice-cascade-whisper` | Whisper's served model name |
| `CALL_LANGUAGE` | `auto` | `auto` detects among the 7 languages; `en`, `hi`, `bn`, `kn`, `te`, `ml` or `ta` pins one. It can also be changed per call in the UI. |

## Turn detection (VAD)

| variable | default | meaning |
|---|---|---|
| `VAD_THRESHOLD` | `0.5` | Silero speech probability that counts as speech |
| `VAD_MIN_SPEECH_MS` | `130` | voiced time needed to start a turn |
| `VAD_SILENCE_MS` | `600` | silence that ends a turn |
| `MIN_UTTERANCE_MS` | `250` | shorter utterances are dropped |

## LLM

| variable | default | meaning |
|---|---|---|
| `LLM_MODEL` | `cyankiwi/Qwen3.8-27B-AWQ-INT4` | served model name |
| `VLLM_API_KEY` / `LLM_API_KEY` | – | bearer token for the LLM server; `LLM_API_KEY` wins if both are set |
| `LLM_THINKING` | `false` | Qwen thinking mode |
| `LLM_TEMPERATURE` | `0.6` | sampling temperature |
| `MAX_OUTPUT_TOKENS` | `400` | reply limit |

## Text to speech

| variable | default | meaning |
|---|---|---|
| `TTS_URL` | `http://127.0.0.1:8093` | Parler-TTS server (`tts_server/`) |
| `TTS_TEMPERATURE` | `1.0` | sampling temperature |
| `HOLDING_PHRASES` | `true` | say a short "one moment" while a tool runs, if nothing has been said yet in the turn |

`scripts/start_models.sh` has its own settings: `TTS_PORT`, `TTS_MAX_BATCH` (16), `STT_PORT`, `MEM_LIMIT_GB` and `SYSTEM_FLOOR_GB`.

## Tools and the test caller

| variable | default | meaning |
|---|---|---|
| `TOOLS_MODE` | `local` | `local`: the SQLite tools in `store/`. `remote`: POST to `TOOLS_URL/tools/run`. |
| `TOOLS_URL` | – | remote tool server |
| `STORE_DB` | `data/store.db` | SQLite file for local tools |
| `VOICE_MOCK_CALLER_*` | see `config.py` | the one test caller (name, ids, mobile, open tickets) |
| `VOICE_TICKET_OWNERSHIP_CHECK` | `true` | only allow the caller's own tickets |

## Web server

| variable | default | meaning |
|---|---|---|
| `AGENT_HOST` | `0.0.0.0` | listen address |
| `AGENT_HTTP_PORT` | `8080` | plain HTTP (API clients, localhost) |
| `AGENT_HTTPS_PORT` | `8443` | HTTPS (browsers on other machines need it for the microphone) |
| `CERT_DIR` | `certs/` | self-signed certificate, created on first start |
