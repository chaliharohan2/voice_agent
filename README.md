# Juniper voice agent

A voice agent you can talk to in the browser, for **India, Thailand, Malaysia, the Gulf and South Africa**. "Juno", the assistant of the demo shop Juniper Lane, listens (speech-to-text), thinks (Qwen3.8-27B on a vLLM server) and speaks (text-to-speech). The page also lets you load other speech models and compare two speech-to-text models side by side.

The Theobroma complaint agent that used to be on `main` is on the branch **`theobroma`**.

## Start and stop

From the repository folder:

```bash
COUNTRY=th   frontend/ctl.sh start     # Thailand
COUNTRY=my   frontend/ctl.sh start     # Malaysia
COUNTRY=gulf frontend/ctl.sh start     # Gulf (Arabic)
COUNTRY=za-zu frontend/ctl.sh start    # South Africa, call in isiZulu (za-xh, za-st, za-tn, za-ts, za-af, za-en for the others)
             frontend/ctl.sh start     # India
COUNTRY=none frontend/ctl.sh start     # only the page; load models from it

frontend/ctl.sh status                 # what is running
frontend/ctl.sh stop                   # stop the page and unload every model
```

Starting takes one to three minutes. Then open **https://&lt;server-ip&gt;:8443/** on any computer in the same network and accept the certificate warning (the microphone needs https).

- **Before shutting the server down:** run `frontend/ctl.sh stop`.
- **After a reboot:** nothing starts by itself. Run the start command again.
- **Switching country:** choose it on the page; no restart needed. Thailand, Malaysia and the Gulf load their default models when chosen. For India, press Load and Switch on the page.

## Default models

| Country | Speech-to-text | Runs on | Voice | Runs on |
|---|---|---|---|---|
| Thailand | Paxa PoopeyASR 50M | Ray Serve | VoxCPM2 | vLLM-Omni |
| Malaysia | Tiny Malaysian STT 42M | Ray Serve | VoxCPM2 | vLLM-Omni |
| Gulf | Cohere Transcribe Arabic | vLLM | VoxCPM2 (alternative: Audar Flash, vLLM + Ray Serve) | vLLM-Omni |
| South Africa, isiZulu / isiXhosa / English | Phase 6 Whisper (in-house, not in this repository); SunflowerASR-51 side by side | vLLM | OmniVoice | vLLM-Omni |
| South Africa, Sesotho / Setswana | SunflowerASR-51 | vLLM | Simba-TTS-sot / OmniVoice | Ray Serve / vLLM-Omni |
| South Africa, Xitsonga | DSFSI Xitsonga Whisper | vLLM | MMS-TTS-tso | Ray Serve |
| South Africa, Afrikaans | SunflowerASR-51; Fluister side by side | vLLM | OmniVoice | vLLM-Omni |
| India | Flex, Hima and Whisper are loaded | own PyTorch server | Indic Parler-TTS | own PyTorch server |

Change them in `frontend/agent/markets.py` (`stt`, `tts` and `compare` of each country), then stop and start. India's start-up models are in `frontend/ctl.sh`. For one start only: `COUNTRY=th MODELS="paxa qwenasr" TTS=omnivoice frontend/ctl.sh start` (names as `frontend/ctl.sh status` prints them).

For India the page preselects "Hima ASR, production server", which is started separately with `serving/ctl.sh start` (and `stop`). Otherwise choose one of the loaded models under "Agent replies from".

How the models were chosen, with accuracy, memory and speed of every candidate: [docs/models-thailand-malaysia-gulf.md](docs/models-thailand-malaysia-gulf.md) and [docs/models-south-africa.md](docs/models-south-africa.md). South Africa: choose the call language on the page after the country; each loads its own default models (`ZA_DEFAULTS` in `frontend/agent/markets.py`).

**Load test of the South African agent on a GPU server:** [rtx/za/README.md](rtx/za/README.md).

## Using the page

1. Choose the country and wait for "Models ready" (top right).
2. Press the microphone and talk, or type a message. Keep "Caller language" on Auto-detect to test language switching.
3. To compare two speech-to-text models, load a second one and choose it under "Show side by side".
4. Only one voice model is loaded at a time; "Switch" replaces it.
5. "Evaluation only" marks models whose licence forbids commercial use.
6. "Reset demo data" puts the shop's orders back to the start. The orders' dates count from the day the data is made, so the first call of each new day makes fresh data by itself (tickets and orders from test calls are lost then, as with Reset). Orders past their expected delivery date are marked late in the lookups, and the agent says so without being asked.
7. Keep "Let me interrupt the assistant by speaking" on (use headphones if the agent keeps interrupting itself on speakers). With it off, the microphone is closed while the agent thinks and talks, so if the caller pauses for more than 0.6 s mid-sentence, the rest of the sentence is lost. With it on, the halves are joined if the caller goes on within about 1 s; after a longer pause the agent stops talking and answers the whole sentence.

Every turn is saved in `frontend/sessions/` (audio, transcripts, reply, your marks). Suggested sentences for India are in `frontend/TEST_SCRIPT.md`; for the other countries they are on the page.

## If something goes wrong

| What you see | What to do |
|---|---|
| "port 8080 or 8443 is in use" | Another voice agent is running. Stop that one first |
| "Not enough memory for ..." | Unload a model on the page. The memory watchdog keeps 30 GB free |
| A model says "Stopped" | Its log is `frontend/logs/<name>.log`; for vLLM models also `logs/vllm_<name>.log`. Press Load to try again |
| "Not ready: LLM" | The Qwen server cannot be reached: check `LLM_URL` in `frontend/.env` |
| Replies are written but there is no sound | Check the Voice model panel, then `frontend/logs/agent.log` |
| A page that looks out of date | Reload it with Ctrl+Shift+R |

A memory watchdog (`harness/memguard.sh`) starts with the page and stays on after `stop`. It ends this project's programs, and no others, if free memory falls below 30 GB. It was written for the DGX Spark, where CPU and GPU share one memory pool.

## Settings

Copy `frontend/.env.example` to `frontend/.env` (git-ignored) and set at least `LLM_URL`. Every other setting has a default; they are listed in `frontend/agent/config.py`. Useful ones:

| Setting | Default | Meaning |
|---|---|---|
| `LLM_URL` | – (required) | the Qwen vLLM server, e.g. `http://<llm-host>:8000/v1` |
| `LLM_API_KEY` | – | its key; if empty, `VLLM_API_KEY` is read from the file in `LLM_KEY_ENV_FILE` (default `../voice_agent_theobroma/.env`) |
| `VAD_SILENCE_MS` | `600` | silence that ends the caller's turn |
| `VAD_REFRESH_S` | `0` (off) | renew the voice detector after this many quiet seconds, so a short "yes" after a long pause is not missed |

The Python environments are found through these variables (set them before `frontend/ctl.sh start`); the defaults are the folders next to this repository on the DGX Spark:

| Variable | Default | Used for |
|---|---|---|
| `AGENT_VENV` | `../voice_agent_cascade/.venv` | the agent and the page (`requirements/agent.txt`) |
| `PARLER_VENV` | `../voice_agent_cascade/.venv-tts` | Indic Parler-TTS (`requirements/parler.txt`) |
| `VLLM_VENV` | `../voice_agent_theobroma/.venv` | vLLM 0.32 for the speech-to-text models it serves (`requirements/vllm.txt`) |
| – | `.venv` in this folder | the India speech-to-text servers (`requirements/stt-india.txt`) |
| – | `intl/envs/{omni,ray,nemo,qtts}` | the Thai, Malay and Gulf models, built by `intl/setup_envs.sh` |
| – | `serving/.venv` | the Hima production server (`serving/requirements.txt`) |

## Installing from scratch

Tested on a DGX Spark (ARM64, CUDA 13.0, Python 3.12). The files in `requirements/` are the exact versions that run there.

```bash
uv venv .venv && uv pip install --python .venv -r requirements/stt-india.txt
# and the same for AGENT_VENV, PARLER_VENV and VLLM_VENV, if they do not exist yet
intl/setup_envs.sh                    # Thai, Malay and Gulf environments (16 GB)
intl/download.sh                      # their models
cp frontend/.env.example frontend/.env   # then set LLM_URL
```

The downloads need a Hugging Face token (`HF_TOKEN`) with access to the gated models `CohereLabs/cohere-transcribe-arabic-07-2026`, `paxalabs/paxa-poopeyasr-50m` and `neuphonic/neucodec`. Audar Turbo also needs `intl/convert_turbo.py` once, because only a compressed version is published. The India models are downloaded when first loaded.

## What is where

| Folder | Contents |
|---|---|
| `frontend/` | The page and the agent. Details in `frontend/README.md` |
| `frontend/agent/` | The call: voice detection, speech-to-text, reply language, Qwen with the shop's tools, text-to-speech |
| `frontend/store/` | The demo shop: SQLite data, tools and the prompt |
| `frontend/tests/` | Scripted calls: `call.py` (spoken or typed), `page.py` (the page in Firefox), `pause.py` (pauses mid-sentence), `overdue.py` (late orders) |
| `intl/` | Thailand, Malaysia and Gulf: the Ray Serve model server, vLLM-Omni settings, reference voices, installation |
| `intl/checks/` | Checks against Qwen: reply language (`decide.py`), lookups and numbers (`tools.py`) |
| `serving/` | The Hima speech-to-text server for production (Ray Serve) |
| `harness/` | Helpers: memory watchdog, loop guard, the India speech-to-text adapters |
| `docs/` | The model report |
