# Speech model test frontend

A copy of `voice_agent_cascade`, changed for testing speech-to-text models by hand. The original is not modified; its two Python environments are used read-only.

    frontend/ctl.sh start                # India: Flex, Hima, Whisper, text-to-speech, the page and the memory watchdog
    COUNTRY=th frontend/ctl.sh start     # th, my or gulf: that country's default models; none: the page only
    frontend/ctl.sh status
    frontend/ctl.sh stop

Open `https://<server-ip>:8443/` (accept the certificate warning). It uses the same ports as the other voice agents (8080, 8443, 8093), so only one can run at a time.

- **Country** (India, Thailand, Malaysia, Gulf): decides the languages, models, voices, greeting and fixed phrases. The store, the products, the prices and the LLM are the same everywhere. Models can be loaded and unloaded from the page in any country.
- **What a model runs on** is written under its name (vLLM, vLLM-Omni, Ray Serve, own PyTorch server). "Evaluation only" marks weights with a non-commercial licence.
- **Voice model panel:** one voice model at a time. "Switch" stops the loaded one first.
- **Speech models panel:** which model the agent replies from, a second model to show beside it, and load/unload. A model is refused if loading it would leave less than 30 GB free on the machine. Gemma E4B needs 35 GB while loading, 21 GB afterwards.
- **Logs:** `sessions/<session>/turn_NNN.{json,wav}`, marks in `turn_NNN.feedback.json`.
- **What to say:** `TEST_SCRIPT.md`.

How a turn works: Silero voice detection with production settings, then the selected model (`stt_servers/server.py`, OpenAI transcription API on ports 8031–8034), then Qwen picks the reply language from the conversation (`agent/reply_language.py`), then the agent answers.

All four models are treated the same (user, 8 Dec 2026): each detects the language of every turn itself, Qwen picks the reply language, and the loop guard is on. None of production's Whisper special cases are used (fixed call language, re-transcribing in another language, dropping short phrases such as "okay"). "Caller language" must stay on Auto-detect for this: pinning a language forces it on Flex, Hima and Whisper.

The LLM is the remote Qwen server of `voice_agent_theobroma`; its key is read from that project's `.env` at start.

## Thailand, Malaysia and the Gulf

- `agent/markets.py`: per country the languages, default models, phrases, and what the prompt says about the language.
- `agent/stt_models.py`, `agent/tts_models.py`: one entry per model with its serving engine, port, memory need and licence label. `agent/servers.py` starts and stops them.
- vLLM and vLLM-Omni models use their own commands; the rest run in `../intl/serving/server.py`, a Ray Serve app with the same OpenAI-style routes. `../intl/setup_envs.sh` builds the Python environments, `../intl/download.sh` fetches the weights.
- The caller's speech is transcribed after they stop, as for India. Nothing streams into the STT model.
- **Numbers:** the LLM copies amounts in digits and `agent/text.py` turns them into words. Left to write Arabic number words itself, it said 199 for 299. India still has the LLM write the words.
- "Auto-detect" greets in the country's own language. The Cohere model cannot detect a language, so it is always told Arabic; it still writes English speech in English.

Checks (agent or Qwen needed): `tests/call.py --country th <wavs>` (a spoken call), `tests/page.py <folder>` (the page in a browser), `../intl/checks/decide.py` (reply language), `../intl/checks/tools.py` (lookups and numbers).
