#!/usr/bin/env bash
# Start the voice agent backend (web UI + WebSocket API). The model servers
# (scripts/start_models.sh) should already be running; the LLM is remote
# (LLM_URL / VLLM_API_KEY in .env).
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python -m agent "$@"
