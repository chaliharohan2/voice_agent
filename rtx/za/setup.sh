#!/usr/bin/env bash
# One-time setup on the RTX server for the South African load test. From the repository root:
#     export HF_TOKEN=...            # a Hugging Face token; its account must have accepted the SunflowerASR-51 terms
#     rtx/za/setup.sh
# Makes three Python environments in this folder (the agent, Sema, and vLLM unless VLLM_VENV names an existing one) and
# downloads SunflowerASR-51, Sema and its vocoder into the Hugging Face cache (about 12 GB). Changes nothing outside this
# repository and that cache. Safe to run again: what is there is kept. Log: rtx/za/logs/setup.log
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p rtx/za/logs
exec > >(tee -a rtx/za/logs/setup.log) 2>&1
echo "== $(date '+%F %T') setup"
[ -f rtx/za/settings.env ] && { set -a; . rtx/za/settings.env; set +a; }
: "${HF_TOKEN:?export HF_TOKEN=... first (Hugging Face token; its account must have accepted the SunflowerASR-51 terms)}"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
env_of() { [ -x "$1/bin/python" ] || uv venv -q --python 3.12 "$1"; }

echo "-- agent environment (rtx/za/envs/agent)"
env_of rtx/za/envs/agent
VIRTUAL_ENV=$PWD/rtx/za/envs/agent uv pip install -q fastapi==0.136.3 "uvicorn[standard]==0.54.0" websockets==17.4 httpx==0.28.1 \
  onnxruntime==1.32.0 numpy==2.3.5 pydantic==2.14.3 psutil soundfile soxr cryptography "huggingface_hub[cli]"

echo "-- Sema environment (intl/envs/f5): PyTorch for this driver, f5-tts 1.1.22, Ray Serve 2.61"
env_of intl/envs/f5
VIRTUAL_ENV=$PWD/intl/envs/f5 uv pip install -q --torch-backend=auto torch torchaudio f5-tts==1.1.22 "ray[serve]==2.61.0" \
  soundfile soxr python-multipart

if [ -n "${VLLM_VENV:-}" ]; then
  echo "-- vLLM: using the existing environment $VLLM_VENV (read only)"
  "$VLLM_VENV/bin/python" -c "import vllm; print('vLLM', vllm.__version__)"
else
  echo "-- vLLM environment (rtx/za/envs/vllm)"
  env_of rtx/za/envs/vllm
  VIRTUAL_ENV=$PWD/rtx/za/envs/vllm uv pip install -q --torch-backend=auto "vllm[audio]"
  rtx/za/envs/vllm/bin/python -c "import vllm; print('vLLM', vllm.__version__)"
fi

echo "-- models"
HF=rtx/za/envs/agent/bin/hf
$HF download Sunbird/SunflowerASR-51-african-languages >/dev/null
$HF download travis-moore/sema-tts-afro sema_afro_v1.pt vocab.txt >/dev/null
$HF download charactr/vocos-mel-24khz >/dev/null

echo "-- check"
intl/envs/f5/bin/python -c "import torch, f5_tts, ray; assert torch.cuda.is_available(), 'PyTorch sees no GPU'; print('PyTorch', torch.__version__, torch.cuda.get_device_name(0), '| ray', ray.__version__)"
echo "== $(date '+%F %T') setup done. Next: fill rtx/za/settings.env (see settings.example.env), then rtx/za/run.sh"
