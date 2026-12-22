#!/usr/bin/env bash
# Python environments for the Thai / Malay / Gulf Arabic models (ARM64, CUDA 13.0). Each is separate; none of the older ones is touched.
#   omni   vLLM 0.34 + vLLM-Omni 0.34    TTS: VoxCPM2 (OmniVoice if its voice cloning works there)
#   ray    Ray Serve + PyTorch           STT: Tiny Malaysian (sherpa-onnx), Paxa; TTS codecs: DistilCodec, NeuCodec; OmniVoice
#   nemo   Ray Serve + NeMo 907edfd      STT: Typhoon streaming Nemotron
#   qtts   Ray Serve + qwen-tts          TTS: Emirati fine-tune of Qwen3-TTS
#   f5     Ray Serve + f5-tts 1.1.22      TTS: Sema Afro TTS (South Africa)
# The STT models vLLM supports run on the existing vLLM 0.32 environment (voice_agent_theobroma/.venv, read-only).
# usage: intl/setup_envs.sh [omni ray nemo qtts f5]
set -u
cd "$(dirname "$0")"
TORCH="--index-url https://download.pytorch.org/whl/cu130"
new() { [ -x envs/$1/bin/python ] || uv venv -q --python 3.12 envs/$1; export VIRTUAL_ENV=$PWD/envs/$1; }
clone() { [ -d repos/$1 ] || { git clone -q https://github.com/$2 repos/$1 && git -C repos/$1 checkout -q $3; }; }   # source installs
clone DistilCodec mesolitica/DistilCodec 3173efdf2ab212fa2c4a2f921d9d915bb8750e5b
clone NeMo NVIDIA/NeMo 907edfd86
check() { envs/$1/bin/python -c "import torch; print('$1', torch.__version__, torch.cuda.is_available())"; }
for e in ${@:-omni ray nemo qtts}; do
  echo "== $(date +%T) $e"; new $e
  case $e in
  omni) uv pip install -q vllm==0.34.0 --torch-backend=cu130 && uv pip install -q vllm-omni==0.34.0 voxcpm ;;
  ray)  uv pip install -q torch torchaudio $TORCH && uv pip install -q "ray[serve]==2.61.0" sherpa-onnx soundfile soxr httpx python-multipart safetensors huggingface_hub \
          "neucodec" "torchao==0.14.1" omnivoice librosa einops einx loguru PyYAML tqdm vector_quantize_pytorch matplotlib wandb tensorboard && uv pip install -q --no-deps ./repos/DistilCodec ;;
  nemo) uv pip install -q torch torchaudio $TORCH && uv pip install -q -e "./repos/NeMo[asr]" && uv pip install -q "ray[serve]==2.61.0" soundfile soxr python-multipart ;;
  f5)   uv pip install -q torch torchaudio $TORCH && uv pip install -q f5-tts==1.1.22 "ray[serve]==2.61.0" soundfile soxr python-multipart ;;
  qtts) uv pip install -q torch torchaudio $TORCH && uv pip install -q qwen-tts gguf "ray[serve]==2.61.0" soundfile soxr python-multipart ;;
  esac && check $e || echo "FAILED $e"
done
echo "$(date +%T) envs done"
