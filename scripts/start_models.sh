#!/usr/bin/env bash
# Start the two local model servers with a memory guard:
#
#   * Whisper large-v3-turbo on vLLM          127.0.0.1:8092  (speech to text)
#   * Indic Parler-TTS (tts_server/, PyTorch)  127.0.0.1:8093  (text to speech)
#
# The LLM (Qwen3.8-27B) runs on a remote vLLM server; nothing to start here.
#
# The DGX Spark shares one memory pool between CPU and GPU. Once a second the
# guard adds up the GPU allocations and process memory of both servers and
# stops them if that exceeds MEM_LIMIT_GB, or if the whole machine has less
# than SYSTEM_FLOOR_GB available.
#
# Usage:  scripts/start_models.sh          (Ctrl+C stops both)
#         MEM_LIMIT_GB=16 scripts/start_models.sh
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$(pwd)
LOG_DIR=$ROOT/logs
mkdir -p "$LOG_DIR"

STT_MODEL_REPO=${STT_MODEL_REPO:-openai/whisper-large-v3-turbo}
# --gpu-memory-utilization only matters for vLLM's start-up check (the KV cache size is fixed),
# but with its default of 0.92 vLLM refuses to start if anything else holds GPU memory.
# Not one of the names another project's memguard kills (qwen3-omni, qwen38, gemma4-*).
STT_SERVED_NAME=${STT_MODEL:-voice-cascade-whisper}
STT_PORT=${STT_PORT:-8092}
TTS_PORT=${TTS_PORT:-8093}
# Utterances the TTS decodes together (same idea as --max-num-seqs for Whisper). Target: 80-100 later.
TTS_MAX_BATCH=${TTS_MAX_BATCH:-16}
MEM_LIMIT_GB=${MEM_LIMIT_GB:-20}
SYSTEM_FLOOR_GB=${SYSTEM_FLOOR_GB:-6}
HF_CACHE=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}

# FlashInfer (used by vLLM) calls ninja and nvcc at start-up; neither is on PATH in a fresh shell.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$ROOT/.venv/bin:$CUDA_HOME/bin:$PATH"
# No CUDA toolkit (nvcc) is installed here, so FlashInfer cannot JIT-compile its sampling kernel and
# vLLM crashes at start-up. Use vLLM's built-in sampler instead (irrelevant for Whisper's decoding).
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false

for port in "$STT_PORT" "$TTS_PORT"; do
  if ss -ltn "( sport = :$port )" | grep -q LISTEN; then
    echo "[start] port $port is already in use (is a previous run still up?)" >&2
    exit 1
  fi
done

STT_SNAPSHOT=$(ls -d "$HF_CACHE/models--${STT_MODEL_REPO//\//--}/snapshots/"*/ 2>/dev/null | head -n 1 || true)
if [ -z "$STT_SNAPSHOT" ]; then
  echo "[start] $STT_MODEL_REPO is not in $HF_CACHE; download it first (.venv/bin/hf download $STT_MODEL_REPO)" >&2
  exit 1
fi
if ! ls -d "$HF_CACHE/models--ai4bharat--indic-parler-tts/snapshots/"*/ >/dev/null 2>&1; then
  echo "[start] ai4bharat/indic-parler-tts is not in $HF_CACHE (gated: accept its terms on Hugging Face, then" >&2
  echo "        .venv-tts/bin/python -c \"from huggingface_hub import snapshot_download as d; d('ai4bharat/indic-parler-tts'); d('google/flan-t5-large', allow_patterns=['*.json','spiece.model'])\")" >&2
  exit 1
fi

gb() { awk -v k="$1" '$1 == k":" {printf "%.1f", $2*1024/1e9}' /proc/meminfo; }
gt() { awk -v a="$1" -v b="$2" 'BEGIN {exit !(a > b)}'; }

# GPU memory (not part of RSS on this machine) + RSS of every process in the given process groups.
group_gb() {
  local pids gpu_mib rss_kb
  pids=" $(for g in "$@"; do pgrep -g "$g"; done | tr '\n' ' ')"
  gpu_mib=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    awk -F', *' -v pids="$pids" 'index(pids, " " $1 " ") {s += $2} END {print s + 0}')
  rss_kb=$(for g in "$@"; do ps -o rss= -g "$g" 2>/dev/null; done | awk '{s += $1} END {print s + 0}')
  awk -v g="$gpu_mib" -v r="$rss_kb" 'BEGIN {printf "%.1f", (g * 1048576 + r * 1024) / 1e9}'
}

echo "[start] memory available before launch: $(gb MemAvailable) GB; guard limit ${MEM_LIMIT_GB} GB, floor ${SYSTEM_FLOOR_GB} GB"

setsid "$ROOT/.venv/bin/vllm" serve "${STT_SNAPSHOT%/}" \
  --served-model-name "$STT_SERVED_NAME" --host 127.0.0.1 --port "$STT_PORT" \
  --kv-cache-memory-bytes 2G --gpu-memory-utilization 0.1 --max-num-seqs 16 \
  >"$LOG_DIR/stt.log" 2>&1 &
STT_PID=$!
setsid "$ROOT/.venv-tts/bin/python" -m tts_server --host 127.0.0.1 --port "$TTS_PORT" --max-batch "$TTS_MAX_BATCH" \
  >"$LOG_DIR/tts.log" 2>&1 &
TTS_PID=$!
echo "$STT_PID $TTS_PID" >"$LOG_DIR/models.pid"
echo "[start] Whisper (vLLM) pid $STT_PID, log logs/stt.log; Parler-TTS pid $TTS_PID, log logs/tts.log"
echo "[start] loading: about 1.5 minutes for Whisper, 40 seconds for the TTS"

stop_all() {
  kill -TERM -- "-$STT_PID" "-$TTS_PID" 2>/dev/null || true
  for _ in $(seq 1 20); do
    kill -0 "$STT_PID" 2>/dev/null || kill -0 "$TTS_PID" 2>/dev/null || return 0
    sleep 1
  done
  kill -KILL -- "-$STT_PID" "-$TTS_PID" 2>/dev/null || true
}
trap 'echo "[start] stopping model servers"; stop_all; exit 0' INT TERM

stt_ready=0; tts_ready=0; peak=0
while kill -0 "$STT_PID" 2>/dev/null && kill -0 "$TTS_PID" 2>/dev/null; do
  used=$(group_gb "$STT_PID" "$TTS_PID")
  avail=$(gb MemAvailable)
  if gt "$used" "$peak"; then peak=$used; echo "$peak" >"$LOG_DIR/mem_peak_gb.txt"; fi
  if gt "$used" "$MEM_LIMIT_GB"; then
    echo "[guard] model servers use ${used} GB, over the ${MEM_LIMIT_GB} GB limit - stopping them"
    stop_all; exit 3
  fi
  if gt "$SYSTEM_FLOOR_GB" "$avail"; then
    echo "[guard] only ${avail} GB left on the machine (floor ${SYSTEM_FLOOR_GB} GB) - stopping model servers"
    stop_all; exit 3
  fi
  if [ "$stt_ready" = 0 ] && curl -sf -m 2 "http://127.0.0.1:$STT_PORT/health" >/dev/null 2>&1; then
    stt_ready=1; echo "[start] speech-to-text ready on 127.0.0.1:$STT_PORT"
  fi
  if [ "$tts_ready" = 0 ] && curl -sf -m 2 "http://127.0.0.1:$TTS_PORT/health" >/dev/null 2>&1; then
    tts_ready=1; echo "[start] text-to-speech ready on 127.0.0.1:$TTS_PORT"
  fi
  if [ "$stt_ready" = 1 ] && [ "$tts_ready" = 1 ] && [ "${announced:-0}" = 0 ]; then
    announced=1; echo "[start] both model servers are up (using ${used} GB). Now run scripts/start_agent.sh"
  fi
  sleep 1
done

echo "[start] a model server exited (see logs/stt.log and logs/tts.log); stopping the other (peak ${peak} GB)"
stop_all
exit 1
