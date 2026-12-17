#!/usr/bin/env bash
# Start/stop ONLY this eval's vLLM servers (served names prefixed "stteval-"). Never touches others (e.g. :8000).
# usage: harness/vllm_ctl.sh up <name> <port> <model> [vllm args...] | down <name>
# default: voice_agent_theobroma vLLM 0.32 (read-only use); security_venv vLLM 0.35rc fails on sm_121 (PTX toolchain)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VENV=${VLLM_VENV:-$ROOT/../voice_agent_theobroma/.venv}
cd "$ROOT"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} PATH="$VENV/bin:${CUDA_HOME}/bin:$PATH" TOKENIZERS_PARALLELISM=false
_tree() { local p=$1; echo "$p"; for c in $(pgrep -P "$p"); do _tree "$c"; done; }
vpid() { pgrep -f "[v]llm serve .*--served-model-name stteval-$1( |$)" | head -1; }
case "$1" in
up)
  name=$2 port=$3 model=$4; shift 4
  if curl -s "127.0.0.1:$port/v1/models" | grep -q "\"stteval-$name\""; then echo "stteval-$name already up"; exit 0; fi
  echo "$(date +%T) starting vLLM $model as stteval-$name on :$port"
  STTEVAL_JOB=1 setsid nohup "$VENV/bin/vllm" serve "$model" --host 127.0.0.1 --port "$port" \
     --served-model-name "stteval-$name" "$@" > "logs/vllm_$name.log" 2>&1 &
  for i in $(seq 1 ${VLLM_UP_TRIES:-360}); do  # 5 s each
    curl -s "127.0.0.1:$port/v1/models" | grep -q "\"stteval-$name\"" && { echo "$(date +%T) up"; exit 0; }
    if ! kill -0 $! 2>/dev/null; then break; fi
    sleep 5
  done
  echo "vLLM stteval-$name failed to start (logs/vllm_$name.log)"; tail -30 "logs/vllm_$name.log"; exit 1;;
down)
  pid=$(vpid "$2"); [ -z "$pid" ] && { echo "not running"; exit 0; }
  pids=$(_tree "$pid"); kill -INT "$pid"
  for i in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
  kill -9 $pids 2>/dev/null
  for i in $(seq 1 30); do kill -0 $pids 2>/dev/null || break; sleep 1; done  # GPU memory is released only when they are gone
  echo "$(date +%T) stopped stteval-$2";;
esac
