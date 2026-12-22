#!/usr/bin/env bash
# The South African load test on this server. From the repository root, after rtx/za/setup.sh:   rtx/za/run.sh
# About 1 to 1.5 hours. It starts SunflowerASR (vLLM), Sema (Ray Serve) and the agent next to the running Qwen, measures,
# stops what it started (only that: everything it starts carries STTEVAL_JOB=1), and packs rtx/za/results/<time>.tar.gz.
# Qwen itself is only used, never restarted or changed.
#   1. checks: GPU, Qwen, agent, ports free            5. a short smoke test (3 calls); stops here if it fails
#   2. GPU state before                                 6. one call alone (the floor), then 10, 20, ... calls at once
#   3. SunflowerASR up                                  7. GPU state after, logs, results file
#   4. how many Sema copies make the most speech, then Sema up with that many
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
[ -f rtx/za/settings.env ] || { echo "rtx/za/settings.env is missing: copy rtx/za/settings.example.env and fill it in"; exit 1; }
set -a; . rtx/za/settings.env; set +a
. rtx/za/paths.sh
[ -x rtx/za/envs/agent/bin/python ] && [ -x intl/envs/f5/bin/python ] || { echo "run rtx/za/setup.sh first"; exit 1; }
STAMP=$(date +%Y%m%d_%H%M)
OUT=$ROOT/rtx/za/results/$STAMP
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
say() { echo "$(date +%T) $*"; }

PY=${AGENT_PY:-$ROOT/rtx/za/envs/agent/bin/python}
export VLLM_VENV=${VLLM_VENV:-$ROOT/rtx/za/envs/vllm}
export SURVEY_MODELS=${SURVEY_MODELS:-$HF_HOME/hub}      # SunflowerASR from the Hugging Face cache
# SunflowerASR: KV 4G let only ~3 transcriptions run at once on the RTX (22 Dec log); 8G gives ~6. Settable in settings.env.
export STT_MAX_SEQS=64 STT_KV=${STT_KV:-8G} MEM_FLOOR_GB=4 HF_HUB_OFFLINE=1 STTEVAL_JOB=1
export LLM_URL LLM_MODEL LLM_API_KEY="${LLM_API_KEY:-}" LLM_KEY_ENV_FILE=/dev/null
export AGENT_HTTP_PORT=${AGENT_HTTP_PORT:-8180} AGENT_HTTPS_PORT=${AGENT_HTTPS_PORT:-8553}   # the agent (8080/8443 are taken on the RTX)
AGENT_WS=ws://127.0.0.1:$AGENT_HTTP_PORT/ws/voice
# 22 Dec changes (after the first full run): the reply language comes from a code at the start of Qwen's reply instead of a
# separate Qwen call each turn, and the voice is asked for each sentence only when playback needs it (2 s ahead).
export REPLY_LANG_MODE=${REPLY_LANG_MODE:-inline} TTS_LEAD_S=${TTS_LEAD_S:-2.0}
export SESSIONS_DIR=$STORE/sessions                              # the agent saves every turn's audio: several GB in an hour
export AGENT_HOST=127.0.0.1                                        # the test talks to the agent inside this machine only
export STORE_DB=$STORE/store.db                          # a throwaway shop: test calls make orders and returns
STEPS=${LOAD_STEPS:-10 20 30 40 50 60 80}
MINUTES=${LOAD_MINUTES:-4}
AGENT_PID=

finish() {
  say "stopping what this script started"
  [ -n "$AGENT_PID" ] && kill "$AGENT_PID" 2>/dev/null
  (cd frontend && $PY -m agent.tts_models unload >/dev/null 2>&1; $PY -m agent.stt_models unload sunflower >/dev/null 2>&1)
  sleep 5
  nvidia-smi > "$OUT/gpu_after.txt" 2>&1
  cp frontend/logs/sunflower.log frontend/logs/sema.log "$OUT/" 2>/dev/null
  tar -czf "$ROOT/rtx/za/results/$STAMP.tar.gz" -C "$ROOT/rtx/za/results" "$STAMP"
  say "results: rtx/za/results/$STAMP.tar.gz  (send this file)"
}
trap finish EXIT

wait_ready() {   # kind (stt_models|tts_models), key
  for _ in $(seq 300); do
    s=$(cd frontend && $PY -c "from agent import servers, $1 as m; print(servers.status('$2', m.MODELS['$2']))")
    [ "$s" = ready ] && return 0
    [ "$s" = loading ] || { say "$2: $s"; return 1; }
    sleep 3
  done
  return 1
}

say "1. checks"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu --format=csv | tee "$OUT/gpu_summary_before.csv"
nproc; free -g
$PY - <<'EOF' || { echo "Qwen does not answer at LLM_URL: check rtx/za/settings.env"; exit 1; }
import os, time, httpx
h = {"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"} if os.environ.get("LLM_API_KEY") else {}
t = time.time()
r = httpx.post(os.environ["LLM_URL"].rstrip("/") + "/chat/completions", headers=h, timeout=60, json={
    "model": os.environ["LLM_MODEL"], "max_tokens": 8, "messages": [{"role": "user", "content": "Say OK."}],
    "chat_template_kwargs": {"enable_thinking": False}})
r.raise_for_status()
print("Qwen answers:", r.json()["choices"][0]["message"]["content"].strip()[:20], f"({time.time() - t:.2f} s)")
EOF
(cd frontend && $PY -c "from agent.config import Settings; from agent.server import create_app; create_app(Settings())") \
  || { echo "the agent's Python environment is incomplete (see above): run rtx/za/setup.sh again"; exit 1; }
echo "agent: builds"
for p in 8072 8068 $AGENT_HTTP_PORT $AGENT_HTTPS_PORT; do
  if ss -ltn "( sport = :$p )" | grep -q LISTEN; then echo "port $p is in use: stop what uses it, or tell Claude"; exit 1; fi
done

say "2. GPU state before"
nvidia-smi > "$OUT/gpu_before.txt" 2>&1
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >> "$OUT/gpu_before.txt" 2>&1

say "3. SunflowerASR (vLLM, up to $STT_MAX_SEQS requests at once)"
(cd frontend && $PY -m agent.stt_models load sunflower)
wait_ready stt_models sunflower || { say "SunflowerASR did not start: see frontend/logs/sunflower.log"; exit 1; }

say "4. Sema: how many copies"
COPIES=$($PY rtx/za/sema_copies.py "$OUT/sema_copies.json" | tee /dev/stderr | sed -n 's/^best copies: //p')
COPIES=${COPIES:-1}
say "Sema with $COPIES copies"
(cd frontend && SERVE_REPLICAS=$COPIES $PY -m agent.tts_models load sema)
wait_ready tts_models sema || { say "Sema did not start: see frontend/logs/sema.log"; exit 1; }

say "   the agent"
rm -f "$STORE"/store.db*
(cd frontend && exec $PY -m agent > "$OUT/agent.log" 2>&1) &
AGENT_PID=$!
for _ in $(seq 60); do curl -s -m 3 http://127.0.0.1:$AGENT_HTTP_PORT/api/health?country=za-zu | grep -q '"model_server":"ready"' && break; sleep 2; done
curl -s -m 3 http://127.0.0.1:$AGENT_HTTP_PORT/api/health?country=za-zu | grep -q '"model_server":"ready"' || { say "the agent is not ready:"; curl -s -m 3 http://127.0.0.1:$AGENT_HTTP_PORT/api/health?country=za-zu; exit 1; }

say "5. smoke test: 3 calls"
$PY harness/za_load.py --agent "$AGENT_WS" --n 3 --ramp 3 --minutes 1.5 --calls rtx/za/calls --out "$OUT/smoke" --config "smoke, $COPIES Sema copies"
$PY - "$OUT/smoke/summary.jsonl" <<'EOF' || { echo "The smoke test failed: stopping. Send the results file."; exit 1; }
import json, sys
s = json.loads(open(sys.argv[1]).read().splitlines()[-1])
ok = s["ok_turns"] > 0 and s["timeouts"] == 0 and s["call_failures"] == 0
print("smoke test", "passed" if ok else "FAILED", {k: s[k] for k in ("turns", "ok_turns", "timeouts", "call_failures", "turns_with_errors")})
sys.exit(0 if ok else 1)
EOF

say "6. one call alone, then $STEPS calls at once ($MINUTES min each)"
$PY harness/za_load.py --agent "$AGENT_WS" --n 1 --ramp 5 --minutes 3 --calls rtx/za/calls --out "$OUT/load" --config "alone, $COPIES Sema copies, reply language $REPLY_LANG_MODE, voice lead ${TTS_LEAD_S}s"
$PY harness/za_load.py --agent "$AGENT_WS" --n $STEPS --minutes "$MINUTES" --calls rtx/za/calls --out "$OUT/load" --config "$COPIES Sema copies, reply language $REPLY_LANG_MODE, voice lead ${TTS_LEAD_S}s"
say "7. done"
