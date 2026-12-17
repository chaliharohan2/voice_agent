#!/usr/bin/env bash
# STT server (Ray Serve + Hima). Settings (environment, defaults in brackets):
#   STT_HOST [127.0.0.1]  STT_PORT [8040]  HIMA_REPLICAS [1]  HIMA_GPU_SHARE [0.25]  HIMA_MAX_BATCH [16]
#   HIMA_BATCH_WAIT_MS [10]  HIMA_MAX_BATCH_SECONDS [240]  HIMA_MEM_GB [12, per replica]  HIMA_MAX_ONGOING [32]  HIMA_MAX_QUEUED [32, per ingress replica]  HIMA_KEEP_MARGIN [0 = off]  INGRESS_REPLICAS [2]  STT_REQUEST_TIMEOUT_S [2.5]
# Usage: serving/ctl.sh start | stop | status | restart
set -euo pipefail
cd "$(dirname "$0")"
HERE=$(pwd); ROOT=$(dirname "$HERE")
mkdir -p run "$ROOT/logs"
PIDF=run/serve.pid; LOG="$ROOT/logs/serve.log"; PORT=${STT_PORT:-8040}
export PATH="$HERE/.venv/bin:/usr/local/cuda/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 STTEVAL_JOB=1
alive() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
case "${1:-status}" in
  start)
    alive && { echo "already running (pid $(cat $PIDF))"; exit 0; }
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [ "$avail" -lt 40 ] && { echo "only ${avail} GB free; not starting"; exit 1; }
    setsid nohup "$HERE/.venv/bin/python" -W ignore "$HERE/serve.py" >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    for _ in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then echo "up on :$PORT (pid $(cat $PIDF))"; exit 0; fi
      alive || { echo "failed; see $LOG"; tail -20 "$LOG"; exit 1; }
      sleep 1
    done
    echo "not healthy after 180 s; see $LOG"; exit 1;;
  stop)
    alive || { echo "not running"; rm -f "$PIDF"; exit 0; }
    kill -TERM "$(cat $PIDF)"
    for _ in $(seq 1 60); do alive || break; sleep 1; done
    alive && kill -KILL "$(cat $PIDF)"
    rm -f "$PIDF"; echo "stopped";;
  restart) "$HERE/ctl.sh" stop; "$HERE/ctl.sh" start;;
  status)
    if alive; then echo "running (pid $(cat $PIDF))"; curl -s "http://127.0.0.1:$PORT/health"; echo; else echo "not running"; fi;;
esac
