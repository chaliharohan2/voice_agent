#!/usr/bin/env bash
# Memory watchdog for the DGX Spark (GB10: CPU and GPU share one ~121 GB pool; >100 GB used crashes the box).
# If MemAvailable < FLOOR_GB, SIGKILL only THIS project's jobs:
#   - processes with STTEVAL_JOB=1 in their environment (every launcher here sets it; children such as vLLM engine cores
#     and Ray workers inherit it), or
#   - processes whose command line names the project folder,
# never VS Code, Claude, shells or this script. (Until 9 Dec 2026 any process whose working folder was inside the project
# was killed too; that also hit a VS Code server process, so that rule is gone.)
# Usage: nohup harness/memguard.sh 30 > logs/memguard.log 2>&1 &
FLOOR_GB=${1:-25}
PROJ=$(cd "$(dirname "$0")/.." && pwd)
ME=$(id -u)
echo "$(date '+%F %T') memguard up, floor ${FLOOR_GB} GB available (pid $$)"
peak_used=0
while true; do
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  total=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
  used=$((total-avail))
  if [ "$used" -gt "$peak_used" ]; then peak_used=$used; echo "$(date '+%F %T') new peak used ${used} GB (avail ${avail})"; fi
  if [ "$avail" -lt "$FLOOR_GB" ]; then
    echo "$(date '+%F %T') MemAvailable ${avail} GB < ${FLOOR_GB} GB — killing project jobs"
    for d in /proc/[0-9]*; do
      p=${d#/proc/}; [ "$p" = "$$" ] && continue
      [ "$(stat -c %u "$d" 2>/dev/null)" = "$ME" ] || continue
      cmd=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null) || continue
      case "$cmd" in *memguard.sh*|*.vscode-server*|*claude*|bash*|-bash*|*/bash\ *|"") continue;; esac
      if tr '\0' '\n' < "$d/environ" 2>/dev/null | grep -qx "STTEVAL_JOB=1" || case "$cmd" in *"$PROJ"*) true;; *) false;; esac; then
        echo "  kill -9 $p: ${cmd:0:160}"; kill -9 "$p" 2>/dev/null
      fi
    done
    sleep 10
  fi
  sleep 1
done
