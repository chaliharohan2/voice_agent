#!/usr/bin/env bash
# The speech model test frontend.   usage: frontend/ctl.sh start | stop | status
# Starts the memory watchdog, the speech models, one voice model and the web page (https :8443, http :8080).
# COUNTRY picks what is loaded at the start: in (default: Flex, Hima, Whisper, Parler), th, my, gulf, or za-<language> for South
# Africa (za-zu, za-xh, za-st, za-tn, za-ts, za-af, za-en; za = za-zu) (that country's
# default models, see agent/markets.py). Everything else is
# loaded from the page. MODELS="..." and TTS=... override the choice; COUNTRY=none loads nothing.
# The agent runs in AGENT_VENV (default: voice_agent_cascade's environment, used read-only).
cd "$(dirname "$0")" || exit 1
AGENT_VENV=$(cd "${AGENT_VENV:-../../voice_agent_cascade/.venv}" && pwd)   # Python of the agent and Parler
export PYTHONDONTWRITEBYTECODE=1 STTEVAL_JOB=1
mkdir -p logs run
alive() { [ -f "run/$1.pid" ] && tr '\0' ' ' 2>/dev/null < "/proc/$(cat "run/$1.pid")/cmdline" | grep -q -- "$2"; }
guard() { ps -eo args | grep -q "^bash harness/memguard.sh"; }
start_one() { # name, match, command...
  local name=$1 match=$2; shift 2
  alive "$name" "$match" && { echo "$name is already running"; return; }
  setsid nohup "$@" > "logs/$name.log" 2>&1 < /dev/null &
  echo $! > "run/$name.pid"; echo "$name starting"
}
stop_one() {
  if alive "$1" "$2"; then
    kill -TERM "$(cat "run/$1.pid")"
    for _ in $(seq 1 40); do alive "$1" "$2" || break; sleep 0.5; done
    alive "$1" "$2" && kill -KILL "$(cat "run/$1.pid")"
  fi
  rm -f "run/$1.pid"; echo "$1 stopped"
}
case "${COUNTRY:-in}" in
  in) M="flex hima w0" T=parler;;
  th|my|gulf|za-zu|za-xh|za-st|za-tn|za-ts|za-af|za-en) IFS='|' read -r M T < <(python3 -c "from agent.markets import MARKETS as m; print(m['$COUNTRY']['stt'] + ' ' + m['$COUNTRY']['compare'] + '|' + m['$COUNTRY']['tts'])");;
  za) COUNTRY=za-zu; IFS='|' read -r M T < <(python3 -c "from agent.markets import MARKETS as m; print(m['za-zu']['stt'] + ' ' + m['za-zu']['compare'] + '|' + m['za-zu']['tts'])");;
  none) M="" T="";;  *) echo "COUNTRY must be in, th, my, gulf, za (= za-zu), za-zu, za-xh, za-st, za-tn, za-ts, za-af, za-en or none"; exit 1;;
esac
case "$1" in
start)
  guard || (cd .. && setsid nohup bash harness/memguard.sh 30 > logs/memguard.log 2>&1 < /dev/null &)
  busy() { ss -ltn "( sport = :$1 )" | grep -q LISTEN; }
  if ! alive agent "-m agent" && { busy 8080 || busy 8443; }; then echo "port 8080 or 8443 is in use (another voice agent?)"; exit 1; fi
  if ! alive parler "-m tts_server" && busy 8093; then echo "port 8093 is in use (another text-to-speech server?)"; exit 1; fi
  M=${MODELS:-$M} T=${TTS:-$T}
  [ -n "$M" ] && python3 -m agent.stt_models load $M
  [ -n "$T" ] && python3 -m agent.tts_models load $T
  start_one agent "-m agent" "$AGENT_VENV/bin/python" -m agent
  for i in $(seq 1 120); do curl -s -m 5 "http://127.0.0.1:8080/api/health?country=${COUNTRY:-in}" | grep -q '"model_server":"ready"' && break; [ "$COUNTRY" = none ] && [ $i -gt 5 ] && break; sleep 2; done
  ./ctl.sh status;;
stop)
  stop_one agent "-m agent"; python3 -m agent.tts_models unload; python3 -m agent.stt_models unload;;
status)
  alive agent "-m agent" && echo "page: up" || echo "page: down"
  guard && echo "memory watchdog: up" || echo "memory watchdog: DOWN"
  python3 -m agent.stt_models status; python3 -m agent.tts_models status
  curl -s -m 5 "http://127.0.0.1:8080/api/health?country=${COUNTRY:-in}"; echo
  for a in $(hostname -I); do case $a in 172.*|*:*) ;; *) echo "open https://$a:8443/";; esac; done;;
*) echo "usage: $0 start|stop|status"; exit 1;;
esac
