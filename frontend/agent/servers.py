"""Start, stop and check the local model servers (speech to text and text to speech), with a memory check before every start.

The machine shares one memory pool between CPU and GPU with other people's jobs, and crashes if it fills up. A model is
only started if the memory watchdog's floor stays free afterwards. The servers outlive the agent (pid files in run/).
Only the standard library: ctl.sh runs this with the system Python.

A registry is {key: spec}. Spec fields: label, port, need_gb, cmd (or external: True), mark (a word of the command line that
identifies our process), env, countries, engine, eval_only, note.
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

FRONTEND = Path(__file__).resolve().parent.parent
PROJECT = FRONTEND.parent
NYALA = PROJECT.parent
RUN = FRONTEND / "run"
LOGS = FRONTEND / "logs"
FLOOR_GB = float(os.environ.get("MEM_FLOOR_GB", "30"))   # harness/memguard.sh kills our jobs below this

PARLER_VENV = Path(os.environ.get("PARLER_VENV") or NYALA / "voice_agent_cascade/.venv-tts")   # Indic Parler-TTS, read-only
VLLM = Path(os.environ.get("VLLM_VENV") or NYALA / "voice_agent_theobroma/.venv") / "bin"   # vLLM 0.32, used read-only
OMNI = PROJECT / "intl/envs/omni/bin"                     # vLLM 0.34 + vLLM-Omni 0.34
REGISTRIES: dict[str, dict] = {}                          # "stt" / "tts": filled by stt_models.py and tts_models.py


def vllm_cmd(model: str, port: int, *extra: str, name: str) -> list[str]:
    return [str(VLLM / "vllm"), "serve", model, "--host", "127.0.0.1", "--port", str(port), "--served-model-name", name,
            "--max-num-seqs", os.environ.get("STT_MAX_SEQS", "8"), "--gpu-memory-utilization", "0.15",
            "--kv-cache-memory-bytes", os.environ.get("STT_KV", "1G"), *extra]          # raised for load tests (rtx/za/run.sh)


def omni_cmd(model: str, port: int, name: str, *extra: str) -> list[str]:
    return [str(OMNI / "vllm"), "serve", model, "--omni", "--host", "127.0.0.1", "--port", str(port), "--served-model-name", name, "--trust-remote-code", *extra]


def ray_cmd(key: str, env: str, port: int) -> list[str]:
    return [str(PROJECT / f"intl/envs/{env}/bin/python"), str(PROJECT / "intl/serving/server.py"), key, "--port", str(port)]


def url(spec: dict) -> str:
    return f"http://127.0.0.1:{spec['port']}"


def available_gb() -> float:
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1048576


def pid(key: str, spec: dict) -> int | None:
    """The server's pid if it is alive and really is our server (pids get reused)."""
    try:
        p = int((RUN / f"{key}.pid").read_text())
        words = Path(f"/proc/{p}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except (OSError, ValueError):
        return None
    return p if spec["mark"] in words else None


def _healthy(spec: dict) -> bool:
    try:
        with urllib.request.urlopen(url(spec) + "/health", timeout=1) as r:
            body = r.read()
            return r.status == 200 and (spec.get("external") or not body.strip() or b'"ok"' in body or b'"healthy"' in body)   # vLLM answers with an empty body, vLLM-Omni with "healthy"
    except OSError:
        return False


def status(key: str, spec: dict) -> str:
    """off | loading | ready | failed"""
    if spec.get("external"):
        return "ready" if _healthy(spec) else "off"
    if pid(key, spec) is None:
        return "failed" if (RUN / f"{key}.pid").exists() else "off"
    return "ready" if _healthy(spec) else "loading"


def load(key: str, spec: dict) -> str | None:
    """Start a server. Returns None, or the reason it was not started."""
    if status(key, spec) in ("ready", "loading"):
        return None
    if spec.get("external"):
        return f"{spec['label']} is started separately: serving/ctl.sh start"
    # memory that models still loading have yet to take
    pending = sum(s["need_gb"] for reg in REGISTRIES.values() for k, s in reg.items() if k != key and status(k, s) == "loading")
    free = available_gb() - pending
    need = spec["need_gb"]
    if free - need < FLOOR_GB:
        return (f"Not enough memory for {spec['label']}: it needs about {need} GB, and {max(0, free - FLOOR_GB):.0f} GB "
                f"can be used safely right now. Unload another model first.")
    RUN.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / f"{spec.get('log', key)}.log", "w")
    bindir = str(Path(spec["cmd"][0]).parent)
    env = {**os.environ, "STTEVAL_JOB": "1", "TOKENIZERS_PARALLELISM": "false", **spec.get("env", {})}
    if bindir.endswith(("theobroma/.venv/bin", "omni/bin")):      # vLLM looks for its helpers on the path
        env.update(PATH=f"{bindir}:/usr/local/cuda/bin:{env.get('PATH', '')}", CUDA_HOME=env.get("CUDA_HOME", "/usr/local/cuda"), HF_HUB_OFFLINE="1")
    p = subprocess.Popen(spec["cmd"], cwd=spec.get("cwd", PROJECT), env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    (RUN / f"{key}.pid").write_text(str(p.pid))
    return None


def _group_alive(p: int) -> bool:
    """Any process of the server's group, its helpers included, that is not just waiting to be reaped."""
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if fields[2] == str(p) and fields[0] != "Z":
            return True
    return False


def unload(key: str, spec: dict, wait: float = 90) -> None:
    if spec.get("external"):
        return                           # not ours to stop
    p = pid(key, spec)
    if p is not None:
        os.kill(p, signal.SIGTERM)       # the server stops its own helpers (vLLM, Ray) on the way out
        end = time.time() + wait
        while time.time() < end:
            _reap()
            if pid(key, spec) is None:
                break
            time.sleep(0.5)
        end = time.time() + 15           # GPU memory is free only once the helpers are gone too
        while _group_alive(p) and time.time() < end:
            time.sleep(0.5)
        if _group_alive(p):
            os.killpg(p, signal.SIGKILL)
    if key == "e4b":                     # if it was killed while loading, its vLLM server can be left behind
        subprocess.run([str(PROJECT / "harness/vllm_ctl.sh"), "down", "gemma-e4b"], capture_output=True)
    (RUN / f"{key}.pid").unlink(missing_ok=True)


def _reap() -> None:
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        pass


def snapshot(registry: dict) -> dict:
    return {"available_gb": round(available_gb()), "usable_gb": round(max(0, available_gb() - FLOOR_GB)),
            "models": [{"key": k, "label": s["label"], "need_gb": s["need_gb"], "status": status(k, s), "external": bool(s.get("external")),
                        "countries": s["countries"], "engine": s["engine"], "eval_only": bool(s.get("eval_only")), "note": s.get("note", "")}
                       for k, s in registry.items()]}


def print_status(registry: dict) -> None:
    s = snapshot(registry)
    print(f"memory: {s['available_gb']} GB available, {s['usable_gb']} GB usable above the {FLOOR_GB:.0f} GB floor")
    for m in s["models"]:
        print(f"  {m['key']:12s} {m['status']:8s} {m['engine']}{'  [evaluation only]' if m['eval_only'] else ''}")
