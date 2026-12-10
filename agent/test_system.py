"""TEMP-CONCURRENCY-TEST: GPU use, RAM and STT / TTS / LLM memory, read on the machine the agent runs on.

Served as GET /api/test_system so the load test can run on another machine (for example DGX testing an
agent on RTX). The LLM is found by the port in LLM_URL: if a process on this machine listens there, its
memory is reported; if the LLM runs on another machine the value is null.

To remove: delete this file and the /api/test_system block in agent/server.py.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from .config import ROOT


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return ""


def _processes() -> dict[int, tuple[int, int]]:
    """pid -> (parent pid, RSS in kB) for every process."""
    procs = {}
    for line in _run(["ps", "-eo", "pid=,ppid=,rss="]).splitlines():
        parts = line.split()
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            procs[int(parts[0])] = (int(parts[1]), int(parts[2]))
    return procs


def _gpu_by_pid() -> dict[int, int]:
    """pid -> GPU memory in MiB, from nvidia-smi."""
    out = {}
    for line in _run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            out[int(parts[0])] = int(parts[1])
    return out


def _with_children(pids: set[int], procs: dict) -> set[int]:
    found = set(pids)
    grew = True
    while grew:
        grew = False
        for pid, (ppid, _) in procs.items():
            if ppid in found and pid not in found:
                found.add(pid)
                grew = True
    return found


def _gb(pids: set[int], procs: dict, gpu: dict) -> float | None:
    """GPU memory + RSS of these processes, in GB."""
    if not pids:
        return None
    rss_kb = sum(procs[p][1] for p in pids if p in procs)
    return round((sum(gpu.get(p, 0) for p in pids) * 1048576 + rss_kb * 1024) / 1e9, 2)


def _ram_gb(pids: set[int], procs: dict) -> float | None:
    """System RAM (RSS) of these processes only, in GB. No GPU memory."""
    if not pids:
        return None
    return round(sum(procs[p][1] for p in pids if p in procs) * 1024 / 1e9, 2)


def _llm_pids(llm_url: str, llm_model: str) -> set[int]:
    url = urlparse(llm_url)
    port = url.port or (443 if url.scheme == "https" else 80)
    pids = {int(p) for p in re.findall(r"pid=(\d+)", _run(["ss", "-ltnp", f"sport = :{port}"]))}
    if not pids and url.hostname in ("127.0.0.1", "localhost", "::1"):
        # Ollama runs as its own user, so ss cannot show its pid: find it by name
        pids = {int(p) for p in _run(["pgrep", "-f", "llama-server|ollama serve"]).split()}
    if not pids and llm_model:
        # A vLLM server run by another user (or in a container): ss cannot show its pid, but
        # command lines are readable by everyone, so find it by the model it was started with.
        # (Matching "vllm" alone would also match the STT server, which is vLLM too.)
        pids = {int(p) for p in _run(["pgrep", "-f", re.escape(llm_model)]).split()}
    return pids


def snapshot(llm_url: str, llm_model: str = "") -> dict:
    procs, gpu = _processes(), _gpu_by_pid()
    out: dict = {"gpu_util_pct": None, "ram_used_gb": None, "stt_mem_gb": None, "tts_mem_gb": None, "llm_mem_gb": None,
                 "stt_ram_gb": None, "tts_ram_gb": None, "llm_ram_gb": None}
    util = _run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]).strip().splitlines()
    if util and util[0].strip().isdigit():
        out["gpu_util_pct"] = int(util[0].strip())
    try:
        info = {k.rstrip(":"): int(v) for k, v, *_ in (line.split() for line in Path("/proc/meminfo").read_text().splitlines())}
        out["ram_used_gb"] = round((info["MemTotal"] - info["MemAvailable"]) * 1024 / 1e9, 2)
    except (OSError, KeyError, ValueError):
        pass
    try:
        groups = (ROOT / "logs" / "models.pid").read_text().split()   # "<stt pgid> <tts pgid>", written by scripts/start_models.sh
    except OSError:
        groups = []
    for name, pgid in zip(("stt", "tts"), groups):
        pids = {int(p) for p in _run(["pgrep", "-g", pgid]).split()}
        out[f"{name}_mem_gb"] = _gb(pids, procs, gpu)
        out[f"{name}_ram_gb"] = _ram_gb(pids, procs)
    llm = _with_children(_llm_pids(llm_url, llm_model), procs)
    out["llm_mem_gb"] = _gb(llm, procs, gpu)
    out["llm_ram_gb"] = _ram_gb(llm, procs)
    return out
