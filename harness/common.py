"""Shared constants and I/O helpers for the code-switched STT eval."""
from __future__ import annotations

import json
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
P2 = os.environ.get("STTEVAL_PHASE2") == "1"          # Phase 2 results live in results/p2, Phase 1 stays as reported
OUT = RESULTS / "p2" if P2 else RESULTS
RUNS = OUT / "runs"
SCORES = OUT / "scores"
LOGS = ROOT / "logs"

LANGS = ["en", "hi", "kn", "te", "ml", "ta", "bn"]
INDIC = ["hi", "kn", "te", "ml", "ta", "bn"]
LANG_NAMES = {"en": "English", "hi": "Hindi", "kn": "Kannada", "te": "Telugu",
              "ml": "Malayalam", "ta": "Tamil", "bn": "Bengali"}
SEED = 42
SR = 16000

# Eval sets, grouped as in plan §4.
CS_SETS = ["cs_indicvoices", "cs_vaani", "cs_diarbench", "cs_mucs", "cs_fleurs", "cs_switchlingua", "cs_inhouse"]
MONO_SETS = ["mono_fleurs", "mono_kathbath", "mono_svarah", "mono_lahaja", "mono_indicvoices"]
ROBUST_SETS = ["short", "silence", "noise_only", "noisy_cs", "telephony", "lang_switch_sequence"]
EMPTY_EXPECTED = {"silence", "noise_only", "noise_ext", "vad_noise"}


def read_jsonl(path) -> list[dict]:
    path = pathlib.Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a partial last line from a killed run
    return out


def write_jsonl(path, rows) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def append_jsonl(path, row) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # If a killed run or power cut left a partial last line, start a new one: otherwise this row would be glued to it and lost.
    heal = ""
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            heal = "" if f.read(1) == b"\n" else "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(heal + json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


class Stop:
    """Graceful stop for resumable jobs: the first SIGTERM/SIGINT lets the clip in progress finish and be saved, then the job
    exits with 143. While the model is still loading (armed=False), or on a second signal, it exits at once."""
    def __init__(self):
        import signal
        self.requested, self.armed = False, False
        signal.signal(signal.SIGTERM, self._on)
        signal.signal(signal.SIGINT, self._on)

    def _on(self, *_):
        if self.requested or not self.armed:
            raise SystemExit(143)
        self.requested = True
        print("[stop] requested: finishing the clip in progress", flush=True)


def manifest_path(eval_set: str, phase: str = "full") -> pathlib.Path:
    """phase 'full' -> data/<set>/manifest.jsonl ; 'smoke' -> data/<set>/manifest_smoke.jsonl"""
    name = "manifest.jsonl" if phase == "full" else f"manifest_{phase}.jsonl"
    return DATA / eval_set / name


def load_manifest(eval_set: str, phase: str = "full") -> list[dict]:
    rows = read_jsonl(manifest_path(eval_set, phase))
    for r in rows:
        if not os.path.isabs(r["wav"]):
            r["wav"] = str(DATA / eval_set / r["wav"])
    return rows
