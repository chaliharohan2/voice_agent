"""How many copies of Sema on the GPU make the most speech per second? Loads Sema with 1, 2, 3, 4 (and 6) copies in turn, sends
8 sentences at a time for 45 s, and writes the speech made per second and the time per sentence.

    python rtx/za/sema_copies.py <out.json>       (from the repository root, with the agent's Python; the model is unloaded after)
Prints the best number of copies on the last line, for run.sh.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
from agent import servers, tts_models  # noqa: E402

# Replies as the agent sends them (numbers spelled out), a few per language.
SENTENCES = [
    ("zu", "Sawubona Maya, ngingakusiza ngani namuhla?"), ("zu", "I-order yakho isithunyelwe, izofika kusasa ntambama."),
    ("zu", "Uzobuyiselwa imali engu-one hundred seven dollars and ninety nine cents. Ngiqhubeke?"),
    ("xh", "Molo Maya, ndingakunceda ngantoni namhlanje?"), ("xh", "I-order yakho ithunyelwe, iza kufika ngomso emva kwemini."),
    ("xh", "Uxolo ngokuba impahla yakho ifike yonakele."),
    ("en", "Hi Maya, how can I help you today?"), ("en", "Your order has shipped and should arrive tomorrow afternoon."),
    ("en", "You will get one hundred seven dollars and ninety nine cents back. Shall I go ahead?"),
]
AT_ONCE, SECONDS = 8, 45
VOICE = next(v["name"] for v in tts_models.MODELS["sema"]["voices"] if v.get("default"))


def ready(timeout=900):
    end = time.time() + timeout
    while time.time() < end:
        s = servers.status("sema", tts_models.MODELS["sema"])
        if s == "ready":
            return True
        if s != "loading":
            return False
        time.sleep(3)
    return False


def say(lang, text):
    body = json.dumps(tts_models.request("sema", text, VOICE, lang, lang, 0.7, 24000, group="za")).encode()
    t = time.time()
    with urllib.request.urlopen(urllib.request.Request(tts_models.url("sema") + "/v1/audio/speech", body, {"Content-Type": "application/json"}), timeout=300) as r:
        n = len(r.read())
    return time.time() - t, n / 2 / 24000


def gpu_used_mib():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=20).stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def keep_log(copies):
    """Sema's log of this try, next to the results (the next start overwrites frontend/logs/sema.log)."""
    log = servers.LOGS / "sema.log"
    if log.exists():
        shutil.copy(log, OUT.parent / f"sema_copies_{copies}.log")
        return log.read_text(errors="replace")
    return ""


def why(text):
    """The last line of the log that says what went wrong."""
    lines = [l.strip() for l in text.splitlines() if any(w in l for w in ("Error", "error", "out of memory", "Killed", "insufficient"))]
    return lines[-1][-300:] if lines else ""


def measure(copies):
    os.environ["SERVE_REPLICAS"] = str(copies)
    before = gpu_used_mib()
    problem = tts_models.load("sema")
    if problem or not ready():
        text = keep_log(copies)
        tts_models.unload("sema")
        return {"copies": copies, "error": str(problem or "did not start"), "why": why(text), "gpu_used_mib_before": before}
    try:
        with ThreadPoolExecutor(AT_ONCE) as pool:                    # warm every copy up
            list(pool.map(lambda s: say(*s), SENTENCES[:max(AT_ONCE, 2 * copies)] * 2))
        lock, times, audio, stop = threading.Lock(), [], [0.0], time.time() + SECONDS
        t0 = time.time()

        def client(i):
            k = i
            while time.time() < stop:
                dt, sec = say(*SENTENCES[k % len(SENTENCES)])
                with lock:
                    times.append(dt)
                    audio[0] += sec
                k += AT_ONCE
        with ThreadPoolExecutor(AT_ONCE) as pool:
            list(pool.map(client, range(AT_ONCE)))
        wall = time.time() - t0
        after = gpu_used_mib()
        times.sort()
        return {"copies": copies, "speech_s_per_s": round(audio[0] / wall, 2), "sentences": len(times),
                "sentence_s_p50": round(times[len(times) // 2], 2), "sentence_s_p95": round(times[int(0.95 * (len(times) - 1))], 2),
                "sema_gpu_mib": after - before if after and before else None}
    finally:
        keep_log(copies)
        tts_models.unload("sema")
        time.sleep(5)


OUT = Path(sys.argv[1]) if __name__ == "__main__" else Path("sema_copies.json")

if __name__ == "__main__":
    out = OUT
    results = []
    for copies in (1, 2, 3, 4, 6):
        r = measure(copies)
        results.append(r)
        print(json.dumps(r), flush=True)
        if "error" in r:
            break                                                        # more copies will not fit either
        good = [x for x in results if "error" not in x]
        if len(good) >= 2 and good[-1]["speech_s_per_s"] < 1.05 * max(x["speech_s_per_s"] for x in good[:-1]):
            break                                                        # more copies stopped helping
    out.write_text(json.dumps(results, indent=1))
    good = [x for x in results if "error" not in x]
    best = max(good, key=lambda x: x["speech_s_per_s"]) if good else {"copies": 1}
    print(f"best copies: {best['copies']}")
