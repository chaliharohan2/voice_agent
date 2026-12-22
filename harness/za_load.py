"""South African voice agent under load: N simulated phone calls at once through the real agent (frontend/agent).

Each simulated caller, like a phone:
  1. says a recorded line (data/intl/calls/za-<lang>_<n>.wav) in real time in 32 ms frames, then silence, so the agent's
     own VAD ends the turn (its 0.6 s end-of-turn wait is part of what callers feel);
  2. the agent does what it does on the page: speech-to-text, Qwen with tools and history, the voice sentence by sentence;
  3. the caller "listens" until the agent says it is listening again (its playback clock has run out);
  4. thinks 1-3 s, then says the next line. Five lines per call (headphones order, return the air fryer, "yes", a question
     in English, thanks); then the slot starts a new call, so N calls run all the time. Languages rotate over the slots.
Calls start spread over --ramp seconds; only turns that start after the ramp are counted.

Per turn: the agent's stage times (stt_ms, language_decision_ms, llm_first_token_ms, first_audio_ms from the start of the
turn), and measured here: the VAD wait, first audio after the caller stops (what callers feel), and stalls (time the
caller's playback ran dry because the next sentence was not ready). Also GPU use and memory, CPU use, machine memory.

    python3 harness/za_load.py --n 10 20 30 40 --minutes 4 --out results/za_load/<tag>
    -> <out>/turns_n<N>.jsonl and <out>/summary.jsonl (one line per N). Stops raising N once a step clearly fails.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

ROOT = Path(__file__).resolve().parent.parent
FRAME = 512                       # 32 ms at 16 kHz, what the agent's VAD works in
TAIL_S = 1.2                      # silence after speech; the VAD needs 0.6 s of it
OUTPUT_RATE = 24000               # the agent's PCM to the client (agent/session.py)
SILENCE = np.zeros(FRAME, dtype="<i2").tobytes()
FLOW = ["order", "return", "yes", "english", "thanks"]          # the five caller lines, za_make_calls.py order

ap = argparse.ArgumentParser()
ap.add_argument("--agent", default="ws://127.0.0.1:8080/ws/voice")
ap.add_argument("--n", type=int, nargs="+", required=True, help="calls at once; several values = one step each, in order")
ap.add_argument("--minutes", type=float, default=4, help="measured time per step, after the ramp")
ap.add_argument("--ramp", type=float, default=60, help="calls start spread over this many seconds")
ap.add_argument("--langs", nargs="+", default=["zu", "xh", "en"])
ap.add_argument("--stt", default="sunflower")
ap.add_argument("--out", required=True)
ap.add_argument("--calls", default=str(ROOT / "data/intl/calls"), help="folder of the caller lines za-<lang>_<n>.wav")
ap.add_argument("--config", default="", help="free text stored with the summary")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--target-ms", type=int, default=1500, help="first audio after the caller stops, p95")
a = ap.parse_args()
OUT = Path(a.out)


def trim(x: np.ndarray) -> np.ndarray:
    """Cut leading and trailing silence (10 ms frames below -35 dB of the peak, 30 ms kept): the clip's end is the end of speech."""
    f = 160
    rms = np.sqrt(np.mean(x[: len(x) // f * f].reshape(-1, f) ** 2, axis=1))
    loud = np.flatnonzero(rms > rms.max() * 10 ** (-35 / 20))
    return x[max(0, (loud[0] - 3) * f): min(len(x), (loud[-1] + 4) * f)]


CLIPS = {}
for lang in a.langs:
    for i, step in enumerate(FLOW):
        x, sr = sf.read(Path(a.calls) / f"za-{lang}_{i}.wav", dtype="float32")
        assert sr == 16000, sr
        CLIPS[lang, step] = (np.clip(trim(x), -1, 1) * 32767).astype("<i2")


class Sampler:
    """GPU use and memory (nvidia-smi), CPU use (/proc/stat), machine memory, every 2 s."""

    def __init__(self):
        self.gpu_util, self.cpu, self.gpu_mem_gb, self.ram_gb, self.procs = [], [], 0.0, 0.0, {}
        self.stop = threading.Event()
        threading.Thread(target=self.run, daemon=True).start()

    @staticmethod
    def _cpu_times():
        v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
        return sum(v), v[3] + v[4]                                  # total, idle + iowait

    def run(self):
        last = self._cpu_times()
        while not self.stop.wait(2):
            now = self._cpu_times()
            if now[0] > last[0]:
                self.cpu.append(100 * (1 - (now[1] - last[1]) / (now[0] - last[0])))
            last = now
            try:
                q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
                util, used = [x.strip() for x in q.split(",")]
                self.gpu_util.append(float(util))
                if used.replace(".", "").isdigit():                   # [N/A] on unified-memory machines (GB10)
                    self.gpu_mem_gb = max(self.gpu_mem_gb, float(used) / 1024)
                q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5).stdout
                for line in q.strip().splitlines():
                    pid, mb = [s.strip() for s in line.split(",")]
                    try:
                        name = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()[:70]
                    except OSError:
                        name = "?"
                    self.procs[f"{pid} {name}"] = max(self.procs.get(f"{pid} {name}", 0), int(mb) / 1024)
            except Exception:   # noqa: BLE001
                pass
            m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
            self.ram_gb = max(self.ram_gb, (m["MemTotal"] - m["MemAvailable"]) / 1048576)

    def summary(self) -> dict:
        self.stop.set()
        mean = lambda v: round(float(np.mean(v)), 1) if v else None      # noqa: E731
        return {"gpu_util_mean": mean(self.gpu_util), "gpu_util_p95": round(float(np.percentile(self.gpu_util, 95)), 1) if self.gpu_util else None,
                "gpu_mem_peak_gb": round(self.gpu_mem_gb, 1), "cpu_mean": mean(self.cpu),
                "cpu_p95": round(float(np.percentile(self.cpu, 95)), 1) if self.cpu else None, "cpu_cores": os.cpu_count(),
                "ram_peak_gb": round(self.ram_gb, 1),
                "gpu_gb_by_process": {k: round(v, 1) for k, v in sorted(self.procs.items(), key=lambda kv: -kv[1])[:8]}}


class Call:
    """One phone call: a WebSocket session, the events it receives with arrival times, and the caller's playback clock."""

    def __init__(self, ws):
        self.ws, self.events, self.changed = ws, [], asyncio.Event()
        self.mark()

    def mark(self):
        self.events = []
        self.first_audio = None
        self.play_end = None
        self.stall = 0.0

    async def listen(self):
        async for m in self.ws:
            now = time.monotonic()
            if isinstance(m, bytes):
                if self.first_audio is None:
                    self.first_audio = now
                elif self.play_end is not None and now > self.play_end:
                    self.stall += now - self.play_end                 # the caller heard silence mid-reply
                self.play_end = max(now, self.play_end or now) + len(m) / 2 / OUTPUT_RATE
                continue
            self.events.append((now, json.loads(m)))
            self.changed.set()

    def find(self, kind, **match):
        for t, e in self.events:
            if e.get("type") == kind and all(e.get(k) == v for k, v in match.items()):
                return t, e
        return None, None

    async def wait_for(self, kind, timeout, **match):
        end = time.monotonic() + timeout
        while True:
            t, e = self.find(kind, **match)
            if e is not None:
                return t, e
            left = end - time.monotonic()
            if left <= 0:
                return None, None
            self.changed.clear()
            try:
                await asyncio.wait_for(self.changed.wait(), left)
            except asyncio.TimeoutError:
                pass


async def speak(call: Call, pcm: np.ndarray) -> float:
    """Send the clip in real time, then the closing silence. Returns the time the speech ended."""
    t0 = time.monotonic()
    frames = [pcm[i:i + FRAME] for i in range(0, len(pcm), FRAME)]
    for i, f in enumerate(frames):
        await call.ws.send(f.tobytes() if len(f) == FRAME else np.pad(f, (0, FRAME - len(f))).tobytes())
        await asyncio.sleep(max(0.0, t0 + (i + 1) * FRAME / 16000 - time.monotonic()))
    end = time.monotonic()
    for i in range(int(TAIL_S * 16000 / FRAME)):
        await call.ws.send(SILENCE)
        await asyncio.sleep(max(0.0, end + (i + 1) * FRAME / 16000 - time.monotonic()))
    return end


async def one_call(rows, slot, n_call, lang, measure_from, stop_at, rnd):
    async with websockets.connect(a.agent, max_size=None, open_timeout=30) as ws:
        call = Call(ws)
        listener = asyncio.create_task(call.listen())
        await ws.send(json.dumps({"type": "session.start", "customer_id": 1 + (slot + n_call) % 4, "sample_rate": 16000,
                                  "country": f"za-{lang}", "language": "auto", "stt_model": a.stt, "compare_model": None,
                                  "barge_in": False, "greet": True}))
        await call.wait_for("assistant.done", 60)
        await call.wait_for("state", 60, state="listening")
        try:
            for step in FLOW:
                if time.monotonic() >= stop_at:
                    break
                await asyncio.sleep(rnd.uniform(1.0, 3.0))           # the caller thinks
                call.mark()
                t_start = time.monotonic()
                pcm = CLIPS[lang, step]
                t_end = await speak(call, pcm)
                t_heard, _ = await call.wait_for("user.speech_stopped", 2.0)
                missed = t_heard is None or call.find("user.speech_discarded")[1] is not None
                t_done, done = (None, None) if missed else await call.wait_for("assistant.done", 90)
                if done is not None:                                  # the whole reply has been sent: let it play out
                    await call.wait_for("state", 90, state="listening")
                _, tr = call.find("user.transcript")
                _, busy = call.find("user.stt_unavailable")
                _, rl = call.find("user.reply_language")
                met = (done or {}).get("metrics") or {}
                fa = met.get("first_audio_ms")
                rows.append({"slot": slot, "call": n_call, "lang": lang, "step": step, "audio_s": round(len(pcm) / 16000, 2),
                             "counted": t_start >= measure_from,
                             "vad_ms": round((t_heard - t_end) * 1000) if t_heard else None,
                             "first_audio_after_stop_ms": round((call.first_audio - t_end) * 1000) if call.first_audio and done else None,
                             "stt_ms": met.get("stt_ms"), "language_ms": met.get("language_decision_ms"),
                             "llm_ttft_ms": met.get("llm_first_token_ms"), "first_text_ms": met.get("first_text_ms"),
                             "agent_first_audio_ms": fa,
                             "tts_first_ms": fa - met["first_text_ms"] if fa is not None and met.get("first_text_ms") is not None else None,
                             "reply_audio_s": round((done or {}).get("audio_ms", 0) / 1000, 2), "stall_ms": round(call.stall * 1000),
                             "tools": [t if isinstance(t, str) else t.get("name") for t in ((done or {}).get("tools") or [])],
                             "heard": (tr or {}).get("text"), "reply": ((done or {}).get("text") or "")[:160],
                             "reply_language": (rl or {}).get("language"), "reply_language_by": (rl or {}).get("by"),
                             "stt_unavailable": (busy or {}).get("reason"), "missed": missed, "timeout": done is None and not missed,
                             "errors": [e.get("message") for _, e in call.events if e.get("type") == "error"]})
                if done is None and not missed:
                    break                                             # the call is stuck: hang up
        finally:
            listener.cancel()


async def slot_loop(rows, slot, start_at, measure_from, stop_at):
    rnd = random.Random(a.seed * 1000 + slot)
    await asyncio.sleep(max(0.0, start_at - time.monotonic()))
    n_call = 0
    while time.monotonic() < stop_at:
        lang = a.langs[(slot + n_call) % len(a.langs)]
        try:
            await one_call(rows, slot, n_call, lang, measure_from, stop_at, rnd)
        except Exception as exc:   # noqa: BLE001
            rows.append({"slot": slot, "call": n_call, "lang": lang, "step": None, "counted": time.monotonic() >= measure_from,
                         "errors": [f"call failed: {type(exc).__name__}: {exc}"]})
            await asyncio.sleep(2)
        n_call += 1


def pct(v, q):
    v = [x for x in v if x is not None]
    return round(float(np.percentile(v, q))) if v else None


def summarise(n, rows, t_measure, t_end, machine) -> dict:
    R = [r for r in rows if r.get("counted") and r.get("step")]
    dur = max(1e-9, t_end - t_measure)
    ok = [r for r in R if not r["timeout"] and not r["missed"]]
    stage = lambda k: {"p50": pct([r[k] for r in ok], 50), "p95": pct([r[k] for r in ok], 95), "p99": pct([r[k] for r in ok], 99)}  # noqa: E731
    s = {"n": n, "config": a.config, "langs": a.langs, "stt": a.stt, "minutes": round(dur / 60, 2), "turns": len(R), "ok_turns": len(ok),
         "missed_by_vad": sum(r["missed"] for r in R), "timeouts": sum(r["timeout"] for r in R),
         "stt_unavailable": sum(bool(r.get("stt_unavailable")) for r in R), "turns_with_errors": sum(bool(r["errors"]) for r in R),
         "call_failures": sum(1 for r in rows if r.get("counted") and not r.get("step")),
         **{k: stage(k) for k in ("first_audio_after_stop_ms", "vad_ms", "stt_ms", "language_ms", "llm_ttft_ms", "tts_first_ms", "stall_ms")},
         "turns_with_stall_over_300ms": sum((r["stall_ms"] or 0) > 300 for r in ok),
         "turns_per_s": round(len(ok) / dur, 2), "reply_audio_s_per_s": round(sum(r["reply_audio_s"] for r in ok) / dur, 1), **machine}
    fa, stt = s["first_audio_after_stop_ms"]["p95"], s["stt_ms"]["p95"]
    bad = s["timeouts"] + s["call_failures"] + s["turns_with_errors"]
    # Stalls are not part of the target: they include the planned pause while a tool runs after "one moment". Whether the
    # voice keeps up is read from reply_audio_s_per_s against Sema's speech per second (rtx/za/sema_copies.py).
    s["meets_target"] = bool(fa is not None and fa <= a.target_ms and stt is not None and stt <= 400 and bad <= 0.01 * max(1, len(R)))
    s["meets_preferred"] = bool(s["meets_target"] and fa <= 1000)
    return s


async def step(n) -> dict:
    rows, sampler = [], Sampler()
    t0 = time.monotonic()
    measure_from, stop_at = t0 + a.ramp, t0 + a.ramp + a.minutes * 60
    print(f"{time.strftime('%H:%M:%S')} n={n}: ramp {a.ramp:.0f} s, measuring {a.minutes} min", flush=True)

    async def progress():
        while True:
            await asyncio.sleep(30)
            R = [r for r in rows if r.get("step")]
            print(f"   {time.monotonic() - t0:5.0f} s: {len(R)} turns, first audio p50 {pct([r['first_audio_after_stop_ms'] for r in R[-200:]], 50)} "
                  f"p95 {pct([r['first_audio_after_stop_ms'] for r in R[-200:]], 95)} ms, timeouts {sum(r['timeout'] for r in R)}", flush=True)
    prog = asyncio.create_task(progress())
    await asyncio.gather(*(slot_loop(rows, i, t0 + a.ramp * i / n, measure_from, stop_at) for i in range(n)))
    prog.cancel()
    s = summarise(n, rows, measure_from, stop_at, sampler.summary())
    with (OUT / f"turns_n{n}.jsonl").open("w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with (OUT / "summary.jsonl").open("a") as f:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"{time.strftime('%H:%M:%S')} n={n}: first audio after stop p50/p95 {s['first_audio_after_stop_ms']['p50']}/{s['first_audio_after_stop_ms']['p95']} ms, "
          f"stt p95 {s['stt_ms']['p95']}, llm first token p95 {s['llm_ttft_ms']['p95']}, voice first p95 {s['tts_first_ms']['p95']}, "
          f"stalls>300ms {s['turns_with_stall_over_300ms']}, timeouts {s['timeouts']}, errors {s['turns_with_errors']}, "
          f"GPU {s['gpu_util_mean']}% CPU {s['cpu_mean']}% -> {'MEETS' if s['meets_target'] else 'misses'} the target", flush=True)
    return s


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for n in a.n:
        s = await step(n)
        fa = s["first_audio_after_stop_ms"]["p95"]
        if fa is None or fa > 3 * a.target_ms or s["timeouts"] > 0.05 * max(1, s["turns"]):
            print(f"n={n} is far past the target; not going higher", flush=True)
            break
        await asyncio.sleep(20)                                          # let queues drain between steps


if __name__ == "__main__":
    asyncio.run(main())
