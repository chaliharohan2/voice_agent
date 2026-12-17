"""What happens when the caller pauses in the middle of a sentence, with interruption off and on.

Makes two halves of a sentence with the loaded voice, streams half A, then G seconds of
silence, then half B, like a microphone (100 ms chunks, silence between and after; i.e. perfect
echo cancellation), and prints what the agent heard and answered.

usage: python3 frontend/tests/pause.py [--country gulf --stt coherear --tts voxcpm2] [--gaps 0.8 1.2 2 3]
"""
import argparse
import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import soxr
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import tts_models  # noqa: E402

SENTENCES = [
    ("I placed an order last week and I wanted to know", "when the wireless headphones will be delivered."),
    ("Could you tell me what your return policy is", "for headphones that I have already opened?"),
]
CHUNK = 1600  # 100 ms at 16 kHz


def speak(key: str, text: str, home: str) -> np.ndarray:
    body = json.dumps(tts_models.request(key, text, "", "en", home, 0.7, 24000)).encode()
    req = urllib.request.Request(tts_models.url(key) + "/v1/audio/speech", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        rate = int(r.headers.get("x-audio-sample-rate") or 24000)
        x = np.frombuffer(r.read(), dtype="<i2").astype(np.float32) / 32768
    x = soxr.resample(x, rate, 16000)
    loud = np.flatnonzero(np.abs(x) > 0.02 * np.abs(x).max())   # cut the silence the voice leaves at both ends
    x = x[max(0, loud[0] - 800): loud[-1] + 800]
    return (np.clip(x / max(1e-3, np.abs(x).max()) * 0.6, -1, 1) * 32767).astype("<i2")


async def trial(a, part_a: np.ndarray, part_b: np.ndarray, gap: float, barge: bool) -> dict:
    events, t0 = [], [None]
    async with websockets.connect("ws://127.0.0.1:8080/ws/voice", max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.start", "customer_id": 1, "sample_rate": 16000, "stt_model": a.stt,
                                  "country": a.country, "language": a.language, "compare_model": None, "greet": a.greet,
                                  "barge_in": barge}))
        state = {"done": 0, "play_until": 0.0, "audio": 0, "last_turn_done": False}

        async def listen():
            async for m in ws:
                now = time.monotonic()
                if isinstance(m, bytes):
                    continue
                e = json.loads(m)
                t = e["type"]
                rel = round(now - t0[0], 2) if t0[0] else None
                if t == "user.transcript":
                    events.append((rel, "heard", e["text"]))
                elif t == "assistant.interrupted":
                    events.append((rel, "agent stopped", f"after {e.get('heard_ms')} ms of its speech"))
                elif t == "tool.call":
                    events.append((rel, "tool", e.get("name")))
                elif t == "user.speech_discarded":
                    events.append((rel, "discarded", e.get("speech_ms")))
                elif t == "assistant.audio_start" or (t == "assistant.state" and False):
                    pass
                elif t == "assistant.done":
                    events.append((rel, "agent said", e["text"]))
                    state["play_until"] = max(state["play_until"], now + e.get("audio_ms", 0) / 1000)
                    if rel is not None:      # the greeting does not count as the answer
                        state["done"] += 1
                elif t == "error":
                    events.append((rel, "error", e.get("message")))

        task = asyncio.create_task(listen())
        await asyncio.sleep(6.0 if a.greet else 1.0)
        silence = np.zeros(CHUNK, dtype="<i2")
        stream = [part_a, np.zeros(int(gap * 16000), dtype="<i2"), part_b]
        pcm = np.concatenate(stream)
        t_start = time.monotonic()
        t0[0] = t_start + part_a.size / 16000   # times are counted from the end of half A
        for i in range(0, pcm.size, CHUNK):
            await ws.send(pcm[i:i + CHUNK].tobytes())
            await asyncio.sleep(max(0, t_start + (i + CHUNK) / 16000 - time.monotonic()))
        # keep the "microphone" open until the agent has answered and finished speaking
        end = time.monotonic() + a.wait
        quiet_since = None
        while time.monotonic() < end:
            await ws.send(silence.tobytes())
            await asyncio.sleep(0.1)
            idle = state["done"] and time.monotonic() > state["play_until"] + 1.5
            quiet_since = (quiet_since or time.monotonic()) if idle else None
            if quiet_since and time.monotonic() - quiet_since > 1.0:
                break
        task.cancel()
    return {"gap": gap, "barge_in": barge, "events": events}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", default="gulf")
    ap.add_argument("--stt", default="coherear")
    ap.add_argument("--tts", default="voxcpm2")
    ap.add_argument("--home", default="ar", help="language of the reference voice")
    ap.add_argument("--language", default="en")
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.8, 1.2, 2.0, 3.0])
    ap.add_argument("--sentence", type=int, nargs="+", help="which of SENTENCES (0, 1); default all")
    ap.add_argument("--modes", default="off,on", help="interruption off, on or both")
    ap.add_argument("--greet", action="store_true", help="let the agent greet first, as the page does")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--wait", type=float, default=30)
    ap.add_argument("--out", default="frontend/logs/pause_test.jsonl")
    a = ap.parse_args()
    chosen = [SENTENCES[i] for i in a.sentence] if a.sentence else SENTENCES
    clips = [(speak(a.tts, x, a.home), speak(a.tts, y, a.home), x, y) for x, y in chosen]
    modes = [m == "on" for m in a.modes.split(",")]
    with open(a.out, "w") as f:
        for pa, pb, x, y in clips:
            for gap in a.gaps:
                for barge in [m for m in modes for _ in range(a.repeat)]:
                    r = await trial(a, pa, pb, gap, barge)
                    r["sentence"] = [x, y]
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"\n== (A {pa.size / 16000:.1f} s, B {pb.size / 16000:.1f} s) {x!r} | {gap} s pause | {y!r} | interruption {'on' if barge else 'off'}")
                    for rel, kind, what in r["events"]:
                        print(f"   {rel if rel is not None else '-':>6} s  {kind:13} {what}")


asyncio.run(main())
