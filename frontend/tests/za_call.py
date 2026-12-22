"""Spoken calls for South Africa, one per call language, with that language's default speech and voice models.

The default voice model of the language says a caller's request from the page's suggestions; the clip is streamed into a
call like a microphone (after the greeting), and the test prints what the agent heard, the tools it called, what it said,
which voice model spoke, and how much audio came back. The voice model is switched for each language (one at a time).

usage: python3 frontend/tests/za_call.py [zu xh st tn ts af en] [--say 0 3] [--stt phase6]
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
from agent import markets, servers, stt_models, tts_models  # noqa: E402

CHUNK = 1600  # 100 ms at 16 kHz


def speak(key: str, text: str, lang: str) -> np.ndarray:
    body = json.dumps(tts_models.request(key, text, tts_models.MODELS[key]["voices"][0]["name"], lang, lang, 0.7, 24000, group="za")).encode()
    req = urllib.request.Request(tts_models.url(key) + "/v1/audio/speech", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        x = np.frombuffer(r.read(), dtype="<i2").astype(np.float32) / 32768
    x = soxr.resample(x, 24000, 16000)
    loud = np.flatnonzero(np.abs(x) > 0.02 * np.abs(x).max())
    x = x[max(0, loud[0] - 800): loud[-1] + 800]
    return (np.clip(x / max(1e-3, np.abs(x).max()) * 0.6, -1, 1) * 32767).astype("<i2")


def ready(registry, key: str, timeout: float = 600) -> None:
    end = time.time() + timeout
    while time.time() < end:
        s = servers.status(key, registry[key])
        if s == "ready":
            return
        if s == "failed":
            raise SystemExit(f"{key} failed to start")
        time.sleep(3)
    raise SystemExit(f"{key} not ready in time")


async def call(country: str, stt: str, pcm: np.ndarray) -> dict:
    out = {"heard": [], "tools": [], "said": [], "voice": [], "audio_ms": 0, "errors": []}
    async with websockets.connect("ws://127.0.0.1:8080/ws/voice", max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.start", "customer_id": 1, "sample_rate": 16000, "stt_model": stt, "country": country,
                                  "language": "auto", "compare_model": None, "greet": True, "barge_in": False}))
        state = {"answers": 0, "play_until": 0.0, "started": False}

        async def listen():
            async for m in ws:
                if isinstance(m, bytes):
                    continue
                e = json.loads(m)
                t = e["type"]
                if t == "user.transcript":
                    out["heard"].append(e["text"])
                elif t == "tool.call":
                    out["tools"].append(e["name"])
                elif t == "assistant.voice":
                    out["voice"].append(e.get("speaker") or e.get("model"))
                elif t == "assistant.done":
                    if state["started"]:
                        out["said"].append(e["text"])
                        out["audio_ms"] += e.get("audio_ms", 0)
                        state["answers"] += 1
                    state["play_until"] = time.monotonic() + e.get("audio_ms", 0) / 1000
                elif t == "error":
                    out["errors"].append(e.get("message"))

        task = asyncio.create_task(listen())
        await asyncio.sleep(1.0)
        while time.monotonic() < state["play_until"] + 1.0 or not state["play_until"]:   # let the greeting play out
            await ws.send(np.zeros(CHUNK, "<i2").tobytes())
            await asyncio.sleep(0.1)
        state["started"] = True
        t0 = time.monotonic()
        stream = np.concatenate([pcm, np.zeros(16000, "<i2")])
        for i in range(0, stream.size, CHUNK):
            await ws.send(stream[i:i + CHUNK].tobytes())
            await asyncio.sleep(max(0, t0 + (i + CHUNK) / 16000 - time.monotonic()))
        end = time.monotonic() + 90
        while time.monotonic() < end and not (state["answers"] and time.monotonic() > state["play_until"] + 1.5):
            await ws.send(np.zeros(CHUNK, "<i2").tobytes())
            await asyncio.sleep(0.1)
        task.cancel()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("langs", nargs="*", default=["zu", "xh", "st", "tn", "ts", "af", "en"])
    ap.add_argument("--say", nargs="*", type=int, default=[0], help="which suggestions of the page to say")
    ap.add_argument("--stt", default=None, help="speech model (default: the language's default)")
    ap.add_argument("--tts", default=None, help="voice model (default: the language's default)")
    a = ap.parse_args()
    for lang in a.langs:
        m = markets.MARKETS[f"za-{lang}"]
        stt, tts = a.stt or m["stt"], a.tts or m["tts"]
        if servers.status(stt, stt_models.MODELS[stt]) != "ready":
            stt_models.load(stt)
            ready(stt_models.MODELS, stt)
        if tts_models.current() != tts:
            tts_models.load(tts)
        ready(tts_models.MODELS, tts)
        for n in a.say:
            text = m["suggestions"][n].split("  (")[0].strip("“”").split(" … ")[0]
            r = asyncio.run(call(f"za-{lang}", stt, speak(tts, text, lang)))
            print(f"== {lang} ({stt} + {tts}) said: {text}")
            for k in ("heard", "tools", "said", "voice", "errors"):
                print(f"   {k}: {r[k]}")
            print(f"   audio: {r['audio_ms'] / 1000:.1f} s", flush=True)


if __name__ == "__main__":
    main()
