"""A test call through the agent's WebSocket with recorded clips, sent in real time.
usage: call.py [--stt flex] [--compare hima] clip.wav|text:words ..."""
import argparse
import asyncio
import json

import numpy as np
import soundfile as sf
import websockets


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stt", default="flex")
    ap.add_argument("--compare", default="hima")
    ap.add_argument("--country", default="in")
    ap.add_argument("--language", default="auto")
    ap.add_argument("--save", help="write everything the agent says to this wav file")
    ap.add_argument("--wait", type=float, default=25, help="seconds to wait for a reply")
    ap.add_argument("clips", nargs="+")
    a = ap.parse_args()
    async with websockets.connect("ws://127.0.0.1:8080/ws/voice", max_size=None) as ws:
        await ws.send(json.dumps({"type": "session.start", "customer_id": 1, "sample_rate": 16000, "stt_model": a.stt, "country": a.country, "language": a.language,
                                  "compare_model": a.compare or None, "greet": True}))
        done, compared, audio = asyncio.Event(), asyncio.Event(), [0]
        heard = []

        async def listen():
            async for m in ws:
                if isinstance(m, bytes):
                    audio[0] += len(m)
                    heard.append(m)
                    continue
                e = json.loads(m)
                t = e["type"]
                if t in ("user.transcript", "user.compare", "user.reply_language", "error", "tool.call", "user.speech_discarded", "assistant.interrupted"):
                    print("  ", {k: v for k, v in e.items() if v is not None and k not in ("source", "call_id")})
                if t == "session.ready":
                    print("session", e["session"])
                if t == "user.compare":
                    compared.set()
                if t == "assistant.done":
                    print("   AGENT:", e["text"], e["metrics"])
                    done.wait_s = e["audio_ms"] / 1000   # let the caller hear the whole reply before the next clip
                    done.set()
        task = asyncio.create_task(listen())
        await done.wait()
        silence = np.zeros(1600, dtype="<i2").tobytes()
        for c in a.clips:
            await asyncio.sleep(getattr(done, "wait_s", 0) + 0.5)
            done.clear(), compared.clear()
            print("\n>>", c.split("/")[-1])
            if c.startswith("text:"):
                await ws.send(json.dumps({"type": "text", "text": c[5:]}))
            else:
                x, sr = sf.read(c, dtype="float32")
                pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
                for i in range(0, len(pcm), 1600):
                    await ws.send(pcm[i:i + 1600].tobytes())
                    await asyncio.sleep(0.1)
                for _ in range(12):
                    await ws.send(silence)
                    await asyncio.sleep(0.1)
            try:
                await asyncio.wait_for(done.wait(), a.wait)
                if a.compare and not c.startswith("text:"):
                    await asyncio.wait_for(compared.wait(), 10)
            except asyncio.TimeoutError:
                print("   (no reply)" if not done.is_set() else f"   (no side-by-side result from {a.compare}; is it loaded?)")
        task.cancel()
        print("reply audio:", round(audio[0] / 48000, 1), "s")
        if a.save:
            sf.write(a.save, np.frombuffer(b"".join(heard), dtype="<i2"), 24000)

asyncio.run(main())
