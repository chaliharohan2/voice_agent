"""Test server for one shortlisted model, with the OpenAI /v1/audio/transcriptions API. For one person testing by hand:
one request at a time, no batching. Production serving is Step 4.

    python server.py flex|hima|e4b|w0 --port 8031

Form fields: file (audio), language (optional, forces it), response_format (json | verbose_json | text).
Answer: text, language (the model's own detection), reply_language (script rule R1), latency_ms, duration, and raw_text if the
loop guard changed the text. The voice agent has the last word on the reply language (agent/reply_language.py).

The loop guard is on for all four. Whisper (w0) detects the language of every request itself (its own LID, all languages).
Voice detection (Silero, production settings) runs in the agent, before audio gets here.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import pathlib
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harness"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import huggingface_hub  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import PlainTextResponse  # noqa: E402

import loop_guard  # noqa: E402
from reply_lang import r1  # noqa: E402

SR = 16000
R1_T = float(os.environ.get("R1_THRESHOLD", "0.9"))
LANGS = ["en", "hi", "kn", "te", "ml", "ta", "bn"]
# key: (Phase 1 run, variant, variant used when the language is forced)
MODELS = {"flex": ("indic-transcribe-flex-auto-lid7-mixed", "auto-lid7-mixed", "oracle-lang-mixed"),
          "hima": ("hima-asr-auto-mixed", "auto-mixed", "oracle-lang-mixed"),
          "e4b": ("gemma-4-E4B-it-P-B", "P-B", "P-B"),
          "w0": ("whisper-turbo-W0", "W0", "oracle")}

# the revisions Phase 1 measured (results/runs/<run>/_meta.json of the evaluation)
REVISIONS = {"flex": "ecba9bac9013c0340fe814b336897ee51ed80be9", "hima": "7f7fd3034a7fed7fdd1c752e3d83251ce0a7dd7b",
             "e4b": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", "w0": "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"}


def make_adapter(key: str):
    # the adapters ask the Hub for the newest revision; pin the one Phase 1 measured instead
    rev = REVISIONS[key]
    huggingface_hub.HfApi.model_info = lambda self, repo, **kw: SimpleNamespace(sha=rev)
    if key == "flex":
        from adapters.indic_transcribe import IndicTranscribeAdapter
        a = IndicTranscribeAdapter("flex")
    elif key == "hima":
        from adapters.hima import HimaAdapter
        a = HimaAdapter()
    elif key == "w0":
        from adapters.whisper import WhisperAdapter
        a = WhisperAdapter("openai/whisper-large-v3-turbo", "whisper-turbo")
    else:
        from adapters import gemma_vllm as g
        repo, port, _, lic = g.MODELS["e4b"]
        g.MODELS["e4b"] = (repo, port, ["--dtype", "bfloat16", "--kv-cache-memory-bytes", "1G"], lic)  # one caller: small cache
        g.COMMON[:] = ["--max-model-len", "4096", "--max-num-seqs", "2", "--limit-mm-per-prompt",
                       '{"audio": 1, "image": 0, "video": 0}', "--gpu-memory-utilization", "0.2"]
        a = g.GemmaVLLMAdapter("e4b")
    a.cap = lambda sec: loop_guard.max_tokens(key, sec)
    return a


def to_wav16k(data: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return soxr.resample(x, sr, SR) if sr != SR else x


def create_app(key: str) -> FastAPI:
    state = {"ready": False}
    lock = asyncio.Lock()
    adapter = make_adapter(key)
    _, auto, forced = MODELS[key]

    def transcribe(x: np.ndarray, language: str | None) -> dict:
        adapter.set_variant(forced if language else auto)
        with tempfile.NamedTemporaryFile(suffix=".wav", dir="/dev/shm") as f:
            sf.write(f.name, x, SR, subtype="FLOAT")   # exact samples: rounding to 16 bits changes some outputs
            t = time.perf_counter()
            out = adapter.transcribe(f.name, language)
            ms = (time.perf_counter() - t) * 1000
        raw = (out["text"] or "").strip()
        text = loop_guard.collapse(raw)
        body = {"text": text, "language": out["lang"], "reply_language": r1(text, R1_T), "latency_ms": round(ms),
                "duration": round(len(x) / SR, 3), "model": key}
        if text != " ".join(raw.split()):
            body["raw_text"] = raw
        return body

    @asynccontextmanager
    async def lifespan(app):
        await asyncio.to_thread(adapter.load)
        # the first calls compile kernels: do them before the server reports ready
        for s in (1, 4):
            await asyncio.to_thread(transcribe, np.random.default_rng(0).normal(0, 1e-3, s * SR).astype("float32"), None)
        state["ready"] = True
        yield
        if hasattr(adapter, "close"):
            await asyncio.to_thread(adapter.close)

    app = FastAPI(title=f"STT test server: {key}", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok" if state["ready"] else "loading", "model": key}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": key, "object": "model", "root": adapter.model_id}]}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(file: UploadFile = File(...), model: str = Form(key), language: str | None = Form(None),
                             response_format: str = Form("json"), temperature: float = Form(0.0)):
        if language and language not in LANGS:
            raise HTTPException(400, f"language must be one of {LANGS}")
        try:
            x = to_wav16k(await file.read())
        except Exception as exc:
            raise HTTPException(400, f"could not read the audio: {exc}")
        if not 0.05 <= len(x) / SR <= 31:
            raise HTTPException(400, "audio must be 0.05 to 31 seconds long")
        async with lock:
            body = await asyncio.to_thread(transcribe, x, language or None)
        return PlainTextResponse(body["text"]) if response_format == "text" else body

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--port", type=int, required=True)
    a = ap.parse_args()
    uvicorn.run(create_app(a.model), host="127.0.0.1", port=a.port, log_level="info")
