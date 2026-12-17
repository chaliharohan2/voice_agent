"""Speech-to-text server (Step 4): Ray Serve, OpenAI-style API, Hima behind Ray Serve's request batching.

    POST /v1/audio/transcriptions   multipart: file (audio), model (default "hima"), optional language (forces it),
                                    optional call_language (the call's current language: a hint, see HIMA_KEEP_MARGIN),
                                    response_format
    GET  /health                    200 when every model answers, else 503
    GET  /v1/models
    GET  /stats                     clips decoded and batches run since start (to check that shed requests cost nothing)

Layout: one ingress deployment (HTTP, audio decoding and checks) and one deployment per model. The ingress picks the
model deployment from the `model` field, so a second model (Flex) is one more deployment and one more entry in MODELS;
nothing else changes. Each model deployment batches with @serve.batch; queuing, batching and routing are Ray Serve's.

Errors: 400 bad or empty audio / unknown language, 404 unknown model, 413 audio over 30 s, 503 queue full (Retry-After),
504 not finished within STT_REQUEST_TIMEOUT_S (or skipped before decoding because it could not finish in time).
Settings come from environment variables (see serving/ctl.sh).
"""

import asyncio
import io
import logging
import os
import time

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from ray import serve
from ray.serve.exceptions import BackPressureError
from ray.serve.handle import DeploymentHandle

RATE = 16000
MAX_SECONDS = 30.0
OURS = ("en", "hi", "kn", "te", "ml", "ta", "bn")
REQUEST_TIMEOUT_S = float(os.environ.get("STT_REQUEST_TIMEOUT_S", "2.5"))   # keep below the agent's own STT timeout
log = logging.getLogger("ray.serve")
app = FastAPI(title="STT server")


def env_int(name, default):
    return int(os.environ.get(name, default))


@serve.deployment(name="hima")
class HimaASR:
    """Hima auto7-mixed with the loop guard (serving/hima_engine.py), one batch at a time on its GPU share."""

    def __init__(self, max_batch: int, wait_ms: float, max_seconds: float, mem_gb: float, keep_margin: float = 0.0):
        import torch
        from hima_engine import REVISION, HimaEngine
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, mem_gb * 1e9 / total))   # over it: an error, not a full machine
        self.max_seconds = max_seconds
        self.keep_margin = keep_margin   # HIMA_KEEP_MARGIN: keep the call's language unless Hima's tag wins by more (C2)
        self.engine = HimaEngine()
        self.version = "hima-asr-auto7-mixed@" + REVISION[:7]
        self.engine.transcribe([np.zeros(RATE, np.float32), np.zeros(RATE * 3, np.float32)])     # warm-up
        self.computed = self.batches = self.expired = 0   # since start (GET /stats)
        self.batch_s = 0.5                                # running estimate of one batch's time, for the deadline check
        self.transcribe.set_max_batch_size(max_batch)
        self.transcribe.set_batch_wait_timeout_s(wait_ms / 1000)

    @serve.batch(max_batch_size=16, batch_wait_timeout_s=0.01)
    async def transcribe(self, audio: list[np.ndarray], language: list[str | None], deadline: list[float],
                         call_language: list[str | None]) -> list[dict]:
        # Requests whose client has gone are already dropped by Ray Serve (cancelled futures leave the batch). Here, also
        # skip requests that cannot finish before the ingress gives up on them: computing them would only delay the rest.
        now = time.time()
        keep = [i for i, d in enumerate(deadline) if d - now > self.batch_s]
        out: list[dict] = [{"expired": True} for _ in audio]
        self.expired += len(audio) - len(keep)
        if keep:
            t0 = time.perf_counter()
            done = await asyncio.to_thread(self.engine.transcribe, [audio[i] for i in keep], [language[i] for i in keep],
                                           self.max_seconds, [call_language[i] for i in keep], self.keep_margin)
            sec = time.perf_counter() - t0
            self.batch_s = 0.8 * self.batch_s + 0.2 * sec
            self.computed += len(keep)
            self.batches += 1
            for i, o in zip(keep, done):
                o.update(batch_size=len(keep), batch_ms=round(sec * 1000, 1), model=self.version)
                out[i] = o
        return out

    def ready(self) -> bool:
        return True

    def stats(self) -> dict:
        return {"computed": self.computed, "batches": self.batches, "expired_skipped": self.expired,
                "batch_s_estimate": round(self.batch_s, 3)}


def _decode(data: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != RATE and len(x):
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(x)), sr, RATE).numpy()   # as Hima's _read_audio
    return np.ascontiguousarray(x, dtype=np.float32)


def _error(status: int, message: str, **headers) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "code": status}}, status_code=status, headers=headers or None)


@serve.deployment(name="ingress")
@serve.ingress(app)
class Ingress:
    def __init__(self, **models: DeploymentHandle):
        self.models = models
        self.aliases = {"hima": "hima", "hima-asr": "hima", "hima-asr-auto7-mixed": "hima"}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(self, file: UploadFile = File(...), model: str = Form("hima"), language: str | None = Form(None),
                             response_format: str = Form("json"), temperature: str | None = Form(None),
                             call_language: str | None = Form(None)):
        t0 = time.perf_counter()
        key = self.aliases.get((model or "hima").strip().lower())
        if key not in self.models:
            return _error(404, f"unknown model {model!r}; available: {sorted(self.aliases)}")
        lang = (language or "").strip().lower() or None
        if lang in ("auto",):
            lang = None
        if lang is not None and lang not in OURS:
            return _error(400, f"language must be one of {', '.join(OURS)} or left out")
        hint = (call_language or "").strip().lower() or None
        if hint is not None and hint not in OURS:
            return _error(400, f"call_language must be one of {', '.join(OURS)} or left out")
        data = await file.read()
        if not data:
            return _error(400, "empty file")
        try:
            x = _decode(data)
        except Exception as e:   # noqa: BLE001 - any decoding failure is the client's file
            return _error(400, f"could not read the audio: {type(e).__name__}")
        if len(x) == 0:
            return _error(400, "the audio has no samples")
        if len(x) / RATE > MAX_SECONDS:
            return _error(413, f"audio is {len(x) / RATE:.1f} s; the limit is {MAX_SECONDS:.0f} s")
        try:
            res = await asyncio.wait_for(self.models[key].transcribe.remote(x, lang, time.time() + REQUEST_TIMEOUT_S - (time.perf_counter() - t0), hint),
                                         REQUEST_TIMEOUT_S - (time.perf_counter() - t0))
        except BackPressureError:
            return _error(503, "server busy, try again", **{"Retry-After": "1"})
        except asyncio.TimeoutError:
            return _error(504, f"not finished within {REQUEST_TIMEOUT_S:g} s")
        if res.get("expired"):
            return _error(504, f"could not finish within {REQUEST_TIMEOUT_S:g} s (server busy)")
        body = {"text": res["text"], "language": res["language"], "language_tag": res["language_tag"],
                "model_tag": res.get("model_tag"), "language_by": res.get("language_by"), "duration": res["seconds"],
                "padded": res["padded"], "model": res["model"], "batch_size": res["batch_size"], "batch_ms": res["batch_ms"],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        if response_format == "text":
            return PlainTextResponse(body["text"])
        return body

    @app.get("/health")
    async def health(self):
        try:
            await asyncio.wait_for(asyncio.gather(*(h.ready.remote() for h in self.models.values())), 5)
        except Exception as e:   # noqa: BLE001
            return _error(503, f"not ready: {type(e).__name__}")
        return {"status": "ok", "models": sorted(self.models)}

    @app.get("/stats")
    async def stats(self):
        """Clips decoded and batches run per model since start: compare with requests sent to see what was shed."""
        out = {}
        for name, h in self.models.items():
            out[name] = await h.stats.remote()   # one replica answers; with HIMA_REPLICAS=1 that is all of them
        return out

    @app.get("/v1/models")
    async def list_models(self):
        return {"object": "list", "data": [{"id": a, "object": "model", "owned_by": "local"} for a in sorted(self.aliases)]}


def build():
    hima = HimaASR.options(
        num_replicas=env_int("HIMA_REPLICAS", 1),
        ray_actor_options={"num_gpus": float(os.environ.get("HIMA_GPU_SHARE", "0.25")), "num_cpus": 1},
        max_ongoing_requests=env_int("HIMA_MAX_ONGOING", 32),   # in the replica: about two batches
        max_queued_requests=env_int("HIMA_MAX_QUEUED", 32),     # waiting per ingress replica; beyond it: 503 at once
        health_check_timeout_s=60,
    ).bind(env_int("HIMA_MAX_BATCH", 16), float(os.environ.get("HIMA_BATCH_WAIT_MS", "10")),
           float(os.environ.get("HIMA_MAX_BATCH_SECONDS", "240")), float(os.environ.get("HIMA_MEM_GB", "12")),
           float(os.environ.get("HIMA_KEEP_MARGIN", "0")))
    return Ingress.options(num_replicas=env_int("INGRESS_REPLICAS", 2), max_ongoing_requests=1000,
                           ray_actor_options={"num_cpus": 1}).bind(hima=hima)
