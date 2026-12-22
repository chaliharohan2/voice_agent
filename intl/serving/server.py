"""Ray Serve server for one model from engines.py. OpenAI-style API on one port; runs until SIGTERM.

    intl/envs/<env>/bin/python intl/serving/server.py <key> --port 8055

    POST /v1/audio/transcriptions   file, language (optional)  -> {"text", "language", "latency_ms", "duration"}
    POST /v1/audio/speech           {"input", "voice", "language", "temperature", "sample_rate"} -> raw mono 16-bit PCM, sent as it is made
    GET  /health                    200 once the model answers

Models whose sound codes are written by a language model (Audar, Malaysian-TTS) get a vLLM server for that part, on port + 100,
started and stopped here.
"""
import argparse
import asyncio
import io
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import ray  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from ray import serve  # noqa: E402

VLLM = os.environ.get("INTL_VLLM", str(HERE.parents[2] / "voice_agent_theobroma/.venv/bin/vllm"))
log = logging.getLogger("ray.serve")
app = FastAPI()


class SpeechRequest(BaseModel):
    input: str
    voice: str | None = None
    language: str | None = None
    temperature: float | None = None
    sample_rate: int = 24000
    priority: float = 0.0     # seconds of audio the caller still has to hear: the smaller, the sooner (engines that queue by it)


@serve.deployment(name="model", max_ongoing_requests=16)
@serve.ingress(app)
class Server:
    def __init__(self, key, lm_url):
        from engines import ENGINES
        engine = ENGINES[key][0]
        self.engine = engine(lm_url) if lm_url else engine()
        self.one = asyncio.Lock()

    @app.get("/health")
    async def health(self):
        return {"status": "ok"}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(self, file: UploadFile = File(...), model: str = Form(""), language: str | None = Form(None),
                             response_format: str = Form("json"), temperature: float = Form(0.0)):
        if not hasattr(self.engine, "transcribe"):
            raise HTTPException(404, "this model only speaks")
        try:
            x, rate = sf.read(io.BytesIO(await file.read()), dtype="float32", always_2d=True)
        except Exception as exc:
            raise HTTPException(400, f"could not read the audio: {exc}")
        x = x.mean(1)
        if rate != 16000:
            x = soxr.resample(x, rate, 16000)
        if not 0.05 <= len(x) / 16000 <= 31:
            raise HTTPException(400, "audio must be 0.05 to 31 seconds long")
        start = time.perf_counter()
        async with self.one:
            body = await asyncio.to_thread(self.engine.transcribe, x.astype(np.float32), language)
        return {**body, "latency_ms": round(1000 * (time.perf_counter() - start)), "duration": round(len(x) / 16000, 2)}

    @app.post("/v1/audio/speech")
    async def speech(self, req: SpeechRequest):
        if not hasattr(self.engine, "speech"):
            raise HTTPException(404, "this model only listens")
        text = " ".join(req.input.split())
        if not text:
            raise HTTPException(400, "input is empty")
        resample = soxr.ResampleStream(24000, req.sample_rate, 1, dtype="float32") if req.sample_rate != 24000 else None
        extra = {"priority": req.priority} if getattr(self.engine, "prioritised", False) else {}
        stream = self.engine.speech(text, req.voice, req.language, req.temperature, **extra)
        try:
            first = await anext(stream)           # errors before any sound become a real error answer
        except StopAsyncIteration:
            return JSONResponse({"detail": "the model made no sound"}, 500)

        async def body():
            def pcm(x, last=False):
                x = resample.resample_chunk(x, last=last) if resample else x
                return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
            yield pcm(first)
            async for x in stream:
                yield pcm(x)
            if resample:
                yield pcm(np.zeros(0, np.float32), last=True)
        return StreamingResponse(body(), media_type="application/octet-stream", headers={"X-Sample-Rate": str(req.sample_rate)})


def start_lm(repo, sub, port):
    from engines import snapshot
    path = snapshot(repo) / sub if sub else snapshot(repo)
    bindir = str(Path(VLLM).parent)
    env = {**os.environ, "STTEVAL_JOB": "1", "PATH": f"{bindir}:/usr/local/cuda/bin:{os.environ['PATH']}", "CUDA_HOME": "/usr/local/cuda"}
    for k in ("VIRTUAL_ENV", "PYTHONPATH"):
        env.pop(k, None)
    p = subprocess.Popen([VLLM, "serve", str(path), "--served-model-name", "lm", "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
                          "--max-model-len", "4096", "--max-num-seqs", "8", "--gpu-memory-utilization", "0.15", "--kv-cache-memory-bytes", "2G"], env=env)
    import urllib.request
    while True:
        if p.poll() is not None:
            sys.exit(f"the language model's vLLM server stopped with code {p.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return p
        except OSError:
            time.sleep(2)


def main():
    from engines import ENGINES
    ap = argparse.ArgumentParser()
    ap.add_argument("key", choices=list(ENGINES))
    ap.add_argument("--port", type=int, required=True)
    a = ap.parse_args()
    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    engine, lm = ENGINES[a.key]
    child = start_lm(*lm, a.port + 100) if lm else None
    try:
        # address="local": always a Ray of its own, so one model can be stopped without touching the others
        ray.init(address="local", num_cpus=max(8, 2 * int(os.environ.get("SERVE_REPLICAS", "1")) + 2), num_gpus=1, object_store_memory=200 << 20, include_dashboard=False, logging_level="WARNING",
                 runtime_env={"env_vars": {"PYTHONPATH": str(HERE), "HF_HUB_OFFLINE": os.environ["HF_HUB_OFFLINE"], "STTEVAL_JOB": "1", "TOKENIZERS_PARALLELISM": "false",
                 **{k: os.environ[k] for k in ("SEMA_STEPS", "SEMA_SPEED") if k in os.environ}}})
        serve.start(http_options={"host": "127.0.0.1", "port": a.port}, logging_config={"enable_access_log": False, "log_level": "WARNING"})
        copies = int(os.environ.get("SERVE_REPLICAS", "1"))       # copies of the model on the one GPU, requests spread over them
        options = {"num_replicas": copies, "ray_actor_options": {"num_cpus": 2, "num_gpus": (1 / copies) if engine.gpu else 0}}
        serve.run(Server.options(**options).bind(a.key, f"http://127.0.0.1:{a.port + 100}" if lm else None), name=a.key, route_prefix="/")
        print(f"{a.key} up on :{a.port}", flush=True)
        while not stop.wait(1):
            if child and child.poll() is not None:
                sys.exit("the language model's vLLM server stopped")
        serve.shutdown()
        ray.shutdown()
    finally:
        if child and child.poll() is None:
            child.terminate()
            try:
                child.wait(30)
            except subprocess.TimeoutExpired:
                child.kill()


if __name__ == "__main__":
    main()
