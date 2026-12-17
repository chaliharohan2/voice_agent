"""HTTP server for streaming Indic Parler-TTS.

    POST /v1/audio/speech   {"input": "...", "voice": "en"|"hi"|"bn"|"kn"|"te"|"ml"|"ta"|<speaker>|<description>,
                             "sample_rate": 24000, "temperature": 1.0}
                            -> chunked raw PCM, mono 16-bit little-endian at `sample_rate`
                               (headers X-Sample-Rate, X-Voice)
    GET  /health            200 once the model is loaded and warmed up
    GET  /v1/voices         the built-in per-language voices

vLLM (and vLLM-Omni 0.32) cannot host Parler-TTS, so this is a small
PyTorch server around `engine.ParlerEngine`. One GPU worker thread runs the
jobs in arrival order; closing the HTTP connection cancels a job within a few
decoder steps (that is how the agent stops speech on barge-in).

Run:  .venv-tts/bin/python -m tts_server --port 8093
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import soxr
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .engine import Cancelled, ParlerEngine
from .voices import description_for, list_voices

logger = logging.getLogger("tts.server")

WARMUP = {
    "en": "Hello, how can I help you today?",
    "hi": "नमस्ते, मैं आपकी कैसे मदद कर सकती हूँ?",
    "bn": "নমস্কার, আমি আপনাকে কীভাবে সাহায্য করতে পারি?",
    "kn": "ನಮಸ್ಕಾರ, ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಬಹುದು?",
    "te": "నమస్కారం, నేను మీకు ఎలా సహాయం చేయగలను?",
    "ml": "നമസ്കാരം, ഞാൻ നിങ്ങളെ എങ്ങനെ സഹായിക്കാം?",
    "ta": "வணக்கம், நான் உங்களுக்கு எப்படி உதவ முடியும்?",
}


class SpeechRequest(BaseModel):
    input: str
    voice: str = "en"
    sample_rate: int = 24_000
    temperature: float = 1.0
    seed: int | None = None


@dataclass
class Job:
    text: str
    description: str
    sample_rate: int
    temperature: float
    seed: int | None
    loop: asyncio.AbstractEventLoop
    out: asyncio.Queue
    cancel: threading.Event = field(default_factory=threading.Event)
    created: float = field(default_factory=time.monotonic)


class Worker:
    """Runs synthesis jobs one at a time on the GPU, in arrival order."""

    def __init__(self, engine: ParlerEngine) -> None:
        self.engine = engine
        self.jobs: queue.Queue[Job] = queue.Queue()
        self.thread = threading.Thread(target=self._run, name="tts-gpu", daemon=True)
        self.thread.start()

    def submit(self, job: Job) -> None:
        self.jobs.put(job)

    def _put(self, job: Job, item) -> None:
        job.loop.call_soon_threadsafe(job.out.put_nowait, item)

    def _run(self) -> None:
        while True:
            job = self.jobs.get()
            if job.cancel.is_set():
                self._put(job, None)
                continue
            started = time.monotonic()
            resampler = None
            if job.sample_rate != self.engine.sample_rate:
                resampler = soxr.ResampleStream(self.engine.sample_rate, job.sample_rate, 1, dtype="float32", quality="HQ")
            samples = 0
            first = None
            try:
                for chunk in self.engine.stream(job.text, job.description, temperature=job.temperature,
                                                cancelled=job.cancel.is_set, seed=job.seed):
                    if resampler is not None:
                        chunk = resampler.resample_chunk(chunk)
                    pcm = (np.clip(chunk, -1.0, 1.0) * 32767).astype("<i2").tobytes()
                    if first is None:
                        first = time.monotonic()
                    samples += len(pcm) // 2
                    self._put(job, pcm)
                    if job.cancel.is_set():
                        raise Cancelled()
                if resampler is not None:
                    tail = resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True)
                    if tail.size:
                        self._put(job, (np.clip(tail, -1.0, 1.0) * 32767).astype("<i2").tobytes())
                        samples += tail.size
                took = time.monotonic() - started
                audio_s = samples / job.sample_rate
                logger.info(
                    "%.1fs audio in %.2fs (RTF %.2f, queued %.0f ms, first chunk %.0f ms): %r",
                    audio_s, took, took / max(audio_s, 1e-6), (started - job.created) * 1000,
                    ((first or started) - started) * 1000, job.text[:70],
                )
            except Cancelled:
                logger.info("cancelled: %r", job.text[:70])
            except Exception as exc:
                logger.exception("synthesis failed")
                self._put(job, exc)
            finally:
                self._put(job, None)


def create_app(engine: ParlerEngine) -> FastAPI:
    app = FastAPI(title="Indic Parler-TTS")
    worker = Worker(engine)
    app.state.ready = False

    @app.on_event("startup")
    async def warmup() -> None:
        loop = asyncio.get_running_loop()

        def run() -> None:
            t0 = time.time()
            for lang, text in WARMUP.items():
                engine.synthesize(text, description_for(lang))
            logger.info("warm-up done in %.1fs", time.time() - t0)

        await loop.run_in_executor(None, run)
        app.state.ready = True
        print(f"[tts] ready (peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)

    @app.get("/health")
    async def health():
        if not app.state.ready:
            raise HTTPException(503, "warming up")
        return {"status": "ok"}

    @app.get("/v1/voices")
    async def voices():
        return list_voices()

    @app.post("/v1/audio/speech")
    async def speech(req: SpeechRequest):
        text = " ".join(req.input.split())
        if not text:
            raise HTTPException(400, "input is empty")
        if not 8_000 <= req.sample_rate <= 48_000:
            raise HTTPException(400, "sample_rate must be between 8000 and 48000")
        try:
            engine.prompt_ids(text)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        loop = asyncio.get_running_loop()
        job = Job(text, description_for(req.voice), req.sample_rate, max(req.temperature, 1e-3), req.seed, loop, asyncio.Queue())
        worker.submit(job)

        async def body():
            try:
                while True:
                    item = await job.out.get()
                    if item is None:
                        return
                    if isinstance(item, Exception):
                        raise item
                    yield item
            finally:
                job.cancel.set()   # client went away (barge-in) or we finished

        return StreamingResponse(
            body(), media_type="application/octet-stream",
            headers={"X-Sample-Rate": str(req.sample_rate), "X-Voice": req.voice, "Cache-Control": "no-store"},
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8093)
    parser.add_argument("--model", default="ai4bharat/indic-parler-tts")
    parser.add_argument("--no-graphs", action="store_true", help="run the decoder eagerly (debugging)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    engine = ParlerEngine(args.model, use_graphs=not args.no_graphs)
    uvicorn.run(create_app(engine), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
