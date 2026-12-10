"""HTTP server for streaming Indic Parler-TTS.

    POST /v1/audio/speech   {"input": "...", "voice": "en"|"hi"|"bn"|"kn"|"te"|"ml"|"ta"|<speaker>|<description>,
                             "sample_rate": 24000, "temperature": 1.0}
                            -> chunked raw PCM, mono 16-bit little-endian at `sample_rate`
                               (headers X-Sample-Rate, X-Voice)
    GET  /health            200 once the model is loaded and warmed up
    GET  /v1/voices         the built-in per-language voices
    GET  /metrics_test      queued requests and utterances currently decoding

vLLM (and vLLM-Omni 0.32) cannot host Parler-TTS, so this is a small
PyTorch server around `engine.ParlerEngine`. Requests are batched: up to
`--max-batch` utterances are decoded in the same GPU step (see `scheduler.py`).
Closing the HTTP connection cancels that utterance within a few decoder steps
(that is how the agent stops speech on barge-in); the other utterances keep going.

Run:  .venv-tts/bin/python -m tts_server --port 8093 --max-batch 16
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .engine import ParlerEngine
from .scheduler import Job, Scheduler
from .voices import LANGUAGE_NAMES, SPEAKERS, description_for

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


def create_app(engine: ParlerEngine) -> FastAPI:
    app = FastAPI(title="Indic Parler-TTS")
    scheduler = Scheduler(engine)
    app.state.ready = False

    @app.on_event("startup")
    async def warmup() -> None:
        loop = asyncio.get_running_loop()

        def run() -> None:
            t0 = time.time()
            for lang, text in WARMUP.items():
                engine.synthesize(text, description_for(lang))
            logger.info("warm-up done in %.1fs", time.time() - t0)

        # Warm-up runs on the single-utterance path; the batching thread starts only after it,
        # so the two never use the slots at the same time. Requests that arrive meanwhile queue.
        await loop.run_in_executor(None, run)
        scheduler.start()
        app.state.ready = True
        print(f"[tts] ready (max batch {engine.max_batch}, peak GPU memory "
              f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)

    @app.get("/health")
    async def health():
        if not app.state.ready:
            raise HTTPException(503, "warming up")
        return {"status": "ok"}

    @app.get("/metrics_test")   # TEMP-CONCURRENCY-TEST
    async def metrics_test():
        return {"queued": scheduler.jobs.qsize(), "active": scheduler.active, "max_batch": engine.max_batch}

    @app.get("/v1/voices")
    async def voices():
        return [{"voice": code, "language": LANGUAGE_NAMES[code], "speaker": name, "description": description_for(code)}
                for code, name in SPEAKERS.items()]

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
        scheduler.submit(job)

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
    parser.add_argument("--max-batch", type=int, default=16,
                        help="utterances decoded together on the GPU (the KV cache grows with this)")
    parser.add_argument("--no-graphs", action="store_true", help="run the decoder eagerly (debugging)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    engine = ParlerEngine(args.model, use_graphs=not args.no_graphs, max_batch=args.max_batch)
    uvicorn.run(create_app(engine), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
