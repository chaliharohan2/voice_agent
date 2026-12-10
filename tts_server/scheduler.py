"""Continuous batching: one GPU thread decodes up to `max_batch` utterances together.

Requests wait in a FIFO queue. Whenever a slot is free the next request is
prefilled into it, so it starts without waiting for the utterances already
running. Every decoder step advances all running utterances at once. A finished
or cancelled utterance frees only its own slot (barge-in on one call does not
touch the others).

Per utterance this module keeps what belongs to the request, not the model:
the HTTP-side queue, the sample-rate resampler (stateful, so one per job), and
the timing used for the log line.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import soxr

from .engine import ParlerEngine, Utterance

logger = logging.getLogger("tts.scheduler")


@dataclass
class Job:
    text: str
    description: str
    sample_rate: int
    temperature: float
    seed: int | None                      # not used when batching (see ParlerEngine.stream)
    loop: asyncio.AbstractEventLoop
    out: asyncio.Queue
    cancel: threading.Event = field(default_factory=threading.Event)
    created: float = field(default_factory=time.monotonic)


@dataclass
class _Running:
    job: Job
    utt: Utterance
    resampler: soxr.ResampleStream | None
    started: float
    samples: int = 0
    first: float | None = None


class Scheduler:
    def __init__(self, engine: ParlerEngine) -> None:
        self.engine = engine
        self.jobs: queue.Queue[Job] = queue.Queue()
        self.running: list[_Running | None] = [None] * engine.max_batch
        self.thread = threading.Thread(target=self._run, name="tts-gpu", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def submit(self, job: Job) -> None:
        self.jobs.put(job)

    @property
    def active(self) -> int:
        """Utterances currently occupying a slot."""
        return sum(r is not None for r in self.running)

    def _put(self, job: Job, item) -> None:
        job.loop.call_soon_threadsafe(job.out.put_nowait, item)

    # ------------------------------------------------------------------ #
    # Loop                                                                #
    # ------------------------------------------------------------------ #

    def _run(self) -> None:
        it = 0
        while True:
            try:
                if self.active == 0:
                    self._admit(self.jobs.get())          # idle: wait for work
                while self.engine.free_slot() is not None:
                    try:
                        job = self.jobs.get_nowait()
                    except queue.Empty:
                        break
                    self._admit(job)
                if self.active == 0:
                    continue                               # everything admitted was already cancelled
                self.engine.step()
                it += 1
                urgent = any(r is not None and r.utt.length_hit for r in self.running)
                if it % self.engine.check_every == 0 or urgent:
                    self._service()
            except Exception as exc:
                logger.exception("batched decode step failed; failing %d utterances", self.active)
                for b, r in enumerate(self.running):
                    if r is not None:
                        self._finish(b, error=exc)

    def _admit(self, job: Job) -> None:
        if job.cancel.is_set():
            self._put(job, None)
            return
        try:
            utt = self.engine.admit(job.text, job.description, temperature=job.temperature)
        except Exception as exc:
            logger.exception("could not start utterance %r", job.text[:70])
            self._put(job, exc)
            return
        resampler = None
        if job.sample_rate != self.engine.sample_rate:
            resampler = soxr.ResampleStream(self.engine.sample_rate, job.sample_rate, 1, dtype="float32", quality="HQ")
        self.running[utt.slot] = _Running(job, utt, resampler, time.monotonic())

    # ------------------------------------------------------------------ #
    # Output                                                              #
    # ------------------------------------------------------------------ #

    def _service(self) -> None:
        status = self.engine.poll()
        for b, r in enumerate(self.running):
            if r is None:
                continue
            if r.job.cancel.is_set():
                self._finish(b, cancelled=True)
                continue
            try:
                windows, done = self.engine.service(r.utt, status)
                cancelled = False
                for w in windows:
                    self._emit(r, self.engine.decode(r.utt, *w))
                    if r.job.cancel.is_set():
                        cancelled = True
                        break
                if cancelled:
                    self._finish(b, cancelled=True)
                elif done:
                    self._finish(b)
            except Exception as exc:
                logger.exception("utterance %r failed", r.job.text[:70])
                self._finish(b, error=exc)

    def _emit(self, r: _Running, audio: np.ndarray) -> None:
        if r.resampler is not None:
            audio = r.resampler.resample_chunk(audio)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        if not pcm:
            return
        if r.first is None:
            r.first = time.monotonic()
        r.samples += len(pcm) // 2
        self._put(r.job, pcm)

    def _finish(self, b: int, *, cancelled: bool = False, error: Exception | None = None) -> None:
        r = self.running[b]
        if r is None:
            return
        self.running[b] = None
        job = r.job
        try:
            if error is None and not cancelled and r.resampler is not None:
                tail = r.resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True)
                if tail.size:
                    pcm = (np.clip(tail, -1.0, 1.0) * 32767).astype("<i2").tobytes()
                    self._put(job, pcm)
                    r.samples += tail.size
        finally:
            self.engine.release(r.utt)

        if error is not None:
            self._put(job, error)
            return
        if cancelled:
            logger.info("cancelled: %r", job.text[:70])
        else:
            took = time.monotonic() - r.started
            audio_s = r.samples / job.sample_rate
            logger.info(
                "%.1fs audio in %.2fs (RTF %.2f, queued %.0f ms, first chunk %.0f ms, %d others running): %r",
                audio_s, took, took / max(audio_s, 1e-6), (r.started - job.created) * 1000,
                ((r.first or r.started) - r.started) * 1000, self.active, job.text[:70],
            )
        self._put(job, None)
