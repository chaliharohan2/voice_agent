"""Voice activity detection and turn-taking.

`SileroVAD` wraps the Silero VAD ONNX model (CPU, ~0.1 ms per 32 ms frame).
`TurnDetector` turns a stream of 16 kHz PCM into "speech started" and
"speech ended, here is the utterance" events. It runs in the backend so that
clients only have to stream raw microphone audio.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512          # 32 ms; the frame size Silero expects at 16 kHz
CONTEXT_SAMPLES = 64
FRAME_MS = FRAME_SAMPLES * 1000 / SAMPLE_RATE

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "silero_vad.onnx"


class SileroVAD:
    """Stateless wrapper around the ONNX session; safe to share between sessions."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self._session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)

    def new_state(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((2, 1, 128), dtype=np.float32), np.zeros(CONTEXT_SAMPLES, dtype=np.float32)

    def probability(
        self, frame: np.ndarray, state: tuple[np.ndarray, np.ndarray]
    ) -> tuple[float, tuple[np.ndarray, np.ndarray]]:
        """Speech probability for one 512-sample float32 frame in [-1, 1]."""
        rnn_state, context = state
        x = np.concatenate([context, frame])[None, :]
        out, rnn_state = self._session.run(None, {"input": x, "state": rnn_state, "sr": self._sr})
        return float(out[0, 0]), (rnn_state, frame[-CONTEXT_SAMPLES:].copy())


@dataclass
class TurnEvent:
    kind: str                      # "speech_start" | "speech_end"
    audio: np.ndarray | None = None  # int16 @ 16 kHz, only on speech_end
    speech_ms: float = 0.0           # voiced duration, only on speech_end


class TurnDetector:
    """Streaming end-of-turn detection on 16 kHz mono int16 audio.

    Speech starts once `min_speech_ms` of consecutive voiced frames are seen and
    ends after `silence_ms` without speech. The returned utterance includes
    `pre_roll_ms` of audio from before the start. The pre-roll is generous on
    purpose: a short opening word followed by a pause ("Yes, ... please go
    ahead") often does not trigger the detector by itself, and would otherwise
    be cut off. The extra audio costs the model only a handful of tokens.
    """

    def __init__(
        self,
        vad: SileroVAD,
        *,
        threshold: float = 0.5,
        min_speech_ms: int = 130,
        silence_ms: int = 700,
        pre_roll_ms: int = 900,
        max_utterance_s: float = 30.0,
        refresh_s: float = 0.0,
    ) -> None:
        self.vad = vad
        self.threshold = threshold
        self.release_threshold = max(threshold - 0.15, 0.05)
        self.min_speech_frames = max(1, round(min_speech_ms / FRAME_MS))
        self.silence_frames = max(1, round(silence_ms / FRAME_MS))
        self.pre_roll_frames = max(1, round(pre_roll_ms / FRAME_MS))
        self.max_frames = int(max_utterance_s * 1000 / FRAME_MS)
        # Silero's recurrent state drifts after speech and through long quiet, and then misses short answers
        # (56% of real yes/no clips caught after a caller line + 12 s of quiet, 92% with a fresh state). With
        # refresh_s > 0 the state is renewed after that long without a voiced frame, outside speech (Step 4b C1).
        self.refresh_frames = round(refresh_s * 1000 / FRAME_MS) if refresh_s > 0 else 0
        self.reset()

    def reset(self) -> None:
        self._state = self.vad.new_state()
        self._pending = np.zeros(0, dtype=np.int16)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=self.pre_roll_frames + self.min_speech_frames)
        self._frames: list[np.ndarray] = []
        self._in_speech = False
        self._voiced_run = 0
        self._silent_run = 0
        self._voiced_total = 0
        self._quiet = 0

    def set_sensitivity(self, threshold: float, min_speech_ms: int) -> None:
        """Change the start threshold and the voiced run needed to start a turn (the short-answer window, Step 4b C1)."""
        self.threshold = threshold
        self.release_threshold = max(threshold - 0.15, 0.05)
        self.min_speech_frames = max(1, round(min_speech_ms / FRAME_MS))
        self._pre_roll = deque(self._pre_roll, maxlen=self.pre_roll_frames + self.min_speech_frames)

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def feed(self, pcm: np.ndarray) -> list[TurnEvent]:
        """Add int16 samples; returns any turn events they completed."""
        events: list[TurnEvent] = []
        if self._pending.size:
            pcm = np.concatenate([self._pending, pcm])
        n_frames = pcm.size // FRAME_SAMPLES
        self._pending = pcm[n_frames * FRAME_SAMPLES :].copy()
        for i in range(n_frames):
            frame = pcm[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]
            event = self._step(frame)
            if event is not None:
                events.append(event)
        return events

    def _step(self, frame: np.ndarray) -> TurnEvent | None:
        if self.refresh_frames and not self._in_speech and self._quiet >= self.refresh_frames:
            self._state = self.vad.new_state()
            self._quiet = 0
        event = self._detect(frame)
        self._quiet = 0 if (self._in_speech or self._voiced_run) else self._quiet + 1
        return event

    def _detect(self, frame: np.ndarray) -> TurnEvent | None:
        prob, self._state = self.vad.probability(frame.astype(np.float32) / 32768.0, self._state)

        if not self._in_speech:
            self._pre_roll.append(frame)
            self._voiced_run = self._voiced_run + 1 if prob >= self.threshold else 0
            if self._voiced_run >= self.min_speech_frames:
                self._in_speech = True
                self._frames = list(self._pre_roll)
                self._pre_roll.clear()
                self._voiced_total = self._voiced_run
                self._voiced_run = 0
                self._silent_run = 0
                return TurnEvent("speech_start")
            return None

        self._frames.append(frame)
        if prob >= self.release_threshold:
            self._silent_run = 0
            self._voiced_total += 1
        else:
            self._silent_run += 1
        if self._silent_run >= self.silence_frames or len(self._frames) >= self.max_frames:
            # Keep a short tail of the closing silence; drop the rest.
            keep_tail = min(self._silent_run, 6)
            frames = self._frames[: len(self._frames) - self._silent_run + keep_tail]
            audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.int16)
            speech_ms = self._voiced_total * FRAME_MS
            self._frames = []
            self._in_speech = False
            self._silent_run = 0
            self._voiced_total = 0
            return TurnEvent("speech_end", audio=audio, speech_ms=speech_ms)
        return None
