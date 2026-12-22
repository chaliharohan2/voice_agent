"""Sema (travis-moore/sema-tts-afro, an F5-TTS v1 Base fine-tune) for the agent: one sentence per call, references loaded once.

Settings (22 Dec 2026, results/intl/za/report.md): a short reference (the first sentence of the synthetic voice,
intl/voices/za_short, about 2 s) and 16 sampling steps instead of the 7 s reference and 32 steps of the card. That is
about a third of the GPU time per sentence, and the speech models understood it as well (CER on 15 sentences each:
English 1.4, isiXhosa 7.9, isiZulu 10.2 against 6.0, 10.6, 8.3). Speed 1.0 keeps the speaking rate of the long reference.
Batches of sentences are NOT used: f5-tts 1.1.22's batched sampling garbled the speech (CER 22-62%, with either text
padding), and on the GB10 it was slower per sentence than one at a time. Several copies (Ray Serve replicas) are the way
to serve calls in parallel.

    intl/envs/f5/bin/python intl/serving/sema_infer.py [copies]   timing on this GPU: seconds of speech per second
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
VOICES = HERE.parent / "voices/za_short"
STEPS = int(os.environ.get("SEMA_STEPS", "16"))
SPEED = float(os.environ.get("SEMA_SPEED", "1.0"))
TARGET_RMS = 0.1


def checkpoint() -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("travis-moore/sema-tts-afro", allow_patterns=["sema_afro_v1.pt", "vocab.txt"]))


class Sema:
    def __init__(self, voices: Path = VOICES):
        from f5_tts.api import F5TTS
        d = checkpoint()
        self.tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=str(d / "sema_afro_v1.pt"), vocab_file=str(d / "vocab.txt"), use_ema=True, device="cuda")
        self.model, self.vocoder, self.rate = self.tts.ema_model, self.tts.vocoder, self.tts.target_sample_rate
        self.refs = {w.stem: self._reference(w, w.with_suffix(".txt").read_text().strip()) for w in sorted(voices.glob("*.wav"))}

    def _reference(self, path: Path, text: str) -> dict:
        import soundfile as sf
        import soxr
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr != self.rate:
            x = soxr.resample(x, sr, self.rate)
        audio = torch.from_numpy(np.ascontiguousarray(x))[None]
        rms = float(torch.sqrt(torch.mean(audio ** 2)))
        if rms < TARGET_RMS:
            audio = audio * TARGET_RMS / rms
        with torch.inference_mode():
            mel = self.model.mel_spec(audio.cuda()).permute(0, 2, 1)          # (1, n, d)
        if len(text[-1].encode("utf-8")) == 1:
            text = text + " "
        return {"mel": mel, "text": text, "rms": rms}

    def __call__(self, language: str, text: str, steps: int = STEPS, speed: float = SPEED, seed: int = 42) -> np.ndarray:
        """24 kHz float32 audio. As f5_tts.infer.utils_infer.infer_batch_process does for one sentence."""
        from f5_tts.model.utils import convert_char_to_pinyin
        if language not in self.refs:
            raise ValueError(f"no reference voice for {language!r}")
        r = self.refs[language]
        n = r["mel"].shape[1]
        if len(text.encode("utf-8")) < 10:
            speed = 0.3
        duration = n + int(n / len(r["text"].encode("utf-8")) * len(text.encode("utf-8")) / speed)
        with torch.inference_mode():
            out, _ = self.model.sample(cond=r["mel"], text=convert_char_to_pinyin([r["text"] + text]), duration=duration,
                                       steps=steps, cfg_strength=2.0, sway_sampling_coef=-1, seed=seed)
            w = self.vocoder.decode(out[:, n:, :].to(torch.float32).permute(0, 2, 1))
            if r["rms"] < TARGET_RMS:
                w = w * r["rms"] / TARGET_RMS
        return w.squeeze().cpu().numpy().astype(np.float32)


if __name__ == "__main__":
    import sys
    import threading
    sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "frontend")]
    from za_eval import TEXT
    from agent.text import normalize_for_market
    pool = [(lang, normalize_for_market(t, lang)) for lang in ("zu", "xh", "en") for t in TEXT[lang]]
    s = Sema()
    s(*pool[0])
    t = time.time()
    audio = sum(len(s(*p)) for p in pool) / 24000
    dt = time.time() - t
    print(f"steps {STEPS}: {dt / len(pool):.2f} s per sentence, {audio / dt:.1f} s of speech per second", flush=True)
