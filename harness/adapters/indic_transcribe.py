"""bodhan-ai Indic-Transcribe Core / Flex (plan §3.2), the repo's own transformers code, bf16 on GPU, greedy.

Variants
  core: auto-lid (model's default LID over its recommended 25 languages), auto-lid7 (LID restricted to our 7
        languages; added: decoding variation, cf. Whisper W1), oracle-lang (upper bound)
  flex: auto-lid-{native,mixed} (plan), auto-lid7-{native,mixed} (added), oracle-lang-mixed (upper bound)
Also provides the Core identify() LID front-end (plan §3.4).
"""
from __future__ import annotations

import sys
import warnings

import soundfile as sf
import torch
from huggingface_hub import HfApi, snapshot_download

from .base import LIDAdapter, STTAdapter

LANGS7 = ["en", "hi", "kn", "te", "ml", "ta", "bn"]
REPOS = {"core": "bodhan-ai/indic-transcribe-core", "flex": "bodhan-ai/indic-transcribe-flex"}


def _load_model(flavour):
    repo = REPOS[flavour]
    rev = HfApi().model_info(repo).sha
    d = snapshot_download(repo, revision=rev, ignore_patterns=["nemo/*", "*.png"])
    sys.path.insert(0, d)
    from indic_transcribe import IndicTranscribe  # noqa
    _patch_cache_kwarg()
    return IndicTranscribe.from_pretrained(d), rev


def _patch_cache_kwarg():
    """transformers 5.x generate() passes the KV cache as `cache=`; the repo's forward() only reads
    `past_key_values` (and swallows `cache` in **kwargs), so every step would start from an empty cache
    (first token right, then garbage). Map the kwarg at runtime; the cached repo files are not modified."""
    from modeling_indic_canary import IndicCanaryForConditionalGeneration as M  # noqa
    if getattr(M, "_stteval_patched", False):
        return
    import functools
    orig = M.forward

    @functools.wraps(orig)  # keep the signature: generate() validates kwargs against it
    def forward(self, *a, cache=None, past_key_values=None, **kw):
        return orig(self, *a, past_key_values=past_key_values if past_key_values is not None else cache, **kw)
    M.forward = forward
    M._stteval_patched = True


def _wav(path):
    x, sr = sf.read(path, dtype="float32")
    return torch.from_numpy(x if x.ndim == 1 else x.mean(axis=1))


class IndicTranscribeAdapter(STTAdapter):
    def __init__(self, flavour):
        self.flavour = flavour
        self.model_id = REPOS[flavour]
        self.license_note = "Indic Open Model License v1.0 (custom, gated)"
        self.variant = self.variants()[0]
        self.name = f"indic-transcribe-{flavour}-{self.variant}"

    def variants(self):
        if self.flavour == "core":
            return ["auto-lid", "auto-lid7", "oracle-lang"]
        return ["auto-lid-native", "auto-lid-mixed", "auto-lid7-native", "auto-lid7-mixed", "oracle-lang-mixed"]

    def set_variant(self, v):
        self.variant = v
        self.name = f"indic-transcribe-{self.flavour}-{v}"

    def load(self):
        self.asr, self.revision = _load_model(self.flavour)

    def transcribe(self, wav_path, lang_hint=None):
        v = self.variant
        mode = "mixed" if v.endswith("mixed") else "native"
        wav = _wav(wav_path)
        kw = dict(mode=mode, return_lid=True, num_beams=1, do_sample=False)
        if self.cap:
            kw["max_new_tokens"] = self.cap(len(wav) / 16000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if v.startswith("oracle"):
                text, lid = self.asr.transcribe(wav, lang=lang_hint, **kw)
            elif v.startswith("auto-lid7"):
                text, lid = self.asr.transcribe(wav, lang=None, allowed_langs=LANGS7, **kw)
            else:
                text, lid = self.asr.transcribe(wav, lang=None, **kw)
        return {"text": text, "lang": lid["lang"] if lid else lang_hint,
                "extra": {"lid_topk": [(l, round(float(p), 4)) for l, p in (lid or {}).get("topk", [])][:5]}}


class CoreLID(LIDAdapter):
    name = "lid-indic-transcribe-core"

    def load(self):
        self.asr, self.revision = _load_model("core")

    def predict(self, wav_path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            top = self.asr.identify(_wav(wav_path), topk=7, allowed_langs=LANGS7)
        probs = {l: 0.0 for l in LANGS7}
        for l, p in top:
            probs[l] = float(p)
        s = sum(probs.values()) or 1.0
        probs = {k: v / s for k, v in probs.items()}
        return {"lang": max(probs, key=probs.get), "probs": probs}
