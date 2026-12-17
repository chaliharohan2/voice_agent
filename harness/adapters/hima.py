"""Prahaladha/hima-asr (plan §3.2). Loaded as the card shows (dtype float32; the model autocasts to bf16 on CUDA).

The card's `transcribe(language=None, style=...)` ignores `style` when no language is given (the style tag is only
injected together with a language). So:
  auto        card default: language=None; the model writes its own <language style> tag
  auto-native / auto-mixed   the model's own language tag is read from a short first pass (no labels, 8 pieces),
              then the clip is decoded with "<language native|mixed>" forced. Encoder runs once.
  auto7-mixed  auto-mixed limited to our 7 languages (Step 3b.2): the model's own tag is kept when it names one of
              en hi kn te ml ta bn, so those clips come out exactly as in auto-mixed. When the tag names another language,
              the 7 allowed tags are scored against the audio and the most likely one is forced. When the model writes no
              tag at all (mostly noise and silence) nothing is forced: forcing a language there made it invent words,
              including yes-words (false "yes" 15/800 instead of 3/800).
  oracle-lang-mixed          upper bound
Loads the pinned local mirror models_local/hima_asr_7f7fd30 (Step 3b.5), never the Hub.
Clips under 1 s are padded with trailing silence to 1.0 s (card: 1-30 s); `extra.padded` records it.
"""
from __future__ import annotations

import re

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel

from .base import STTAdapter

REPO = "Prahaladha/hima-asr"
REVISION = "7f7fd3034a7fed7fdd1c752e3d83251ce0a7dd7b"
LOCAL = __import__("pathlib").Path(__file__).resolve().parents[2] / "models_local" / "hima_asr_7f7fd30"
OURS = ("en", "hi", "kn", "te", "ml", "ta", "bn")
TAG_RE = re.compile(r"<\s*([a-z]+)\s+(native|mixed)\s*>")


class HimaAdapter(STTAdapter):
    model_id = REPO
    license_note = "Apache-2.0 + Gemma Terms of Use (decoder)"

    def __init__(self):
        self.variant = "auto"
        self.name = "hima-asr-auto"

    def variants(self):
        return ["auto", "auto-native", "auto-mixed", "auto7-mixed", "oracle-lang-mixed"]

    def set_variant(self, v):
        self.variant, self.name = v, f"hima-asr-{v}"

    def load(self):
        self.revision = REVISION
        self.m = AutoModel.from_pretrained(str(LOCAL), trust_remote_code=True, local_files_only=True, dtype=torch.float32).to("cuda").eval()
        mod = __import__(type(self.m).__module__, fromlist=["x"])
        self.clean_text, self.names = mod.clean_text, mod.LANGUAGE_NAMES
        self.rev_names = {v: k for k, v in self.names.items()}
        self.tok = self.m._get_helpers()[1]
        lt = self.tok("<", add_special_tokens=False)["input_ids"]
        self.cands = {l: self.tok("<%s mixed>" % self.names[l], add_special_tokens=False)["input_ids"][:-2] for l in OURS}
        assert all(c[:len(lt)] == lt for c in self.cands.values()), self.cands

    @torch.no_grad()
    def pick7(self, frames, counts):
        """The most likely of our 7 language tags for one clip: sum of log-probabilities of "<language" given the audio."""
        langs = list(self.cands)
        n = len(langs)
        frames = frames.reshape(-1, frames.shape[-1])
        pre = self.m._prefixes(torch.cat([frames] * n), counts.repeat(n), [self.cands[l] for l in langs])
        L = max(p.shape[0] for p in pre)
        x = torch.zeros(n, L, pre[0].shape[-1], device=frames.device, dtype=pre[0].dtype)
        att = torch.zeros(n, L, device=frames.device, dtype=torch.long)
        for i, p in enumerate(pre):
            x[i, L - p.shape[0]:] = p
            att[i, L - p.shape[0]:] = 1
        h = self.m.text_decoder.model(inputs_embeds=x, attention_mask=att).last_hidden_state
        logp = torch.log_softmax(self.m.text_decoder.lm_head(h).float(), -1)
        score = {}
        for i, l in enumerate(langs):
            ids = self.cands[l]
            rows = self.m.rows(torch.tensor(ids, device=frames.device))
            pos = torch.arange(L - len(ids) - 1, L - 1, device=frames.device)    # the position before each label piece predicts it
            score[l] = float(logp[i, pos, rows].sum())
        return max(score, key=score.get), score

    @torch.no_grad()
    def transcribe(self, wav_path, lang_hint=None):
        x, sr = sf.read(wav_path, dtype="float32")
        x = x if x.ndim == 1 else x.mean(axis=1)
        lim = {"most_pieces": self.cap(len(x) / 16000)} if self.cap else {}
        padded = False
        if len(x) < 16000:
            x = np.concatenate([x, np.zeros(16000 - len(x), dtype=np.float32)])
            padded = True
        v = self.variant
        with torch.autocast("cuda", dtype=torch.bfloat16):
            frames, counts = self.m._hear([x])
            detected = None
            if v == "auto":
                w = self.m._write(frames, counts, labels=None, **lim)[0]
                raw = self.tok.decode(w)
                m = TAG_RE.search(raw)
                detected = self.rev_names.get(m.group(1)) if m else None
                return {"text": self.clean_text(raw), "lang": detected,
                        "extra": {"padded": padded, "tag": m.group(0) if m else None}}
            style = "mixed" if v.endswith("mixed") else "native"
            if v.startswith("oracle"):
                lang = lang_hint
            else:
                head = self.tok.decode(self.m._write(frames, counts, labels=None, most_pieces=8)[0])
                m = TAG_RE.search(head)
                lang = self.rev_names.get(m.group(1)) if m else None
                detected = lang
                if v == "auto7-mixed" and m and lang not in OURS:   # a tag naming another language; no tag at all is left alone
                    lang, _ = self.pick7(frames, counts)
                    return self._forced(frames, counts, lang, style, lim, padded, {"model_tag": detected or (m.group(0) if m else None)})
            if lang is None or lang not in self.names:
                w = self.m._write(frames, counts, labels=None, **lim)[0]
                return {"text": self.clean_text(self.tok.decode(w)), "lang": None, "extra": {"padded": padded, "tag_missing": True}}
            return self._forced(frames, counts, lang, style, lim, padded, {})

    def _forced(self, frames, counts, lang, style, lim, padded, extra):
        ids = self.tok("<%s %s>" % (self.names[lang], style), add_special_tokens=False)["input_ids"]
        w = self.m._write(frames, counts, labels=[ids], **lim)[0]
        return {"text": self.clean_text(self.tok.decode(w)), "lang": lang, "extra": {"padded": padded, **extra}}
