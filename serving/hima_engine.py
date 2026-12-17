"""Hima ASR for serving: the Step 3b `auto7-mixed` behaviour with the loop guard, for a batch of clips at once.

Same model and steps as harness/adapters/hima.py (variant auto7-mixed, cap from harness/loop_guard.py) so the server
gives the transcripts that were evaluated:
  1. clips under 1 s get trailing silence up to 1 s (Hima's documented minimum); the output cap uses the length before padding
  2. one encoder pass for the batch (Hima's own `_hear`)
  3. a short first pass (8 pieces, no label) reads the model's own language tag (Hima's own `_write`)
  4. per clip: a tag naming one of our 7 languages is kept; a tag naming another language is replaced by the most likely
     of our 7 (scored against the audio); no tag at all (mostly noise) is left alone
  5. one decoding pass for the batch, each clip with its own forced tag (or none) and its own output cap
  6. clean_text (Hima's own) and collapse() of back-to-back repeats (harness/loop_guard.py)
Two steps need code of ours, both so that a clip comes out the same in a batch as alone:
  - `_hear_batch`: Hima's `_hear` makes the features of the whole batch in one call, which pads the audio of shorter clips
    with zeros before the spectrogram and changes their last frames (12% of transcripts changed in batches of 8). Here the
    features are made per clip, exactly as for a clip alone, and only then padded for the encoder (padding is masked).
  - `_write_capped`: Hima's `_write` takes one output cap for the whole batch; this copy takes one cap per clip.
Nothing else of the model is changed.

Loads only the pinned local copy (models_local/hima_asr_7f7fd30, commit 7f7fd30), offline.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel  # noqa: E402
from transformers.models.qwen3_asr.modeling_qwen3_asr import _get_feat_extract_output_lengths as _feat_lengths  # noqa: E402

MODEL_DIR = Path(os.environ.get("HIMA_DIR", Path(__file__).resolve().parent.parent / "models_local" / "hima_asr_7f7fd30"))
REVISION = "7f7fd3034a7fed7fdd1c752e3d83251ce0a7dd7b"
RATE = 16000
WINDOW = 50                                     # modeling_hima_asr.WINDOW
MAX_SECONDS = 30.0
OURS = ("en", "hi", "kn", "te", "ml", "ta", "bn")
TAG_RE = re.compile(r"<\s*([a-z]+)\s+(native|mixed)\s*>")
CAP_K, CAP_C, CAP_CEILING = 12.95, 16, 440      # results/loop_guard_caps.json["hima"]; loop_guard.max_tokens


def max_tokens(seconds: float) -> int:
    return min(CAP_CEILING, math.ceil(seconds * CAP_K) + CAP_C)


def _min_repeats(n: int) -> int:
    return 6 if n == 1 else 4


def collapse(text: str, max_n: int = 12) -> str:
    """harness/loop_guard.collapse, unchanged."""
    words = (text or "").split()
    key = [re.sub(r"[^\w]", "", w.lower()) or w for w in words]
    out, i = [], 0
    while i < len(words):
        for n in range(1, min(max_n, (len(words) - i) // 2) + 1):
            reps = 1
            while key[i + reps * n:i + (reps + 1) * n] == key[i:i + n]:
                reps += 1
            if reps >= _min_repeats(n):
                out += words[i:i + n]
                i += reps * n
                rest = words[i:]
                if len(rest) <= n and " ".join(words[i - n:i]).startswith(" ".join(rest)):
                    i = len(words)
                break
        else:
            out.append(words[i])
            i += 1
    text = re.sub(r"([^\d\s]{1,8}?)\1{7,}", r"\1", " ".join(out))
    return re.sub(r"(\d)\1{11,}", r"\1", text)


class HimaEngine:
    def __init__(self, device: str = "cuda"):
        self.m = AutoModel.from_pretrained(str(MODEL_DIR), trust_remote_code=True, local_files_only=True,
                                           dtype=torch.float32).to(device).eval()
        self._keep, self._want_scores = 0.0, False
        mod = __import__(type(self.m).__module__, fromlist=["x"])
        self.clean_text, self.names = mod.clean_text, mod.LANGUAGE_NAMES
        self._loop_length, self._cut_loop = mod._loop_length, mod._cut_loop
        self.rev_names = {v: k for k, v in self.names.items()}
        self.tok = self.m._get_helpers()[1]
        lt = self.tok("<", add_special_tokens=False)["input_ids"]
        self.cands = {l: self.tok("<%s mixed>" % self.names[l], add_special_tokens=False)["input_ids"][:-2] for l in OURS}
        assert all(c[:len(lt)] == lt for c in self.cands.values()), self.cands
        self.device = torch.device(device)
        self.positions = True       # pass position ids that skip the left padding (as for a clip alone)

    def label(self, lang: str) -> list[int]:
        return self.tok("<%s mixed>" % self.names[lang], add_special_tokens=False)["input_ids"]

    def transcribe(self, sounds: list[np.ndarray], languages: list[str | None] | None = None,
                   max_seconds: float = 240.0, call_languages: list[str | None] | None = None,
                   keep_margin: float = 0.0, return_scores: bool = False) -> list[dict]:
        """sounds: 16 kHz mono float32 arrays, 0 < length <= 30 s. languages: per clip, None (detect) or a code to force.
        A batch holding more than `max_seconds` of audio is run as several smaller ones, in order, to bound memory
        (32 clips of 20-30 s peak at 9 GB; 240 s of audio at about 4 GB).
        call_languages: per clip, the call's current language (a hint, not forced). With keep_margin > 0, when Hima's tag
        is another of our 7 languages, the call's language is kept unless Hima's tag scores higher by more than
        keep_margin (log-probability of the tag given the audio; Step 4b C2). return_scores adds the 7 tag scores."""
        languages = languages or [None] * len(sounds)
        call_languages = call_languages or [None] * len(sounds)
        self._keep, self._want_scores = keep_margin, return_scores
        out, start, total = [], 0, 0.0
        for i, x in enumerate(sounds):
            sec = max(len(x), RATE) / RATE
            if i > start and total + sec > max_seconds:
                out += self._transcribe(sounds[start:i], languages[start:i], call_languages[start:i])
                start, total = i, 0.0
            total += sec
        return out + self._transcribe(sounds[start:], languages[start:], call_languages[start:])

    @torch.no_grad()
    def _transcribe(self, sounds: list[np.ndarray], languages: list[str | None], hints: list[str | None]) -> list[dict]:
        caps = [max_tokens(len(x) / RATE) for x in sounds]
        padded = [len(x) < RATE for x in sounds]
        xs = [np.concatenate([x, np.zeros(RATE - len(x), dtype=np.float32)]) if p else x for x, p in zip(sounds, padded)]
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            frames, counts = self._hear_batch(xs)
            flat = frames.reshape(-1, frames.shape[-1])
            starts = [0] + torch.cumsum(counts, 0).tolist()[:-1]
            need_head = [i for i, l in enumerate(languages) if l is None]
            heads = {}
            if need_head:
                sub = flat if len(need_head) == len(xs) else torch.cat([flat[starts[i]:starts[i] + int(counts[i])] for i in need_head])
                for i, w in zip(need_head, self.m._write(sub, counts[need_head], labels=None, most_pieces=8)):
                    heads[i] = self.tok.decode(w)
            labels, out = [], []
            for i, forced in enumerate(languages):
                info = {"padded": padded[i], "seconds": round(len(sounds[i]) / RATE, 3)}
                if forced is not None:
                    lang, info["language_by"] = forced, "request"
                else:
                    tag = TAG_RE.search(heads[i])
                    lang = self.rev_names.get(tag.group(1)) if tag else None
                    info["model_tag"] = tag.group(0) if tag else None
                    clip = (flat[starts[i]:starts[i] + int(counts[i])], counts[i:i + 1])
                    hint = hints[i] if hints[i] in OURS else None
                    scores = None
                    if self._want_scores or (tag and lang not in OURS) or (self._keep > 0 and hint and lang in OURS and lang != hint):
                        scores = self.scores7(*clip)
                    if tag and lang not in OURS:            # a tag naming another language: the most likely of our 7
                        lang = max(scores, key=scores.get)
                        info["language_by"] = "restricted to 7"
                    elif lang is not None:
                        info["language_by"] = "model"
                    if self._keep > 0 and hint and lang is not None and lang != hint and scores[lang] - scores[hint] <= self._keep:
                        info["language_by"] = f"call language kept ({lang} by {scores[lang] - scores[hint]:.2f})"
                        lang = hint
                    if self._want_scores and scores is not None:
                        info["scores"] = {k: round(v, 3) for k, v in scores.items()}
                labels.append(self.label(lang) if lang is not None else [])
                info["language"] = lang
                info["language_tag"] = "<%s mixed>" % self.names[lang] if lang is not None else None
                out.append(info)
            written = self._write_capped(frames, counts, labels, caps)
        for info, w in zip(out, written):
            text = self.clean_text(self.tok.decode(w))
            info["text"] = collapse(text) if text.strip() else text
        return out

    @torch.no_grad()
    def _hear_batch(self, sounds):
        """Hima's `_hear`, with the features made per clip (see the module docstring)."""
        fe = self.m._get_helpers()[0]
        feats = [fe([x], sampling_rate=RATE, padding=True, truncation=False, return_attention_mask=True, n_window=WINDOW,
                    return_tensors="pt") for x in sounds]
        T = max(f["input_features"].shape[-1] for f in feats)
        picture = torch.zeros(len(feats), feats[0]["input_features"].shape[1], T)
        mask = torch.zeros(len(feats), T, dtype=torch.long)
        for i, f in enumerate(feats):
            t = f["input_features"].shape[-1]
            picture[i, :, :t] = torch.as_tensor(f["input_features"][0]).float()
            mask[i, :t] = torch.as_tensor(f["attention_mask"][0]).long()
        picture, mask = picture.to(self.device), mask.to(self.device)
        frames = self.m.audio_encoder(picture, mask).last_hidden_state
        counts = _feat_lengths(mask.sum(-1), WINDOW)
        assert int(counts.sum()) == frames.shape[-2], (int(counts.sum()), frames.shape)
        return frames, counts

    @torch.no_grad()
    def pick7(self, frames, counts) -> str:
        """harness/adapters/hima.py pick7, unchanged: the most likely of our 7 tags, from log P("<language" | audio)."""
        score = self.scores7(frames, counts)
        return max(score, key=score.get)

    def scores7(self, frames, counts) -> dict[str, float]:
        """log P(tag | audio) for each of our 7 "<language mixed>" tags (the scoring pick7 has always used)."""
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
            pos = torch.arange(L - len(ids) - 1, L - 1, device=frames.device)
            score[l] = float(logp[i, pos, rows].sum())
        return score

    @torch.no_grad()
    def _write_capped(self, frames, counts, labels, caps, pieces_per_frame=1.5):
        """Hima's `_write` (modeling_hima_asr.py), with `most_pieces` per clip instead of one for the batch."""
        m = self.m
        dec, emb, end_id = m.text_decoder, m.text_decoder.get_input_embeddings(), m.text_decoder.config.eos_token_id
        prefixes = m._prefixes(frames, counts, labels)
        clips, device, width = len(prefixes), frames.device, prefixes[0].shape[-1]
        longest = max(p.shape[0] for p in prefixes)
        limits = [min(cap, int(pieces_per_frame * int(n)) + 8) for cap, n in zip(caps, counts)]
        inputs = torch.zeros(clips, longest, width, device=device, dtype=prefixes[0].dtype)
        seen = torch.zeros(clips, longest, device=device, dtype=torch.long)
        for i, p in enumerate(prefixes):
            inputs[i, longest - p.shape[0]:] = p
            seen[i, longest - p.shape[0]:] = 1
        pos = (seen.cumsum(-1) - 1).clamp(min=0) if self.positions else None
        out = dec.model(inputs_embeds=inputs, attention_mask=seen, position_ids=pos, use_cache=True)
        memory, last = out.past_key_values, out.last_hidden_state[:, -1]
        written = [[] for _ in range(clips)]
        done = [False] * clips          # kept on the CPU: one GPU->CPU copy per step instead of two per clip per step
        for _ in range(max(caps)):
            choice = dec.lm_head(last).argmax(-1)
            pieces = m.ids(choice).tolist()
            for i in range(clips):
                if pieces[i] == end_id:
                    done[i] = True
                if done[i]:
                    continue
                written[i].append(pieces[i])
                if len(written[i]) >= limits[i]:
                    done[i] = True
                elif self._loop_length(written[i]) > 0:
                    written[i] = self._cut_loop(written[i])
                    done[i] = True
            if all(done):
                break
            seen = torch.cat([seen, torch.ones(clips, 1, device=device, dtype=torch.long)], dim=1)
            pos = seen.sum(-1, keepdim=True) - 1 if self.positions else None
            out = dec.model(inputs_embeds=emb(choice)[:, None], attention_mask=seen, position_ids=pos, past_key_values=memory,
                            use_cache=True)
            memory, last = out.past_key_values, out.last_hidden_state[:, -1]
        return written
