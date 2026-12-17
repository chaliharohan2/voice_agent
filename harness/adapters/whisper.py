"""Whisper variants W0-W5 (plan §3.1) and Trelis/tara (§3.5) with HF transformers, bf16, greedy.

W0  auto language detection, unconstrained (Whisper's own LID over all 99 languages)
W1  LID restricted to {en,hi,kn,te,ml,ta,bn}: softmax of the 7 language-token logits, argmax
W2-tau  W1 + Indic bias: top is en but some Indic language has restricted prob >= tau -> decode as that language
W3  dual decode: top Indic language and en, keep the hypothesis with the higher mean token log-prob
W5-<base>  <base> + prompt_ids with a short mixed-script example in the detected language
oracle  ground-truth language (upper bound; labelled oracle-lang)
LID probabilities are taken from the first decoder step after <|startoftranscript|>; the encoder output is reused
for the decode(s), so the reported latency includes LID and every decode.
"""
from __future__ import annotations

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

from .base import LIDAdapter, STTAdapter

LANGS7 = ["en", "hi", "kn", "te", "ml", "ta", "bn"]
INDIC = ["hi", "kn", "te", "ml", "ta", "bn"]
# W5 prompts: short mixed-script examples (Hindi from the plan; others written for this eval, not native-reviewed)
PROMPTS = {
    "hi": "हाँ, मेरा order cancel कर दो",
    "bn": "হ্যাঁ, আমার order cancel করে দিন",
    "ta": "ஆமா, என் order cancel பண்ணுங்க",
    "te": "అవును, నా order cancel చేయండి",
    "kn": "ಹೌದು, ನನ್ನ order cancel ಮಾಡಿ",
    "ml": "അതെ, എന്റെ order cancel ചെയ്യണം",
    "en": "Yes, please cancel my order.",
}
MAX_NEW = 440


def load_wav(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == 16000, sr
    return x


class WhisperAdapter(STTAdapter):
    limit = MAX_NEW

    def __init__(self, model_id, prefix):
        self.model_id, self.prefix = model_id, prefix
        self.name = f"{prefix}-W0"
        self.variant = "W0"
        self.license_note = "MIT" if "turbo" in model_id else "Apache-2.0"

    def variants(self):
        return ["W0", "W1", "W2-0.1", "W2-0.2", "W2-0.3", "W3", "oracle"]

    def set_variant(self, v):
        self.variant = v
        self.name = f"{self.prefix}-{v}" if v != "oracle" else f"{self.prefix}-oracle-lang"

    def load(self):
        from huggingface_hub import HfApi
        self.revision = HfApi().model_info(self.model_id).sha
        self.proc = WhisperProcessor.from_pretrained(self.model_id, revision=self.revision)
        self.model = WhisperForConditionalGeneration.from_pretrained(self.model_id, revision=self.revision,
                                                                     torch_dtype=torch.bfloat16).to("cuda").eval()
        gc = self.model.generation_config
        self.lang_to_id = gc.lang_to_id
        self.id_to_lang = {v: k.strip("<|>") for k, v in gc.lang_to_id.items()}
        self.ids7 = [gc.lang_to_id[f"<|{l}|>"] for l in LANGS7]
        self.sot = gc.decoder_start_token_id
        self.tok = self.proc.tokenizer

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def _encode(self, x):
        feats = self.proc(x, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.bfloat16)
        enc = self.model.model.encoder(feats)
        return feats, enc

    @torch.inference_mode()
    def _lid(self, enc):
        dec = torch.tensor([[self.sot]], device="cuda")
        logits = self.model(encoder_outputs=enc, decoder_input_ids=dec).logits[0, -1].float()
        all_lang_ids = list(self.id_to_lang)
        full = torch.softmax(logits[all_lang_ids], dim=-1)
        top_full = self.id_to_lang[all_lang_ids[int(full.argmax())]]
        p7 = torch.softmax(logits[self.ids7], dim=-1).cpu().numpy()
        return {l: float(p) for l, p in zip(LANGS7, p7)}, top_full

    @torch.inference_mode()
    def _decode(self, feats, enc, lang, prompt=None):
        import copy
        gcfg = copy.deepcopy(self.model.generation_config)
        gcfg.output_scores = True
        gcfg.return_dict_in_generate = True
        kw = dict(task="transcribe", max_new_tokens=self.limit, num_beams=1, do_sample=False, generation_config=gcfg)
        if enc is None:  # W0: generate's own language detection needs input_features only
            kw["input_features"] = feats
        else:
            kw["encoder_outputs"] = BaseModelOutput(last_hidden_state=enc.last_hidden_state)
        if lang:
            kw["language"] = lang
        if prompt:
            pids = self.tok.get_prompt_ids(prompt)
            kw["prompt_ids"] = torch.tensor(pids, device="cuda")
            kw["max_new_tokens"] = MAX_NEW - len(pids) - 4
        out = self.model.generate(**kw)
        seq = out.sequences[0]
        scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0].float().cpu().numpy()
        gen = seq[-len(scores):].tolist()
        special = set(self.tok.all_special_ids)
        lp = [s for t, s in zip(gen, scores) if t not in special and np.isfinite(s)]
        text = self.tok.decode(seq, skip_special_tokens=True).strip()
        if prompt and text.startswith(prompt):
            text = text[len(prompt):].strip()
        detected = next((self.id_to_lang[t] for t in seq.tolist() if t in self.id_to_lang), None)
        return text, (float(np.mean(lp)) if lp else -99.0), detected

    def transcribe(self, wav_path, lang_hint=None):
        x = load_wav(wav_path)
        self.limit = min(MAX_NEW, self.cap(len(x) / 16000)) if self.cap else MAX_NEW
        v = self.variant
        if v == "W0":
            feats = self.proc(x, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.bfloat16)
            enc = None
        else:
            feats, enc = self._encode(x)
        if v == "W0":
            text, lp, det = self._decode(feats, None, None)
            return {"text": text, "lang": det, "extra": {"mean_logprob": lp}}
        if v == "oracle":
            text, lp, _ = self._decode(feats, enc, lang_hint)
            return {"text": text, "lang": lang_hint, "extra": {}}
        p7, top_full = self._lid(enc)
        top = max(p7, key=p7.get)
        extra = {"lid7": {k: round(val, 4) for k, val in p7.items()}, "lid_top_all": top_full}
        base = v[3:] if v.startswith("W5-") else v
        if base == "W1":
            lang = top
        elif base.startswith("W2"):
            tau = float(base.split("-")[1])
            lang = top
            if top == "en":
                ind = max(INDIC, key=lambda l: p7[l])
                if p7[ind] >= tau:
                    lang = ind
        elif base == "W3":
            ind = max(INDIC, key=lambda l: p7[l])
            prompt = PROMPTS[ind] if v.startswith("W5-") else None
            t_i, lp_i, _ = self._decode(feats, enc, ind, prompt)
            t_e, lp_e, _ = self._decode(feats, enc, "en", PROMPTS["en"] if v.startswith("W5-") else None)
            extra.update({"lp_indic": lp_i, "lp_en": lp_e, "indic_lang": ind})
            return ({"text": t_i, "lang": ind, "extra": extra} if lp_i >= lp_e else {"text": t_e, "lang": "en", "extra": extra})
        else:
            raise ValueError(v)
        prompt = PROMPTS[lang] if v.startswith("W5-") else None
        text, lp, _ = self._decode(feats, enc, lang, prompt)
        extra["mean_logprob"] = lp
        return {"text": text, "lang": lang, "extra": extra}


class WhisperLID(LIDAdapter):
    """whisper-large-v3-turbo LID head restricted to the 7 languages (= W1's LID)."""
    name = "lid-whisper-turbo"

    def load(self):
        self.w = WhisperAdapter("openai/whisper-large-v3-turbo", "whisper-turbo")
        self.w.load()
        self.revision = self.w.revision

    def predict(self, wav_path):
        _, enc = self.w._encode(load_wav(wav_path))
        p7, _ = self.w._lid(enc)
        return {"lang": max(p7, key=p7.get), "probs": p7}


class TaraAdapter(WhisperAdapter):
    """Trelis/tara (Whisper-large-v3 fine-tune) in <|hi|><|mixedcode|> mode (plan §3.5), Hindi/Hinglish sets only."""

    def __init__(self):
        super().__init__("Trelis/tara", "tara")
        self.license_note = "Apache-2.0"
        self.set_variant("hi-mixedcode")

    def variants(self):
        return ["hi-mixedcode"]

    def set_variant(self, v):
        self.variant, self.name = v, f"tara-{v}"

    def load(self):
        super().load()
        self.mc = self.tok.convert_tokens_to_ids("<|mixedcode|>")
        self.ids = [self.tok.convert_tokens_to_ids(t) for t in ("<|hi|>", "<|mixedcode|>", "<|transcribe|>", "<|notimestamps|>")]

    @torch.inference_mode()
    def transcribe(self, wav_path, lang_hint=None):
        feats = self.proc(load_wav(wav_path), sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.bfloat16)
        # transformers 5 dropped forced_decoder_ids; feed the <|sot|><|hi|><|mixedcode|><|transcribe|><|notimestamps|>
        # prefix as decoder_input_ids through the generic GenerationMixin.generate (Whisper's own generate would
        # rebuild the prefix without <|mixedcode|>).
        from transformers.generation.utils import GenerationMixin
        prefix = torch.tensor([[self.sot, *self.ids]], device="cuda")
        out = GenerationMixin.generate(self.model, input_features=feats, decoder_input_ids=prefix,
                                       max_new_tokens=MAX_NEW - prefix.shape[1], num_beams=1, do_sample=False)
        return {"text": self.tok.decode(out[0][prefix.shape[1]:], skip_special_tokens=True).strip(), "lang": "hi", "extra": {}}
