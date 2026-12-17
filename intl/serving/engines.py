"""Models that vLLM cannot run on its own, one class each, loaded inside a Ray Serve deployment (server.py).

Speech to text:  transcribe(x: float32 mono 16 kHz, language) -> {"text", "language"}
Text to speech:  speech(text, voice, language, temperature) -> async generator of float32 mono chunks at 24 kHz
"""
import asyncio
import json
import re
import sys
from pathlib import Path

import numpy as np

VOICES = Path(__file__).resolve().parents[1] / "voices"
THAI = re.compile(r"[฀-๿]")


def snapshot(repo):
    """The downloaded copy in the Hugging Face cache. (snapshot_download refuses copies where only the needed files were fetched.)"""
    if repo.startswith("local:"):           # made by intl/convert_turbo.py
        return Path(__file__).resolve().parents[2] / "models_local" / repo[6:]
    from huggingface_hub.constants import HF_HUB_CACHE
    d = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    return d / "snapshots" / (d / "refs/main").read_text().strip()


# --------------------------------------------------------------------------- speech to text

class TinyMalaysian:
    """Scicom-intl/Tiny-Malaysian-STT-Transducer (v6, whole clips): ONNX on the CPU through sherpa-onnx."""
    gpu = False

    def __init__(self):
        import sherpa_onnx
        d = snapshot("Scicom-intl/Tiny-Malaysian-STT-Transducer")
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=f"{d}/encoder.int8.onnx", decoder=f"{d}/decoder.int8.onnx", joiner=f"{d}/joiner.int8.onnx", tokens=f"{d}/tokens.txt",
            num_threads=2, sample_rate=16000, feature_dim=80, decoding_method="greedy_search")

    def transcribe(self, x, language=None):
        s = self.rec.create_stream()
        s.accept_waveform(16000, x)
        self.rec.decode_stream(s)
        return {"text": s.result.text.strip(), "language": None}    # the model does not say which language it heard


class Paxa:
    """paxalabs/paxa-poopeyasr-50m: the repository's own PyTorch code, on the CPU (its published setting)."""
    gpu = False

    def __init__(self):
        import torch
        torch.set_num_threads(4)
        d = snapshot("paxalabs/paxa-poopeyasr-50m")
        sys.path.insert(0, str(d))
        from infer import Model
        self.model = Model.load(str(d), device="cpu")

    def transcribe(self, x, language=None):
        text = " ".join(self.model.transcribe(x)["text"].split())
        return {"text": text, "language": ("th" if THAI.search(text) else "en") if text else None}


class TyphoonNemotron:
    """typhoon-ai/typhoon-asr-streaming-nemotron-0.6b through NeMo, whole utterances (the agent cuts them with its VAD)."""
    gpu = True

    def __init__(self):
        import torch
        import nemo.collections.asr as nemo_asr
        d = snapshot("typhoon-ai/typhoon-asr-streaming-nemotron-0.6b")
        self.model = nemo_asr.models.ASRModel.restore_from(str(next(d.glob("*.nemo"))), map_location=torch.device("cuda")).eval()
        self.model.encoder.set_default_att_context_size([56, 13])   # widest look-ahead it was trained with: best accuracy
        self.model.set_inference_prompt("th-TH")
        self.model.decoding.set_strip_lang_tags(True)

    def transcribe(self, x, language=None):
        out = self.model.transcribe(audio=[x], target_lang="th-TH", return_hypotheses=True, verbose=False)
        out = out[0] if isinstance(out, tuple) else out
        hyp = out[0][0] if isinstance(out[0], list) else out[0]
        text = " ".join(getattr(hyp, "text", hyp).split())
        return {"text": text, "language": ("th" if THAI.search(text) else "en") if text else None}


# --------------------------------------------------------------------------- text to speech

class LmCodecTts:
    """A language model that writes audio codes, run by vLLM, plus the codec that turns codes into sound, run here.
    Codes are decoded in windows while the model is still writing, so playback can start early."""
    gpu = True
    window, context, ahead = 25, 25, 5            # codes per step, repeated before it, held back after it
    speech_code = re.compile(r"speech_(\d+)")
    sampling: dict = {}

    def __init__(self, lm_url):
        import httpx
        self.lm_url = lm_url
        self.http = httpx.AsyncClient(timeout=120)
        self.load()

    async def codes(self, prompt, temperature):
        body = {"model": "lm", "prompt": prompt, "stream": True, "add_special_tokens": False, "skip_special_tokens": False,
                "spaces_between_special_tokens": False, **self.sampling}
        if temperature:
            body["temperature"] = temperature
        text = ""
        async with self.http.stream("POST", f"{self.lm_url}/v1/completions", json=body) as r:
            if r.status_code != 200:
                raise RuntimeError(f"language model: {r.status_code} {(await r.aread())[:300]!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                choices = json.loads(line[6:]).get("choices")
                text += choices[0]["text"] if choices else ""
                done = 0
                for m in self.speech_code.finditer(text):
                    if m.end() < len(text):       # a number at the very end may still be growing
                        yield int(m.group(1))
                        done = m.end()
                text = text[done:]
        for m in self.speech_code.finditer(text):
            yield int(m.group(1))

    async def speech(self, text, voice, language, temperature):
        codes, sent = [], 0
        hop = None

        async def render(upto):
            nonlocal sent, hop
            a, b = max(0, sent - self.context), min(len(codes), upto + self.ahead)
            x = await asyncio.to_thread(self.decode, codes[a:b])
            hop = hop or round(len(x) / (b - a))
            out, sent = x[(sent - a) * hop:(upto - a) * hop], upto
            return out

        async for c in self.codes(self.prompt(text, voice, language), temperature):
            codes.append(c)
            if len(codes) >= sent + self.window + self.ahead:
                yield await render(sent + self.window)
        if len(codes) > sent:
            yield await render(len(codes))


class Audar(LmCodecTts):
    """audarai/Audar-TTS-V1-{Flash,Turbo}: zero-shot cloning from a reference clip (NeuCodec codes) and its text."""
    sampling = {"temperature": 0.7, "top_k": 40, "top_p": 0.9, "repetition_penalty": 1.1, "min_tokens": 25, "max_tokens": 1500,
                "stop": ["<|TARGET_CODES_END|>"]}

    def load(self):
        import torch
        from neucodec import NeuCodec
        self.torch = torch
        self.codec = NeuCodec.from_pretrained("neuphonic/neucodec").eval().to("cuda")
        self.refs = {}
        for wav in sorted(VOICES.glob("audar/*.wav")) + [VOICES / "ar.wav"]:
            self.refs[wav.stem] = (wav.with_suffix(".txt").read_text().strip(), self.encode(wav))
        del self.codec.semantic_model             # only needed to read the reference clips
        torch.cuda.empty_cache()

    def encode(self, wav):
        import librosa
        x, _ = librosa.load(wav, sr=16000, mono=True)
        with self.torch.no_grad():
            return self.codec.encode_code(self.torch.from_numpy(x)[None, None, :]).squeeze().tolist()

    def prompt(self, text, voice, language):
        ref_text, codes = self.refs.get(voice) or self.refs["ar"]
        return ("user: Convert the text to speech:"
                f"<|REF_TEXT_START|>{ref_text}<|REF_TEXT_END|><|REF_SPEECH_START|>{''.join(f'<|speech_{c}|>' for c in codes)}<|REF_SPEECH_END|>"
                f"<|TARGET_TEXT_START|>{text}<|TARGET_TEXT_END|>\nassistant:<|TARGET_CODES_START|>")

    def decode(self, codes):
        with self.torch.no_grad():
            return self.codec.decode_code(self.torch.tensor(codes)[None, None, :].to("cuda")).float().cpu().numpy()[0, 0]


class MalaysianTts(LmCodecTts):
    """mesolitica/Malaysian-TTS-1.7B-v1 with the DistilCodec decoder. Built-in speakers; numbers must be written as words."""
    sampling = {"temperature": 0.7, "repetition_penalty": 1.1, "max_tokens": 1500, "stop": ["<|im_end|>", "<|endoftext|>"]}

    def load(self):
        from distilcodec import DistilCodec
        d = snapshot("IDEA-Emdoor/DistilCodec-v1.0")
        self.codec = DistilCodec.from_pretrained(config_path=f"{d}/model_config.json", model_path=f"{d}/g_00204000",
                                                 use_generator=True, is_debug=False).eval()

    def prompt(self, text, voice, language):
        return f"<|im_start|>{voice or 'idayu'}: {text}<|speech_start|>"

    def decode(self, codes):
        return self.codec.decode_from_codes(codes, minus_token_offset=False)[0, 0].float().cpu().numpy()


class EmiratiQwen:
    """vadimbelsky/qwen3.5-TTS-Emirati through the qwen-tts package: one speaker, a whole sentence at a time."""
    gpu = True

    def __init__(self):
        import torch
        from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
        self.model = Qwen3TTSModel.from_pretrained(str(snapshot("vadimbelsky/qwen3.5-TTS-Emirati")), dtype=torch.bfloat16,
                                                   device_map="cuda:0", attn_implementation="sdpa")
        self.lock = asyncio.Lock()

    async def speech(self, text, voice, language, temperature):
        def run():
            wavs, rate = self.model.generate_custom_voice(text=[text], speaker="emirati_speaker", language="english" if language == "en" else "arabic",
                                                          max_new_tokens=1024, temperature=temperature or 0.9)
            assert rate == 24000, rate
            return np.asarray(wavs[0], np.float32)
        async with self.lock:
            yield await asyncio.to_thread(run)


# key: (class, vLLM language model to start next to it: (repo, subfolder) or None)
ENGINES = {
    "tiny": (TinyMalaysian, None),
    "paxa": (Paxa, None),
    "nemotron": (TyphoonNemotron, None),
    "audarflash": (Audar, ("audarai/Audar-TTS-V1-Flash", "transformers")),
    "audarturbo": (Audar, ("local:audar-tts-v1-turbo", "")),
    "malaytts": (MalaysianTts, ("mesolitica/Malaysian-TTS-1.7B-v1", "")),
    "emirati": (EmiratiQwen, None),
}
