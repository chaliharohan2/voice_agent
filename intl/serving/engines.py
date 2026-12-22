"""Models that vLLM cannot run on its own, one class each, loaded inside a Ray Serve deployment (server.py).

Speech to text:  transcribe(x: float32 mono 16 kHz, language) -> {"text", "language"}
Text to speech:  speech(text, voice, language, temperature) -> async generator of float32 mono chunks at 24 kHz
"""
import asyncio
import heapq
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


# South Africa. Models already on this machine from the Oct 2026 survey are used where they are (another project, read-only).
SURVEY = Path(__import__("os").environ.get("SURVEY_MODELS") or Path(__file__).resolve().parents[3] / "qa_voice_agent/zero_shot_asr_eval/hf_models")


class OmniLlm:
    """Meta Omnilingual ASR LLM-7B v2, in the Transformers format it was converted to for the survey. language: its own code
    (zul_Latn ...), or None for its language-agnostic mode."""
    gpu = True

    def __init__(self):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        path = SURVEY / "omniasr-llm-7b-v2-hf"
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForMultimodalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()

    def transcribe(self, x, language=None):
        import torch
        inp = self.proc.apply_transcription_request(audio=[x], language=[language or None], return_tensors="pt").to("cuda", dtype=self.model.dtype)
        n = inp["input_ids"].shape[1]
        budget = min(600, 24 + int(10 * len(x) / 16000))           # as in the survey: about 10 tokens a second
        with torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=budget, do_sample=False)
        return {"text": " ".join(self.proc.batch_decode(out[:, n:], skip_special_tokens=True)[0].split()), "language": language}


class Simba:
    """UBC-NLP Simba-S (SeamlessM4T v2) and Simba-M (MMS-1b-all with its multilingual_african adapter), through the Transformers
    pipeline exactly as their cards show. Neither takes a language."""
    gpu = True
    repo = ""

    def __init__(self):
        import torch
        from transformers import pipeline
        self.asr = pipeline("automatic-speech-recognition", model=str(snapshot(self.repo)), device="cuda", dtype=torch.float16)
        if self.repo.endswith("-M"):
            self.asr.model.load_adapter("multilingual_african")

    def transcribe(self, x, language=None):
        return {"text": " ".join(self.asr({"array": x, "sampling_rate": 16000})["text"].split()), "language": None}


class SimbaS(Simba):
    repo = "UBC-NLP/Simba-S"


class SimbaM(Simba):
    repo = "UBC-NLP/Simba-M"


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




class SingleVoices:
    """Small VITS models with one fixed voice and one language each, loaded together and counted as one voice model
    (user decision, 17 Dec 2026). SPEAKERS says which model speaks which language; the page shows it."""
    gpu = True
    SPEAKERS = {"st": "UBC-NLP/Simba-TTS-sot", "tn": "UBC-NLP/Simba-TTS-tsn", "xh": "UBC-NLP/Simba-TTS-xho", "af": "UBC-NLP/Simba-TTS-afr",
                "ts": "facebook/mms-tts-tso", "en": "facebook/mms-tts-eng"}

    def __init__(self):
        from transformers import AutoTokenizer, VitsModel
        self.models = {lang: (VitsModel.from_pretrained(snapshot(repo)).to("cuda").eval(), AutoTokenizer.from_pretrained(snapshot(repo)))
                       for lang, repo in self.SPEAKERS.items()}
        self.lock = asyncio.Lock()

    async def speech(self, text, voice, language, temperature):
        import soxr
        import torch
        if language not in self.models:
            raise ValueError(f"no single-language voice for {language!r}")
        model, tok = self.models[language]

        def run():
            inputs = tok(text, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                wav = model(**inputs).waveform[0].float().cpu().numpy()
            return soxr.resample(wav, model.config.sampling_rate, 24000).astype(np.float32)
        async with self.lock:
            yield await asyncio.to_thread(run)


class SoonestFirst:
    """One job at a time; of those waiting, the one whose audio is needed soonest goes first (arrival + the seconds of audio
    the caller still has to hear, which the agent sends as `priority`). A reply's first sentence has nothing ahead of it
    and goes before other calls' later sentences (22 Dec 2026: at 20 calls on the RTX it waited behind them)."""

    def __init__(self):
        self.busy = False
        self.waiting = []          # heap of (deadline, arrival number, future)
        self.arrivals = 0

    async def run(self, slack_s, job):
        loop = asyncio.get_running_loop()
        if self.busy or self.waiting:
            ready = loop.create_future()
            self.arrivals += 1
            heapq.heappush(self.waiting, (loop.time() + max(0.0, slack_s), self.arrivals, ready))
            try:
                await ready
            except asyncio.CancelledError:
                if ready.done() and not ready.cancelled():
                    self._next()       # it was our turn: pass it on
                raise
        self.busy = True
        try:
            return await job()
        finally:
            self._next()

    def _next(self):
        while self.waiting:
            _, _, ready = heapq.heappop(self.waiting)
            if not ready.done():
                ready.set_result(None)
                return                  # busy stays True: handed over
        self.busy = False


class Sema:
    """travis-moore/sema-tts-afro (F5-TTS v1 Base, fine-tuned for African languages): sema_infer.Sema, a short reference of the
    synthetic voice (intl/voices/za_short) and 16 steps. One sentence at a time per copy, the most urgent first (SoonestFirst);
    SERVE_REPLICAS copies serve calls in parallel. The language comes from the text alone; the reference picks the accent."""
    gpu = True
    prioritised = True

    def __init__(self):
        from sema_infer import Sema as Engine
        self.sema = Engine()
        self.queue = SoonestFirst()

    async def speech(self, text, voice, language, temperature, priority=0.0):
        yield await self.queue.run(priority, lambda: asyncio.to_thread(self.sema, language, text))


# key: (class, vLLM language model to start next to it: (repo, subfolder) or None)
ENGINES = {
    "tiny": (TinyMalaysian, None),
    "paxa": (Paxa, None),
    "nemotron": (TyphoonNemotron, None),
    "audarflash": (Audar, ("audarai/Audar-TTS-V1-Flash", "transformers")),
    "audarturbo": (Audar, ("local:audar-tts-v1-turbo", "")),
    "malaytts": (MalaysianTts, ("mesolitica/Malaysian-TTS-1.7B-v1", "")),
    "emirati": (EmiratiQwen, None),
    "omnillm": (OmniLlm, None),
    "simbas": (SimbaS, None),
    "simbam": (SimbaM, None),
    "vits": (SingleVoices, None),
    "sema": (Sema, None),
}
