"""Gemma audio LLMs as STT (plan §3.3) served by vLLM 0.32 (voice_agent_theobroma venv, used read-only).

Text-first message order, temperature 0, max_tokens 128, thinking off, 30 s max clip (all eval clips are <=30 s).
Variants = prompts P-A (plain), P-B (mixed-script), P-C (native-script), exactly as worded in the plan.
The adapter starts its own vLLM server in load() and stops it in close(); server pids are exposed for memory sampling.
"""
from __future__ import annotations

import base64
import re
import os
import subprocess
import time

import httpx
import soundfile as sf

from .base import STTAdapter, clean_llm_output

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CTL = os.path.join(ROOT, "harness", "vllm_ctl.sh")

COMMON = ["--max-model-len", "4096", "--max-num-seqs", "16", "--limit-mm-per-prompt", '{"audio": 1, "image": 0, "video": 0}',
          "--gpu-memory-utilization", "0.25"]
MODELS = {
    # key: (repo, port, extra vLLM args, license)
    "e2b": ("google/gemma-4-E2B-it", 8021, ["--dtype", "bfloat16", "--kv-cache-memory-bytes", "4G"], "Apache-2.0"),
    "e4b": ("google/gemma-4-E4B-it", 8022, ["--dtype", "bfloat16", "--kv-cache-memory-bytes", "4G"], "Apache-2.0"),
    "g12_w4": ("google/gemma-4-12B-it-qat-w4a16-ct", 8023, ["--kv-cache-memory-bytes", "4G"], "Apache-2.0"),
    "g12_fp8": ("google/gemma-4-12B-it", 8024, ["--quantization", "fp8", "--kv-cache-memory-bytes", "4G"], "Apache-2.0"),
    "g3n": ("google/gemma-3n-E4B-it", 8025, ["--dtype", "bfloat16", "--kv-cache-memory-bytes", "4G"], "Gemma Terms of Use"),
}

LANGS_TXT = "Hindi, Kannada, Telugu, Malayalam, Tamil or Bengali"
PROMPTS = {
    "P-A": "Transcribe the following speech segment in its original language. Output only the transcript.",
    "P-B": ("Transcribe the following speech exactly as spoken. The speaker may mix English with Hindi, Kannada, Telugu, "
            "Malayalam, Tamil or Bengali, even within one sentence. Write Indian-language words in their native script and "
            "English words in English (Latin script). Do not translate. Output only the transcript. If there is no speech, "
            "output nothing."),
    "P-C": ("Transcribe the following speech exactly as spoken. The speaker may mix English with Hindi, Kannada, Telugu, "
            "Malayalam, Tamil or Bengali, even within one sentence. Write Indian-language words in their native script and "
            "write English words in the native script of the main language. Do not translate. Output only the transcript. "
            "If there is no speech, output nothing."),
}



_CHANNEL = re.compile(r"<\|channel>.*?(<channel\|>|$)", re.S)
_SPECIAL = re.compile(r"<\|[a-z_]+>|<[a-z_]+\|>|<(start|end)_of_turn>|<eos>|<bos>")


def strip_gemma_specials(text: str) -> str:
    """Drop thought-channel blocks (closed, or cut off by max_tokens) and any other special-token text."""
    return _SPECIAL.sub("", _CHANNEL.sub("", text))

class GemmaVLLMAdapter(STTAdapter):
    backend = "vllm-0.32.0"

    def __init__(self, key, keep_server=False):
        self.key = key
        self.model_id, self.port, self.extra_args, self.license_note = MODELS[key]
        self.served = f"stteval-gemma-{key}"
        self.keep_server = keep_server
        self.set_variant("P-A")

    def variants(self):
        return ["P-A", "P-B", "P-C"]

    def set_variant(self, v):
        self.variant = v
        self.name = f"{self.model_id.split('/')[-1]}-{'fp8-' if self.key == 'g12_fp8' else ''}{v}"

    def server_pids(self):
        out = subprocess.run(["pgrep", "-f", f"[v]llm serve .*--served-model-name {self.served}( |$)"], capture_output=True, text=True).stdout
        return [int(p) for p in out.split()]

    def load(self):
        from huggingface_hub import HfApi, snapshot_download
        self.revision = HfApi().model_info(self.model_id).sha
        path = snapshot_download(self.model_id, revision=self.revision)
        env = {**os.environ, "HF_HUB_OFFLINE": "1"}
        if self.key == "g3n":
            # Gemma 3n's vision tower imports timm, which the borrowed (read-only) theobroma venv lacks:
            # add it from an overlay dir instead of installing into that venv.
            env["PYTHONPATH"] = os.path.join(ROOT, "models_local", "pyoverlay_timm") + os.pathsep + env.get("PYTHONPATH", "")
        cmd = [CTL, "up", f"gemma-{self.key}", str(self.port), path, *COMMON, *self.extra_args]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-2000:], flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"vLLM failed for {self.model_id}")
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{self.port}/v1", timeout=60)
        self.meta = {"vllm_args": COMMON + self.extra_args, "prompt_order": "text-first", "temperature": 0, "max_tokens": 128}

    def close(self):
        if not self.keep_server:
            subprocess.run([CTL, "down", f"gemma-{self.key}"])

    def transcribe(self, wav_path, lang_hint=None):
        with open(wav_path, "rb") as f:
            raw_wav = f.read()
        b64 = base64.b64encode(raw_wav).decode()
        limit = self.cap(sf.info(wav_path).duration) if self.cap else 128
        body = {
            "model": self.served,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": PROMPTS[self.variant]},
                {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
            ]}],
            "temperature": 0.0, "max_tokens": limit,
            "chat_template_kwargs": {"enable_thinking": False},
            # Gemma 4 can emit an empty thought channel even with thinking off; keep special tokens so it can be cut exactly.
            "skip_special_tokens": False,
        }
        for attempt in range(3):
            try:
                r = self.client.post("/chat/completions", json=body)
                r.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == 2:
                    raise
                time.sleep(2)
        j = r.json()
        raw = strip_gemma_specials(j["choices"][0]["message"]["content"] or "")
        return {"text": clean_llm_output(raw).replace("\n", " ").strip(), "lang": None,
                "extra": {"raw": raw if raw.strip() != clean_llm_output(raw) else None,
                          "finish": j["choices"][0].get("finish_reason"), "out_tokens": j.get("usage", {}).get("completion_tokens")}}
