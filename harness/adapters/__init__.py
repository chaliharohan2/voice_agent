"""Adapter registry: name -> factory. Import lazily so each family's dependencies load only when used."""
from __future__ import annotations

import importlib

REGISTRY = {
    # Whisper family (one load serves many variants)
    "whisper-turbo": ("adapters.whisper", "WhisperAdapter", {"model_id": "openai/whisper-large-v3-turbo", "prefix": "whisper-turbo"}),
    "whisper-v3": ("adapters.whisper", "WhisperAdapter", {"model_id": "openai/whisper-large-v3", "prefix": "whisper-v3"}),
    "tara": ("adapters.whisper", "TaraAdapter", {}),
    # Dedicated Indic ASR
    "indic-transcribe-core": ("adapters.indic_transcribe", "IndicTranscribeAdapter", {"flavour": "core"}),
    "indic-transcribe-flex": ("adapters.indic_transcribe", "IndicTranscribeAdapter", {"flavour": "flex"}),
    "hima-asr": ("adapters.hima", "HimaAdapter", {}),
    "sravaani": ("adapters.sravaani", "SraVaaniAdapter", {}),
    "indic-conformer": ("adapters.indic_conformer", "IndicConformerAdapter", {}),
    # Omnilingual ASR LLM v2 (run with qa_voice_agent/zero_shot_asr_eval/venv_omni/bin/python)
    "omniasr-1b": ("adapters.omniasr", "OmniASRAdapter", {"size": "1b"}),
    "omniasr-7b": ("adapters.omniasr", "OmniASRAdapter", {"size": "7b"}),
    "nemotron-fp8": ("adapters.nemotron", "NemotronAdapter", {}),
    # Hindi-only references (run with .venv_qwenasr/bin/python and --langs hi)
    "srota": ("adapters.qwen_asr", "QwenASRAdapter", {"key": "srota"}),
    "qwen3-asr-1.7b": ("adapters.qwen_asr", "QwenASRAdapter", {"key": "qwen3-asr-1.7b"}),
    # Audio LLMs (vLLM server)
    "gemma-4-E2B": ("adapters.gemma_vllm", "GemmaVLLMAdapter", {"key": "e2b"}),
    "gemma-4-E4B": ("adapters.gemma_vllm", "GemmaVLLMAdapter", {"key": "e4b"}),
    "gemma-4-12B-w4": ("adapters.gemma_vllm", "GemmaVLLMAdapter", {"key": "g12_w4"}),
    "gemma-4-12B-fp8": ("adapters.gemma_vllm", "GemmaVLLMAdapter", {"key": "g12_fp8"}),
    "gemma-3n-E4B": ("adapters.gemma_vllm", "GemmaVLLMAdapter", {"key": "g3n"}),
}


def make(name: str, **kw):
    mod, cls, defaults = REGISTRY[name]
    m = importlib.import_module(mod)
    return getattr(m, cls)(**{**defaults, **kw})
