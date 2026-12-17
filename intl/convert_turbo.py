"""Audar Turbo is published only as GGUF files. Turn the 8-bit one into ordinary bf16 weights so vLLM can serve it like Flash.
Run with intl/envs/qtts: its older transformers unpacks GGUF weights fully, newer versions keep them packed. Output: models_local/audar-tts-v1-turbo"""
import sys
from pathlib import Path
import torch
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(Path(__file__).parent / "serving"))
from engines import snapshot
src, out = snapshot("audarai/Audar-TTS-V1-Turbo"), Path(__file__).resolve().parents[1] / "models_local/audar-tts-v1-turbo"
f = "Audar-TTS-V1-Turbo-Q8_0.gguf"
tok = AutoTokenizer.from_pretrained(src, gguf_file=f)
# The GGUF conversion keeps the sound-code tokens as plain vocabulary, so text such as <|speech_12|> would be split up.
# Mark everything after Qwen's own vocabulary as special tokens again; they keep their ids.
extra = tok.convert_ids_to_tokens(list(range(151643, len(tok))))
tok.add_tokens([AddedToken(t, special=True, normalized=False) for t in extra])
if not (out / "model.safetensors").exists():
    model = AutoModelForCausalLM.from_pretrained(src, gguf_file=f, torch_dtype=torch.bfloat16)
    model.save_pretrained(out)
tok.save_pretrained(out)
tok = AutoTokenizer.from_pretrained(out)
probe = "user: Convert the text to speech:<|REF_TEXT_START|>هلا والله refund<|REF_TEXT_END|><|REF_SPEECH_START|><|speech_12|><|speech_65000|><|REF_SPEECH_END|>\nassistant:<|TARGET_CODES_START|>"
ids = tok.encode(probe, add_special_tokens=False)
print(len(tok), len(ids), tok.convert_ids_to_tokens(ids)[-7:], tok.decode(ids) == probe)
