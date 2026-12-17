"""The speech-to-text models of every country: registry, start, stop and status (the work is done in servers.py).

    python -m agent.stt_models load flex hima w0 | unload e4b | status

need_gb: measured peak while loading or running, rounded up (E4B peaks at 34 GB while loading, then settles at 21).
engine: what the model runs on; shown on the page and in the report.
auto_language: sent as `language` when the caller language is on Auto-detect (Cohere cannot detect it and must be told).
answers: the response format to ask for; vLLM only has verbose_json for Whisper.
reports_language: False if the answer does not say which language was heard.
"""
from __future__ import annotations

import re
import sys

from . import servers
from .servers import FRONTEND, PROJECT, available_gb, ray_cmd, vllm_cmd  # noqa: F401

sys.path.append(str(PROJECT / "harness"))
import loop_guard  # noqa: E402  (the same guard as in stt_servers/server.py)

OWN = "own PyTorch server"
_TIME_MARK = re.compile(r"<\|[\d.]+\|>")                # Malaysian Whisper writes <|5.30|> into its text
_ENDLESS_NUMBER = re.compile(r"([.,]\d{1,3})\1{3,}[\d.,]*")      # 3,000,000,000,000,... and 119.1.1.1.1...


def clean(key: str, text: str) -> str:
    """Time marks and endless repeats out of a transcript. The Indian servers run the loop guard themselves."""
    if MODELS[key]["countries"] == ["in"]:
        return text
    return loop_guard.collapse(" ".join(_ENDLESS_NUMBER.sub("", _TIME_MARK.sub(" ", text)).split()))


def _india(key: str, label: str, port: int, need_gb: int, engine: str = OWN, **more) -> dict:
    return {"label": label, "port": port, "need_gb": need_gb, "countries": ["in"], "engine": engine, "mark": key, "log": f"stt_{key}",
            "cmd": [str(PROJECT / ".venv/bin/python"), str(FRONTEND / "stt_servers/server.py"), key, "--port", str(port)], **more}


def _vllm(label: str, model: str, port: int, need_gb: int, countries: list[str], *extra: str, name: str, **more) -> dict:
    return {"label": label, "port": port, "need_gb": need_gb, "countries": countries, "engine": "vLLM", "mark": name, "api_model": name,
            "cmd": vllm_cmd(model, port, *extra, name=name), "answers": "json", "reports_language": False, **more}


def _ray(key: str, label: str, env: str, port: int, need_gb: int, countries: list[str], engine: str, **more) -> dict:
    return {"label": label, "port": port, "need_gb": need_gb, "countries": countries, "engine": engine, "mark": key, "cmd": ray_cmd(key, env, port), **more}


MODELS = {
    "flex": _india("flex", "Indic-Transcribe Flex (mixed)", 8031, 11),
    "hima": _india("hima", "Hima ASR (mixed)", 8032, 8),
    "e4b": _india("e4b", "Gemma 4 E4B (P-B)", 8033, 35, engine="vLLM"),
    "w0": _india("w0", "Whisper turbo (auto-detect)", 8034, 7),
    # The Step 4 production server (serving/, Ray Serve, batched). Started and stopped on its own (serving/ctl.sh), never here.
    "serve": {"label": "Hima ASR, production server (Step 4)", "port": 8040, "need_gb": 0, "external": True, "api_model": "hima",
              "countries": ["in"], "engine": "Ray Serve", "mark": "serve"},

    # Thailand
    "nemotron": _ray("nemotron", "Typhoon Nemotron 0.6B", "nemo", 8057, 10, ["th"], "Ray Serve (NeMo)"),
    "typhoonqwen": _vllm("Typhoon Qwen-ASR 1.7B", "typhoon-ai/typhoon-asr-qwen-1.7b-ctx", 8052, 11, ["th"], "--max-model-len", "4096",
                         name="intl-typhoonqwen", prompt="Thai"),
    "paxa": _ray("paxa", "Paxa PoopeyASR 50M", "ray", 8056, 3, ["th"], "Ray Serve (PyTorch, CPU)",
                 note="Experimental. Writes no digits or punctuation."),
    # Malaysia
    "tiny": _ray("tiny", "Tiny Malaysian STT 42M", "ray", 8055, 2, ["my"], "Ray Serve (sherpa-onnx, CPU)", reports_language=False),
    "malaywhisper": _vllm("Malaysian Whisper turbo v3", "mesolitica/Malaysian-whisper-large-v3-turbo-v3", 8053, 7, ["my"], name="intl-malaywhisper",
                          note="The publisher states no licence."),
    # Gulf
    "coherear": _vllm("Cohere Transcribe Arabic", "CohereLabs/cohere-transcribe-arabic-07-2026", 8054, 11, ["gulf"], "--trust-remote-code",
                      name="intl-coherear", auto_language="ar"),
    # More than one country
    "qwenasr": _vllm("Qwen3-ASR 1.7B", "Qwen/Qwen3-ASR-1.7B", 8051, 11, ["th", "my", "gulf"], "--max-model-len", "4096", name="intl-qwenasr"),
}
servers.REGISTRIES["stt"] = MODELS


def url(key: str) -> str:
    return servers.url(MODELS[key])


def status(key: str) -> str:
    return servers.status(key, MODELS[key])


def load(key: str) -> str | None:
    return servers.load(key, MODELS[key])


def unload(key: str) -> None:
    servers.unload(key, MODELS[key])


def snapshot() -> dict:
    return servers.snapshot(MODELS)


if __name__ == "__main__":
    from . import tts_models  # noqa: F401  (its loading models count in the memory check)
    action, keys = sys.argv[1], sys.argv[2:]
    if action == "unload" and not keys:       # load needs names: an empty list must never mean "load everything"
        keys = [k for k in MODELS if servers.pid(k, MODELS[k]) or (servers.RUN / f"{k}.pid").exists()]
    for k in keys:
        if action == "load":
            print(k, load(k) or "starting")
        elif action == "unload":
            unload(k)
            print(k, "stopped")
    if action == "status":
        servers.print_status(MODELS)
