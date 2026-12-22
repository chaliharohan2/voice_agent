"""The text-to-speech models of every country. Only one is loaded at a time (user decision, 16 Dec 2026): loading one
unloads the other first.

    python -m agent.tts_models load parler | unload | status

api "agent": our own servers: {"input", "voice", "language", "temperature", "sample_rate"} -> raw PCM at that rate.
api "omni":  vLLM-Omni: the reference clip is sent with every request, and the sound comes back at the model's own rate.
"""
from __future__ import annotations

import base64
import functools
import sys

from . import servers
from .servers import FRONTEND, PARLER_VENV, PROJECT, omni_cmd, ray_cmd

VOICE_DIR = PROJECT / "intl/voices"
CLONED = {"name": "designed", "label": "Female (synthetic)", "default": True}
INTL = ["th", "my", "gulf"]
_ZA_LANG = {"st": "Sesotho", "tn": "Setswana", "xh": "isiXhosa", "af": "Afrikaans", "ts": "Xitsonga", "en": "English"}
ZA_NAMES = {"st": "Simba-TTS-sot", "tn": "Simba-TTS-tsn", "xh": "Simba-TTS-xho", "af": "Simba-TTS-afr", "ts": "MMS-TTS-tso", "en": "MMS-TTS-eng"}


def za(*codes: str) -> list[str]:
    return [f"za-{c}" for c in codes]
NC = "Weights are for non-commercial use: evaluation only."

MODELS = {
    "parler": {
        "label": "Indic Parler-TTS", "port": 8093, "need_gb": 7, "countries": ["in"], "engine": "own PyTorch server", "api": "agent",
        "mark": "tts_server", "log": "tts", "env": {"HF_HUB_OFFLINE": "1"}, "cwd": FRONTEND, "temperature": 1.0, "description": True,
        "cmd": [str(PARLER_VENV / "bin/python"), "-m", "tts_server", "--host", "127.0.0.1", "--port", "8093"],
    },
    "voxcpm2": {
        "label": "VoxCPM2", "port": 8061, "need_gb": 16, "countries": INTL, "engine": "vLLM-Omni", "api": "omni", "mark": "intl-voxcpm2",
        "cmd": omni_cmd("openbmb/VoxCPM2", 8061, "intl-voxcpm2", "--deploy-config", str(PROJECT / "intl/deploy/voxcpm2.yaml")), "voices": [CLONED],
    },
    "omnivoice": {
        "label": "OmniVoice", "port": 8062, "need_gb": 10, "countries": INTL, "engine": "vLLM-Omni", "api": "omni", "mark": "intl-omnivoice",
        "cmd": omni_cmd("k2-fsa/OmniVoice", 8062, "intl-omnivoice"), "voices": [CLONED], "eval_only": True, "note": NC + " Very short sentences often need several tries.",
        "speaks": ["th", "ms", "ar", "en", "zu", "xh", "tn", "af"], "countries_extra": za("zu", "xh", "tn", "af", "en"),
    },
    # South Africa
    "sema": {
        "label": "Sema Afro TTS", "port": 8068, "need_gb": 8, "countries": za("zu", "xh", "af", "en"), "engine": "Ray Serve (f5-tts)", "api": "agent",
        "mark": "sema", "cmd": ray_cmd("sema", "f5", 8068), "temperature": None, "speaks": ["zu", "xh", "af", "en"], "voices": [CLONED],
        "note": "F5-TTS fine-tune. Clones a synthetic voice (intl/voices/za). Weak in Afrikaans, per its card.",
    },
    "vits": {
        "label": "Single-language voices", "port": 8069, "need_gb": 3, "countries": za("st", "tn", "xh", "af", "ts", "en"), "engine": "Ray Serve (Transformers VITS)",
        "api": "agent", "mark": "vits", "cmd": ray_cmd("vits", "ray", 8069), "temperature": None, "speaks": list(ZA_NAMES), "speakers": ZA_NAMES,
        "voices": [{"name": "fixed", "label": "Each model's own voice", "default": True}], "eval_only": True,
        "note": "One model per language: " + ", ".join(f"{_ZA_LANG[lang]} by {n}" for lang, n in ZA_NAMES.items()) +
                ". MMS-TTS is non-commercial; Simba-TTS is built on it (licence unclear): evaluation only.",
    },
    "malaytts": {
        "label": "Malaysian-TTS 1.7B", "port": 8064, "need_gb": 17, "countries": ["my"], "engine": "vLLM + Ray Serve (DistilCodec)", "api": "agent",
        "mark": "malaytts", "cmd": ray_cmd("malaytts", "ray", 8064), "temperature": 0.7, "eval_only": True, "note": NC + " Slow: expect long gaps in a call.",
        "voices": [{"name": "idayu", "label": "Idayu (female, built in)", "default": True}],
    },
    "audarflash": {
        "label": "Audar TTS V1 Flash", "port": 8065, "need_gb": 20, "countries": ["gulf"], "engine": "vLLM + Ray Serve (NeuCodec)", "api": "agent",
        "mark": "audarflash", "cmd": ray_cmd("audarflash", "ray", 8065), "temperature": 0.7,
        "voices": [{"name": "ar", "label": "Female, Gulf (synthetic)", "default": True}, {"name": "audar_female_1", "label": "Female 1 (Audar's sample)"}],
    },
    "audarturbo": {
        "label": "Audar TTS V1 Turbo", "port": 8066, "need_gb": 18, "countries": ["gulf"], "engine": "vLLM + Ray Serve (NeuCodec)", "api": "agent",
        "mark": "audarturbo", "cmd": ray_cmd("audarturbo", "ray", 8066), "temperature": 0.7,
        "note": "Experimental. Community licence: companies under 50 people and $2M revenue.",
        "voices": [{"name": "ar", "label": "Female, Gulf (synthetic)", "default": True}, {"name": "audar_female_1", "label": "Female 1 (Audar's sample)"}],
    },
    "emirati": {
        "label": "Emirati TTS (Qwen3-TTS)", "port": 8067, "need_gb": 10, "countries": ["gulf"], "engine": "Ray Serve (qwen-tts)", "api": "agent",
        "mark": "emirati", "cmd": ray_cmd("emirati", "qtts", 8067), "temperature": 0.5, "note": "Experimental. Often unclear on new sentences.",
        "voices": [{"name": "emirati_speaker", "label": "Emirati speaker (built in)", "default": True}],
    },
}
MODELS["omnivoice"]["countries"] = MODELS["omnivoice"]["countries"] + MODELS["omnivoice"].pop("countries_extra")
servers.REGISTRIES["tts"] = MODELS


def url(key: str) -> str:
    return servers.url(MODELS[key])


def status(key: str) -> str:
    return servers.status(key, MODELS[key])


def current() -> str | None:
    """The one that is running (loading or ready), if any. Cheap: no request to the server."""
    return next((k for k, s in MODELS.items() if servers.pid(k, s)), None)


def load(key: str) -> str | None:
    """Start one, after stopping any other. Returns None, or the reason it was not started."""
    for other in MODELS:
        if other != key and (servers.pid(other, MODELS[other]) or status(other) == "failed"):
            unload(other)
    return servers.load(key, MODELS[key])


def unload(key: str) -> None:
    servers.unload(key, MODELS[key])


def snapshot() -> dict:
    s = servers.snapshot(MODELS)
    for m in s["models"]:
        spec = MODELS[m["key"]]
        m.update(voices=spec.get("voices"), temperature=spec.get("temperature"), description=bool(spec.get("description")),
                 speaks=spec.get("speaks"), speakers=spec.get("speakers"))
    return s


@functools.lru_cache
def _reference(lang: str, group: str | None = None) -> dict:
    wav = (VOICE_DIR / group if group else VOICE_DIR) / f"{lang}.wav"     # South Africa: intl/voices/za
    return {"ref_audio": "data:audio/wav;base64," + base64.b64encode(wav.read_bytes()).decode(), "ref_text": wav.with_suffix(".txt").read_text().strip()}


def request(key: str, text: str, voice: str, language: str, home: str, temperature: float, rate: int, group: str | None = None) -> dict:
    """The JSON body for one sentence. home: the country's own language; its voice also speaks the English replies."""
    if MODELS[key]["api"] == "omni":
        return {"model": MODELS[key]["mark"], "input": text, "response_format": "pcm", "stream_format": "audio", "task_type": "Base", **_reference(home, group)}
    return {"input": text, "voice": voice, "language": language, "sample_rate": rate, "temperature": temperature}


if __name__ == "__main__":
    from . import stt_models  # noqa: F401  (its loading models count in the memory check)
    action, keys = sys.argv[1], sys.argv[2:]
    if action == "load":
        print(keys[0], load(keys[0]) or "starting")
    elif action == "unload":
        for k in keys or list(MODELS):
            if servers.pid(k, MODELS[k]) or (servers.RUN / f"{k}.pid").exists():
                unload(k)
                print(k, "stopped")
    if action == "status":
        servers.print_status(MODELS)
