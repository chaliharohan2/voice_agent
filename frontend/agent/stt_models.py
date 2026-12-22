"""The speech-to-text models of every country: registry, start, stop and status (the work is done in servers.py).

    python -m agent.stt_models load flex hima w0 | unload e4b | status

need_gb: measured peak while loading or running, rounded up (E4B peaks at 34 GB while loading, then settles at 21).
engine: what the model runs on; shown on the page and in the report.
auto_language: sent as `language` when the caller language is on Auto-detect (Cohere cannot detect it and must be told).
answers: the response format to ask for; vLLM only has verbose_json for Whisper.
reports_language: False if the answer does not say which language was heard.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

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


def za(*codes: str) -> list[str]:
    return [f"za-{c}" for c in codes]


PHASE6 = Path(os.environ.get("PHASE6_MODEL") or servers.NYALA / "whisper_inference_bundle/whisper_finetuning/output/whisper-large-v3-turbo_new_token_multilingual_phase6_july/final_model")
# Models already on this machine from the Oct 2026 survey (another project, used read-only); set SURVEY_MODELS to move them.
SURVEY = Path(os.environ.get("SURVEY_MODELS") or servers.NYALA / "qa_voice_agent/zero_shot_asr_eval/hf_models")
SUNFLOWER = next((SURVEY / "models--Sunbird--SunflowerASR-51-african-languages/snapshots").glob("*"), SURVEY / "SunflowerASR-51")


def _whisper(label: str, model: str, port: int, need_gb: int, countries: list[str], language_map: dict, *extra: str, name: str,
             own_codes: str = "", rp: str = "1.15", **more) -> dict:
    """A Whisper fine-tune on vLLM. own_codes: language tokens Whisper does not have (Phase 6), added by intl/serving/whisper_vllm.py."""
    # json: fine-tunes trained without timestamps answer verbose_json (which asks for them) with empty text
    spec = _vllm(label, model, port, need_gb, countries, *extra, name=name, **{"answers": "json", "reports_language": False,
                 "language_map": language_map, "form": {"repetition_penalty": rp}, **more})
    if own_codes:
        spec["cmd"] = [str(servers.VLLM / "python"), str(PROJECT / "intl/serving/whisper_vllm.py"), "--languages", own_codes, "--", *spec["cmd"][1:]]
    return spec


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

    # South Africa (one market per call language, za-zu ...). language_map: the call language -> the model's own code; a
    # language left out of the map is not sent (the model then works without one). Decoding as in the Oct 2026 survey
    # (qa_voice_agent/zero_shot_asr_eval): repetition penalty 1.15, which stops these Whisper fine-tunes looping on calls.
    "phase6": _whisper("Phase 6 Whisper turbo (ours)", str(PHASE6), 8071, 7, za("zu", "xh", "st", "tn", "ts", "en"),
                       {"zu": "zul", "xh": "xho", "st": "sot", "tn": "tsn", "ts": "tso", "en": "en"}, name="za-phase6",
                       answers="verbose_json", reports_language=True,
                       own_codes="zul,xho,sot,tsn,tso,nbl,ven,en", note="Our own call-centre fine-tune (whisper_inference_bundle)."),
    "sunflower": _whisper("SunflowerASR-51", str(SUNFLOWER), 8072, 8, za("zu", "xh", "st", "tn", "af", "en"),
                          {"zu": "br", "xh": "is", "st": "kk", "tn": "mn", "af": "af", "en": "en"}, name="za-sunflower",
                          note="Not in the model list; best open model in the Oct 2026 survey. Has no Xitsonga."),
    # dsfsi-anv/za-anv-multilingual-whisper-v3-turbo has no tokenizer files: intl/download_za.sh links it with Whisper turbo's
    "dsfsi": _whisper("DSFSI multilingual Whisper turbo", str(PROJECT / "models_local/dsfsi-multilingual-turbo"), 8073, 7,
                      za("zu", "xh", "st", "tn", "ts"), {}, name="za-dsfsi",
                      note="Takes no language; the language it reports means nothing."),
    **{f"dsfsi_{c}": _whisper(f"DSFSI {n} Whisper turbo", f"dsfsi-anv/whisper-large-v3-turbo-anv-{c}", port, 7, za(lang), {}, name=f"za-dsfsi-{c}", note=f"{n} only.")
       for c, n, lang, port in (("zul", "isiZulu", "zu", 8074), ("sot", "Sesotho", "st", 8075), ("tsn", "Setswana", "tn", 8076), ("tso", "Xitsonga", "ts", 8077))},
    "fluister": _whisper("Fluister turbo", "digiphyte/fluister-turbo-transformers", 8078, 7, za("af", "en"), {"af": "af", "en": "en"},
                         name="za-fluister", note="Afrikaans and English only."),
    "buzz_af": _whisper("BuzzASR Afrikaans", "BuzzASR/afrikaans", 8079, 8, za("af"), {"af": "af"}, name="za-buzz-af", rp="1.2", note="Afrikaans only."),
    **{f"buzz_{c}": _whisper(f"BuzzASR {n}", f"BuzzASR/{repo}", port, 8, za(c), {}, name=f"za-buzz-{c}", rp="1.2",
                             note=f"{n} only.") for c, n, repo, port in (("zu", "isiZulu", "zulu", 8085), ("xh", "isiXhosa", "xhosa", 8086))},
    "omnillm": _ray("omnillm", "Omnilingual ASR LLM-7B v2", "ray", 8082, 19, za("zu", "xh", "tn", "ts", "af", "en"), "Ray Serve (Transformers)",
                    language_map={"zu": "zul_Latn", "xh": "xho_Latn", "tn": "tsn_Latn", "ts": "tso_Latn", "af": "afr_Latn", "en": "eng_Latn"},
                    note="Converted to Transformers for the Oct 2026 survey; has no Sesotho."),
    "simbas": _ray("simbas", "Simba-S", "ray", 8083, 12, za("zu", "xh", "st", "tn", "ts", "af"), "Ray Serve (Transformers)", language_map={},
                   reports_language=False, eval_only=True, note="Base model (SeamlessM4T v2) is non-commercial: evaluation only."),
    "simbam": _ray("simbam", "Simba-M", "ray", 8084, 8, za("zu", "xh", "st", "tn", "ts", "af"), "Ray Serve (Transformers)", language_map={},
                   reports_language=False, eval_only=True, note="Base model (MMS-1b-all) is non-commercial: evaluation only."),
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
