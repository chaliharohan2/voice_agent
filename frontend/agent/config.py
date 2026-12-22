"""Runtime settings, read from environment variables (and the project's .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader: KEY=VALUE lines; real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_dotenv(ROOT / ".env")


def _production_llm_key() -> str:
    """The key of the remote Qwen server, read from another project's .env (LLM_KEY_ENV_FILE), so it is kept in one place."""
    path = Path(os.environ.get("LLM_KEY_ENV_FILE") or ROOT.parent.parent / "voice_agent_theobroma" / ".env")
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip().startswith("VLLM_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return ""


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # Where the agent listens. HTTPS is what browsers on other machines need
    # (microphone access requires a secure page); plain HTTP is for API clients
    # and for localhost.
    host: str = field(default_factory=lambda: _env("AGENT_HOST", "0.0.0.0"))
    http_port: int = field(default_factory=lambda: int(_env("AGENT_HTTP_PORT", "8080")))
    https_port: int = field(default_factory=lambda: int(_env("AGENT_HTTPS_PORT", "8443")))

    # Speech to text: the model the agent answers from at the start of a call (see stt_models.py); selectable in the UI.
    stt_model: str = field(default_factory=lambda: _env("STT_MODEL", "serve"))
    # Reply language in auto mode (Step 4b, A1): "separate" = a short Qwen call before the main one (default);
    # "inline" = the main prompt carries the rules and the language is read from the script of the reply.
    # When the production STT server ("serve") is busy (503) or too slow (504 / timeout): retry once after
    # STT_RETRY_DELAY_MS, then say "Sorry, could you say that again?" (Step 4b, A2). Off by default.
    stt_retry: bool = field(default_factory=lambda: _flag("STT_RETRY", False))
    stt_retry_delay_ms: int = field(default_factory=lambda: int(_env("STT_RETRY_DELAY_MS", "300")))
    serve_timeout_s: float = field(default_factory=lambda: float(_env("SERVE_TIMEOUT_S", "3.5")))   # above the server's 2.5 s
    reply_lang_mode: str = field(default_factory=lambda: _env("REPLY_LANG_MODE", "separate").strip().lower())
    # Countries other than India: ask the voice model for the next sentence only when the caller has at most this many
    # seconds of the reply still to hear, so calls do not fill the voice model's queue with sentences not yet needed
    # (22 Dec 2026, RTX load test). 0: as soon as the sentence is written.
    tts_lead_s: float = field(default_factory=lambda: float(_env("TTS_LEAD_S", "2.0")))

    # Language model: Qwen3.8-27B on a remote vLLM server (OpenAI-compatible).
    llm_url: str = field(default_factory=lambda: _env("LLM_URL", ""))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "cyankiwi/Qwen3.8-27B-AWQ-INT4"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", "") or _production_llm_key())
    llm_thinking: bool = field(default_factory=lambda: _flag("LLM_THINKING", False))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.6")))
    max_output_tokens: int = field(default_factory=lambda: int(_env("MAX_OUTPUT_TOKENS", "400")))

    # Text to speech: Indic Parler-TTS (local, tts_server/).
    tts_url: str = field(default_factory=lambda: _env("TTS_URL", "http://127.0.0.1:8093"))
    tts_temperature: float = field(default_factory=lambda: float(_env("TTS_TEMPERATURE", "1.0")))

    # Languages the caller may speak: "auto" detects among English, Hindi,
    # Bengali, Kannada, Telugu, Malayalam and Tamil; a code pins one (also selectable in the UI).
    language: str = field(default_factory=lambda: _env("CALL_LANGUAGE", "auto"))

    # Turn detection.
    vad_threshold: float = field(default_factory=lambda: float(_env("VAD_THRESHOLD", "0.5")))
    vad_min_speech_ms: int = field(default_factory=lambda: int(_env("VAD_MIN_SPEECH_MS", "130")))
    vad_silence_ms: int = field(default_factory=lambda: int(_env("VAD_SILENCE_MS", "600")))
    min_utterance_ms: int = field(default_factory=lambda: int(_env("MIN_UTTERANCE_MS", "250")))
    # Short-answer window (Step 4b C1): after a reply that ends in a question, the next turn starts on a shorter,
    # slightly weaker voiced run and may be shorter, so a quick "yes" / "no" is not lost. Off by default.
    # Measured on 747 yes/no clips and 800 noise clips: results/step4b/vad_short (stt_codeswitch_testing).
    # Renew Silero's state after this many seconds without voice (0 = never). 4 s: short answers after a quiet spell
    # caught as by a fresh detector (92% vs 56%), noise let through 25% -> 27%. results/step4b/vad_short/refresh.md
    vad_refresh_s: float = field(default_factory=lambda: float(_env("VAD_REFRESH_S", "0")))
    short_answer_vad: bool = field(default_factory=lambda: _flag("SHORT_ANSWER_VAD", False))
    short_vad_threshold: float = field(default_factory=lambda: float(_env("SHORT_VAD_THRESHOLD", "0.5")))
    short_vad_min_speech_ms: int = field(default_factory=lambda: int(_env("SHORT_VAD_MIN_SPEECH_MS", "64")))
    short_min_utterance_ms: int = field(default_factory=lambda: int(_env("SHORT_MIN_UTTERANCE_MS", "150")))

    # Play a short "One moment, please" clip while a tool call is in progress
    # (only if nothing has been said yet in that turn).
    fillers: bool = field(default_factory=lambda: _flag("HOLDING_PHRASES", True))

    db_path: Path = field(default_factory=lambda: Path(_env("STORE_DB", str(ROOT / "data" / "store.db"))))
    cert_dir: Path = field(default_factory=lambda: Path(_env("CERT_DIR", str(ROOT / "certs"))))
    web_dir: Path = ROOT / "web"
