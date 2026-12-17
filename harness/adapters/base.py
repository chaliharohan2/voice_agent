"""Common adapter interface (plan §2)."""
from __future__ import annotations

import re


class STTAdapter:
    name: str = "base"
    backend: str = "transformers"
    model_id: str = ""
    revision: str | None = None
    license_note: str = ""
    cap = None  # optional loop guard: seconds of audio -> output token limit; None = the Phase 1 behaviour

    def load(self) -> None:  # pragma: no cover
        raise NotImplementedError

    def transcribe(self, wav_path: str, lang_hint: str | None = None) -> dict:
        """Return {"text": str, "lang": str|None, "extra": dict}. lang_hint is only used by oracle-lang variants."""
        raise NotImplementedError

    def variants(self) -> list[str]:
        """Variant names this adapter can produce from one load (set with set_variant)."""
        return [self.name]

    def set_variant(self, v: str) -> None:
        self.name = v


class LIDAdapter:
    name: str = "lid-base"
    LANGS = ["en", "hi", "kn", "te", "ml", "ta", "bn"]

    def load(self) -> None:  # pragma: no cover
        raise NotImplementedError

    def predict(self, wav_path: str) -> dict:
        """Return {"lang": str, "probs": {lang: p}} restricted (renormalised) to the 7 languages."""
        raise NotImplementedError


_WRAP_RE = re.compile(r"^\s*(transcript(ion)?|output|text)\s*[:：]\s*", re.I)


def clean_llm_output(text: str) -> str:
    """Post-processing for every audio LLM (plan §3.3): strip 'Transcript:' wrapper, quotes, markdown."""
    if text is None:
        return ""
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t).strip()
    t = _WRAP_RE.sub("", t).strip()
    t = re.sub(r"^\*\*(.*)\*\*$", r"\1", t, flags=re.S).strip()
    for q in ['"', "'", "“", "”", "«", "»", "`"]:
        pass
    if len(t) >= 2 and t[0] in "\"'“«`" and t[-1] in "\"'”»`":
        t = t[1:-1].strip()
    return t
