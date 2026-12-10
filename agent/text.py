"""Text handling between the LLM and the TTS.

- `SentenceSplitter` cuts the streamed reply into pieces the TTS can start on
  right away: whole sentences, plus an early cut at a comma for a long first
  sentence so the first audio is not held up.
- `voice_for` picks the TTS voice from the script of the text.
- `normalize_for_speech` strips what a TTS should not read (markdown, emojis)
  and spells out digits that slipped through in English text.
"""

from __future__ import annotations

import re

LANGUAGES = ("en", "hi", "bn", "kn", "te", "ml", "ta")

_SCRIPTS = [
    ("hi", re.compile(r"[ऀ-ॿ]")),   # Devanagari
    ("bn", re.compile(r"[ঀ-৿]")),   # Bengali
    ("ta", re.compile(r"[஀-௿]")),   # Tamil
    ("te", re.compile(r"[ఀ-౿]")),   # Telugu
    ("kn", re.compile(r"[ಀ-೿]")),   # Kannada
    ("ml", re.compile(r"[ഀ-ൿ]")),   # Malayalam
]
_INDIC = re.compile(r"[ऀ-෿]")
_LATIN = re.compile(r"[A-Za-z]")


def voice_for(text: str, call_language: str) -> str | None:
    """TTS voice (language code) for a piece of text, judged by its (majority) script."""
    count, code = max((len(rx.findall(text)), code) for code, rx in _SCRIPTS)
    if count:
        return code
    if _LATIN.search(text):
        return "en"
    return None


# --------------------------------------------------------------------------- #
# Sentence splitting                                                           #
# --------------------------------------------------------------------------- #

_END = re.compile(r"([.!?]+[\"')\]]*\s+|[।॥]+[\"')\]]*\s*|\n+)")
_CLAUSE = re.compile(r"[,;:—]\s+")
CLAUSE_MIN_WORDS = 6   # a comma cut needs at least this many words before it (not the first piece)


class SentenceSplitter:
    """Incremental splitter for streamed LLM text."""

    def __init__(self, *, first_segment: bool = True, first_clause_words: int = 7,
                 soft_limit: int = 160, hard_limit: int = 240) -> None:
        self.buffer = ""
        self.first = first_segment
        self.first_clause_words = first_clause_words
        self.soft_limit = soft_limit
        self.hard_limit = hard_limit

    def feed(self, text: str) -> list[str]:
        self.buffer += text
        out: list[str] = []
        while True:
            piece = self._take()
            if piece is None:
                return out
            if piece.strip():
                out.append(piece.strip())
                self.first = False

    def flush(self) -> list[str]:
        rest, self.buffer = self.buffer.strip(), ""
        return [rest] if rest else []

    def _take(self) -> str | None:
        buf = self.buffer
        m = _END.search(buf)
        # Cut at a comma (or ; : —) once the piece has enough words, so the voice
        # starts before the full stop. Only commas before the sentence end count.
        limit = m.end() if m else len(buf)
        min_words = self.first_clause_words if self.first else CLAUSE_MIN_WORDS
        for cm in _CLAUSE.finditer(buf, 0, limit):
            head = buf[: cm.end()]
            if len(head.split()) >= min_words or len(head) > self.soft_limit:
                self.buffer = buf[cm.end():]
                return head
        if m:
            self.buffer = buf[m.end():]
            return buf[: m.end()]
        if len(buf) > self.hard_limit:
            cut = buf.rfind(" ", 0, self.hard_limit)
            if cut > 0:
                self.buffer = buf[cut:]
                return buf[:cut]
        return None


# --------------------------------------------------------------------------- #
# Normalisation                                                                #
# --------------------------------------------------------------------------- #

_MARKDOWN = re.compile(r"[*_`#>~|]+")
_BULLET = re.compile(r"^\s*(?:[-•]|\d+[.)])\s+", re.MULTILINE)
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")
_MONEY = re.compile(r"\$\s?(\d[\d,]*)(?:\.(\d{1,2}))?")
_NUMBER = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_ID_NUMBER = re.compile(r"\b(case|ticket|number|no\.?|id|#)\s*#?\s*(\d{3,})", re.IGNORECASE)

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_words(n: int) -> str:
    """English words for a non-negative integer (up to the billions)."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + number_words(rest))
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size:
            rest = n % size
            return number_words(n // size) + " " + name + ("" if rest == 0 else " " + number_words(rest))
    return str(n)


def _money_words(m: re.Match) -> str:
    dollars = int(m.group(1).replace(",", ""))
    cents = int((m.group(2) or "0").ljust(2, "0"))
    words = f"{number_words(dollars)} dollar{'s' if dollars != 1 else ''}"
    if cents:
        words += f" and {number_words(cents)} cent{'s' if cents != 1 else ''}"
    return words


def _number_words(m: re.Match) -> str:
    raw = m.group(0).replace(",", "")
    if "." in raw:
        whole, frac = raw.split(".", 1)
        return number_words(int(whole)) + " point " + " ".join(_ONES[int(d)] for d in frac)
    if len(raw) > 9:                        # ids and long codes: digit by digit
        return " ".join(_ONES[int(d)] for d in raw)
    return number_words(int(raw))


def normalize_for_speech(text: str) -> str:
    text = _BULLET.sub("", text)
    text = _MARKDOWN.sub("", text)
    text = _EMOJI.sub("", text)
    if not _INDIC.search(text):
        text = _MONEY.sub(_money_words, text)
        text = text.replace("%", " percent")
        text = _ID_NUMBER.sub(lambda m: m.group(1).rstrip("#") + " " + " ".join(_ONES[int(d)] for d in m.group(2)), text)
        text = _NUMBER.sub(_number_words, text)
    text = " ".join(text.split())
    return text if re.search(r"\w", text) else ""
