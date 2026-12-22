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
_THAI = re.compile(r"[\u0e00-\u0e7f]")
_ARABIC = re.compile(r"[\u0600-\u06ff]")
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


def script_language(text: str, latin: str | None) -> str | None:
    """The same for Thailand, Malaysia and the Gulf. latin: the language Latin letters stand for, None if they cannot tell
    (Malay and English)."""
    thai, arabic = len(_THAI.findall(text)), len(_ARABIC.findall(text))
    if thai or arabic:
        return "th" if thai >= arabic else "ar"
    return latin if _LATIN.search(text) else None


# --------------------------------------------------------------------------- #
# Sentence splitting                                                           #
# --------------------------------------------------------------------------- #

_END = re.compile(r"([.!?؟]+[\"')\]]*\s+|[।॥]+[\"')\]]*\s*|\n+)")
_CLAUSE = re.compile(r"[,;:—،؛]\s+")
# Thai has no full stops and no spaces between words: a sentence ends with a polite particle and a space, and a space between
# two Thai letters separates phrases.
_THAI_END = re.compile(r"(?:ค่ะ|คะ|ครับ)[\"')\]]*\s+")
_THAI_PHRASE = re.compile(r"(?<=[\u0e00-\u0e7f])\s+(?=[\u0e00-\u0e7f])")
THAI_FIRST, THAI_SOFT = 30, 90       # cut at a phrase once the piece is this long (characters): first piece, later ones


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
        if _THAI.search(buf):
            t = _THAI_END.search(buf)
            m = min((x for x in (m, t) if x), key=lambda x: x.end(), default=None)
            if m is None:
                enough = THAI_FIRST if self.first else THAI_SOFT
                m = next((p for p in _THAI_PHRASE.finditer(buf) if p.start() >= enough), None)
        if m:
            self.buffer = buf[m.end():]
            return buf[: m.end()]
        # No sentence end yet. Cut early at a clause boundary if the first
        # sentence is getting long, or any sentence is getting too long.
        if self.first or len(buf) > self.soft_limit:
            for cm in _CLAUSE.finditer(buf):
                head = buf[: cm.end()]
                if (self.first and len(head.split()) >= self.first_clause_words) or len(head) > self.soft_limit:
                    self.buffer = buf[cm.end():]
                    return head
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
_ID_NUMBER = re.compile(r"\b(order|ticket|number|no\.?|id|#)\s*#?\s*(\d{3,})", re.IGNORECASE)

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


# --------------------------------------------------------------------------- #
# Normalisation for Thailand, Malaysia and the Gulf                            #
# --------------------------------------------------------------------------- #
# The reply has its numbers in digits, copied from the store's data (store/prompts.py, NUMBERS_AS_DIGITS); here they become
# words. Arabic uses the spoken Gulf forms, which do not change with gender or case as the formal ones do.

_MS_ONES = ["kosong", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "lapan", "sembilan"]
_TH_ONES = ["ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"]
_TH_UNITS = ["", "สิบ", "ร้อย", "พัน", "หมื่น", "แสน"]


def malay_number(n: int) -> str:
    if n < 10:
        return _MS_ONES[n]
    if n < 20:
        return {10: "sepuluh", 11: "sebelas"}.get(n) or f"{_MS_ONES[n - 10]} belas"
    for size, name, one in ((10**6, "juta", "satu juta"), (1000, "ribu", "seribu"), (100, "ratus", "seratus"), (10, "puluh", "")):
        if n >= size:
            head = one if n // size == 1 else f"{malay_number(n // size)} {name}"
            return head + (f" {malay_number(n % size)}" if n % size else "")
    return str(n)


def thai_number(n: int) -> str:
    if n >= 10**6:
        return thai_number(n // 10**6) + "ล้าน" + (thai_number(n % 10**6) if n % 10**6 else "")
    if n < 10:
        return _TH_ONES[n]
    out, digits = "", str(n)
    for i, ch in enumerate(digits):
        d, place = int(ch), len(digits) - 1 - i
        if not d:
            continue
        if place == 1:
            out += {1: "สิบ", 2: "ยี่สิบ"}.get(d, _TH_ONES[d] + "สิบ")
        elif place == 0:
            out += "เอ็ด" if d == 1 else _TH_ONES[d]
        else:
            out += _TH_ONES[d] + _TH_UNITS[place]
    return out


_AR_ONES = ["صفر", "واحد", "اثنين", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة"]
_AR_TEENS = ["عشرة", "احدعش", "اثنعش", "ثلاثتعش", "أربعتعش", "خمستعش", "ستعش", "سبعتعش", "ثمنتعش", "تسعتعش"]
_AR_TENS = ["", "", "عشرين", "ثلاثين", "أربعين", "خمسين", "ستين", "سبعين", "ثمانين", "تسعين"]
_AR_HUNDREDS = ["", "مية", "ميتين", "ثلاثمية", "أربعمية", "خمسمية", "ستمية", "سبعمية", "ثمانمية", "تسعمية"]


def arabic_number(n: int) -> str:
    if n < 10:
        return _AR_ONES[n]
    parts = []
    for size, one, two, few in ((10**6, "مليون", "مليونين", "ملايين"), (1000, "ألف", "ألفين", "آلاف")):
        k, n = divmod(n, size)
        if k:
            parts.append(one if k == 1 else two if k == 2 else f"{arabic_number(k)} {few if k <= 10 else one}")
    if n >= 100:
        parts.append(_AR_HUNDREDS[n // 100])
        n %= 100
    if 10 <= n < 20:
        parts.append(_AR_TEENS[n - 10])
    elif n:
        parts += [w for w in (_AR_ONES[n % 10] if n % 10 else "", _AR_TENS[n // 10]) if w]
    return " و".join(parts)


_AF_ONES = ["nul", "een", "twee", "drie", "vier", "vyf", "ses", "sewe", "agt", "nege", "tien", "elf", "twaalf", "dertien", "veertien",
            "vyftien", "sestien", "sewentien", "agtien", "negentien"]
_AF_TENS = ["", "", "twintig", "dertig", "veertig", "vyftig", "sestig", "sewentig", "tagtig", "negentig"]


def afrikaans_number(n: int) -> str:
    if n < 20:
        return _AF_ONES[n]
    if n < 100:
        return _AF_TENS[n // 10] if not n % 10 else f"{_AF_ONES[n % 10]} en {_AF_TENS[n // 10]}"
    for size, name in ((10**6, "miljoen"), (1000, "duisend"), (100, "honderd")):
        if n >= size:
            k, rest = divmod(n, size)
            head = name if k == 1 and size < 10**6 else f"{afrikaans_number(k)} {name}" if size == 10**6 or k >= 20 else f"{afrikaans_number(k)}{name}"
            return head + (f" {afrikaans_number(rest)}" if rest else "")
    return str(n)


_EASTERN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬٪", "0123456789.,%")
_MONEY_AFTER = re.compile(r"(\d[\d,]*(?:\.\d{1,2})?)\s*\$")      # 129.99$, as some write it
_SPELL = {"ar": (arabic_number, _AR_ONES, " ", "دولار", "سنت", "فاصلة", "بالمية"),
          "ms": (malay_number, _MS_ONES, " ", "dolar", "sen", "perpuluhan", "peratus"),
          "af": (afrikaans_number, _AF_ONES[:10], " ", "dollar", "sent", "komma", "persent"),
          "th": (thai_number, _TH_ONES, "", "ดอลลาร์", "เซ็นต์", "จุด", "เปอร์เซ็นต์")}


def normalize_for_market(text: str, language: str) -> str:
    """normalize_for_speech for a sentence in Thai, Malay, Arabic or Afrikaans; English sentences, and the other South African
    languages (whose callers mostly say amounts in English), go through the original."""
    if language not in _SPELL:
        return normalize_for_speech(text)
    text = _EMOJI.sub("", _MARKDOWN.sub("", _BULLET.sub("", text))).translate(_EASTERN_DIGITS)
    words, ones, gap, dollar, cent, point, percent = _SPELL[language]
    also = {"ar": " و", "af": " en "}.get(language, " ")

    def number(m: re.Match) -> str:
        raw = m.group(0).replace(",", "")
        whole, _, frac = raw.partition(".")
        if len(whole) > 6:                   # ids and long codes: digit by digit
            return " ".join(ones[int(d)] for d in whole)
        return words(int(whole)) + (f" {point} " + " ".join(ones[int(d)] for d in frac) if frac else "")

    def money(m: re.Match) -> str:
        dollars, cents = int(m.group(1).replace(",", "")), int((m.group(2) or "0").ljust(2, "0"))
        return words(dollars) + gap + dollar + (f"{also}{words(cents)}{gap}{cent}" if cents else "")

    text = _MONEY.sub(money, _MONEY_AFTER.sub(r"$\1", text)).replace("%", f" {percent}")
    text = _ID_NUMBER.sub(lambda m: m.group(1).rstrip("#") + " " + " ".join(ones[int(d)] for d in m.group(2)), text)
    text = _NUMBER.sub(number, text)
    text = " ".join(text.split())
    return text if re.search(r"\w", text) else ""
