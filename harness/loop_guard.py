"""Loop guard (Phase 2 instructions, Track A item 5): an output cap from the clip length, and collapsing of repeats."""
from __future__ import annotations

import json
import math
import re

from common import ROOT

CAPS = ROOT / "results" / "loop_guard_caps.json"   # {model: k}; written by checks/fit_loop_guard.py
C = 16                                             # tokens allowed on top, for very short clips


def max_tokens(model: str, seconds: float, ceiling: int = 440) -> int:
    k = json.loads(CAPS.read_text())[model]["k"]
    return min(ceiling, math.ceil(seconds * k) + C)


def _min_repeats(n: int) -> int:
    return 6 if n == 1 else 4   # one word can be said a few times ("haan haan haan", "nine nine nine nine")


def collapse(text: str, max_n: int = 12) -> str:
    """Keep one copy of a word n-gram repeated back to back, then of a character group repeated inside a word."""
    words = (text or "").split()
    key = [re.sub(r"[^\w]", "", w.lower()) or w for w in words]   # \w drops vowel signs, the same way in every copy
    out, i = [], 0
    while i < len(words):
        for n in range(1, min(max_n, (len(words) - i) // 2) + 1):
            reps = 1
            while key[i + reps * n:i + (reps + 1) * n] == key[i:i + n]:
                reps += 1
            if reps >= _min_repeats(n):
                out += words[i:i + n]
                i += reps * n
                rest = words[i:]                   # a last copy that the token cap cut short, maybe inside a word
                if len(rest) <= n and " ".join(words[i - n:i]).startswith(" ".join(rest)):
                    i = len(words)
                break
        else:
            out.append(words[i])
            i += 1
    text = re.sub(r"([^\d\s]{1,8}?)\1{7,}", r"\1", " ".join(out))
    return re.sub(r"(\d)\1{11,}", r"\1", text)       # longer than any phone, card or order number is likely to repeat a digit
