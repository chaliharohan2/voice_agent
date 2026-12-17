"""Which language should the agent reply in? Qwen decides from the flow of the conversation (user decision, 8 Dec 2026).

There is no word limit or script threshold: fillers and one-word answers keep the language of the conversation; a real
change of language, or a request for another language, switches it. This is one short request before the reply, so the
choice is explicit, gets logged, and can be scored offline (harness/track_b.py uses these same functions).
"""
from __future__ import annotations

import re
from typing import Any

LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "bn": "Bengali", "kn": "Kannada", "te": "Telugu", "ml": "Malayalam", "ta": "Tamil"}
MAX_TURNS = 8          # messages of history shown to the model
MAX_CHARS = 200        # per message

SYSTEM = """\
You choose the language in which a phone support agent in India gives its next reply. The agent speaks English (en), \
Hindi (hi), Bengali (bn), Kannada (kn), Telugu (te), Malayalam (ml) and Tamil (ta).

You see the conversation so far, the language it is in now, and the caller's new message as written by a speech \
recognizer. First work out which language the caller's words are in, then decide:
1. The caller asks for a language, or whether the agent speaks it ("English please", "do you speak Tamil", "हिंदी में बोलिए"): \
choose that language, whatever language they ask in.
2. The new message is a sentence or question of its own in another language: switch to that language, in either \
direction. A caller in a Hindi call who says "my parcel is damaged" or "how do I return it" has switched to English (en).
3. The new message is only a filler, a greeting, yes or no, thanks, a name, a number, a date, or a word or two that people \
use in every Indian language (okay, hello, yes, no, thank you, order, cancel, refund): keep the current language, however \
the recognizer spelled it.
   Exception: if the caller has not spoken before, the call has no language yet. Then choose the language of the caller's \
words, even for a single word: "हाँ" is Hindi, "అవును" is Telugu, "சரி" is Tamil, "okay" is English.
4. The sentence mixes English and an Indian language: choose the Indian language when its grammar or verbs hold the \
sentence together, even if most words are English. "No, my problem is यह काम नहीं होगा" is Hindi.

The script does not tell you the language. The recognizer often writes English speech in an Indian script: "प्लीज कैंसल \
माय ऑर्डर" (please cancel my order) and "ఐ వాంట్ టు రిటర్న్ దిస్" (I want to return this) are English (en). It can also write Indian speech in \
Latin letters: "mera order cancel kar do" is Hindi. Sound the words out and judge by the words.
When the words are Indian, the script does tell you which language: Devanagari is hi, Bengali script bn, Kannada script kn, \
Telugu script te, Malayalam script ml, Tamil script ta. You are told the script. Never answer with an Indian language \
that is neither the current language, nor the one of the script, nor one the caller asks for, unless the words are in \
Latin letters.

Answer in one line with three fields and nothing else:
words=<the first words of the message as they sound, in Latin letters, five at most, spelled as \
normal English if they are English>; spoken=<code of the language those \
words are in>; reply=<code of the language for the reply>
For example: words=please cancel my order; spoken=en; reply=en"""

_SCRIPTS = [("Devanagari", "ऀ", "ॿ"), ("Bengali", "ঀ", "৿"), ("Kannada", "ಀ", "೿"),
            ("Telugu", "ఀ", "౿"), ("Malayalam", "ഀ", "ൿ"), ("Tamil", "஀", "௿"), ("Latin", "A", "z"),
            ("Arabic letters, so Urdu or Hindi speech", "\u0600", "\u06ff")]   # Whisper writes some Hindi speech as Urdu


def scripts(text: str) -> str:
    """Scripts in the text, most used first: "Devanagari, some Latin"."""
    counts = sorted(((sum(a <= ch <= b and ch not in "।॥" for ch in text), name) for name, a, b in _SCRIPTS), reverse=True)
    names = [name for n, name in counts if n]
    return names[0] + "".join(f", some {n}" for n in names[1:]) if names else "none"


def _market_scripts(text: str) -> str:
    ranges = [("Thai", "\u0e00", "\u0e7f"), ("Arabic", "\u0600", "\u06ff"), ("Latin", "A", "z")]
    counts = sorted(((sum(a <= ch <= b for ch in text), name) for name, a, b in ranges), reverse=True)
    names = [name for n, name in counts if n]
    return names[0] + "".join(f", some {n}" for n in names[1:]) if names else "none"


_INDIA_NAMES, _INDIA_SYSTEM = LANGUAGE_NAMES, SYSTEM

_CODE = re.compile(r"reply\s*=\s*<?(en|hi|bn|kn|te|ml|ta)\b")


def _clip(text: str) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + "…"


def build_messages(history: list[tuple[str, str]], current: str, text: str, market: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """history: (speaker, words) pairs, oldest first; speaker is "Agent" or "Caller".
    market: {"system", "languages"} for a country other than India (agent/markets.py)."""
    if market:
        LANGUAGE_NAMES, SYSTEM, script = market["languages"], market["system"], _market_scripts(text)
    else:
        LANGUAGE_NAMES, SYSTEM, script = _INDIA_NAMES, _INDIA_SYSTEM, scripts(text)
    lines = [f"{who}: {_clip(words)}" for who, words in history[-MAX_TURNS:]]
    if any(who == "Caller" for who, _ in history):
        now = f"Current language: {LANGUAGE_NAMES[current]} ({current})"
    else:
        now = f"Current language: none yet, the caller has not spoken before (the agent greeted in {LANGUAGE_NAMES[current]})"
    user = ("Conversation so far:\n" + ("\n".join(lines) or "(nothing yet)")
            + f"\n\n{now}\nCaller's new message: {_clip(text)}\nScript of the new message: {script}\n\nAnswer:")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def payload(model: str, history: list[tuple[str, str]], current: str, text: str, market: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"model": model, "messages": build_messages(history, current, text, market), "temperature": 0, "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False}}


def parse(answer: str | None, current: str, market: dict[str, Any] | None = None) -> str:
    """The code in the answer; the current language if there is none."""
    code = re.compile(r"reply\s*=\s*<?(" + "|".join(market["languages"]) + r")\b") if market else _CODE
    m = code.search((answer or "").lower())
    return m.group(1) if m else current


# --------------------------------------------------------------------------- #
# REPLY_LANG_MODE=inline: no separate call. The main prompt carries the rules  #
# above, and the language of the reply is read back from the script Qwen wrote #
# it in (Step 4b, A1).                                                          #
# --------------------------------------------------------------------------- #

INLINE_RULES = """\
- Each caller message starts with the language the conversation has been in so far, in brackets, for example \
"[so far: Hindi]", or "[so far: none yet]" on the caller's first message. Never repeat the bracketed tag.
- Reply in the language of the caller's latest message, decided like this:
  1. The caller asks for a language, or whether you speak it ("English please", "do you speak Tamil", \
"हिंदी में बोलिए"): reply in that language.
  2. A sentence or question of their own in another language switches the language, in either direction. In a \
Hindi conversation, "my parcel is damaged" is English, so the reply is in English.
  3. Only a filler, a greeting, yes or no, thanks, a name, a number, a date, or a word or two that people use in \
every Indian language (okay, hello, order, cancel, refund): keep the language of the conversation so far, however it \
is spelled. In the caller's first message the conversation has no language yet: use the language of their words.
  4. English words inside an Indian-language sentence do not make it English: when the Indian language's grammar or \
verbs hold the sentence together, reply in that Indian language. "मेरा refund status check करो please" is Hindi.
- The speech recognizer sometimes writes English speech in an Indian script ("प्लीज कैंसल माय ऑर्डर" is English) and \
Indian speech in Latin letters ("mera order cancel kar do" is Hindi). Judge by the words, not by the script.
- Keep one language for the whole reply, including after a tool result."""

INLINE_TOOL_NOTE = "\nReply to the caller in the language of their latest message, as the language rules say."

_REPLY_SCRIPTS = {"hi": ("ऀ", "ॿ"), "bn": ("ঀ", "৿"), "kn": ("ಀ", "೿"),
                  "te": ("ఀ", "౿"), "ml": ("ഀ", "ൿ"), "ta": ("஀", "௿")}


def inline_prefix(language_so_far: str, first: bool = False) -> str:
    """The bracket at the start of each caller message in inline mode. The caller's first message gets "none yet"."""
    return "[so far: none yet]" if first else f"[so far: {LANGUAGE_NAMES.get(language_so_far, 'English')}]"


def language_of_reply(text: str) -> str | None:
    """Language of a reply from its script: the dominant Indian script if there is any, else English if it has
    Latin letters, else None. Each of our languages has its own script (Hindi: Devanagari)."""
    counts = {code: sum(a <= ch <= b and ch not in "।॥" for ch in text) for code, (a, b) in _REPLY_SCRIPTS.items()}
    code, n = max(counts.items(), key=lambda kv: kv[1])
    if n:
        return code
    return "en" if any("a" <= ch.lower() <= "z" for ch in text) else None
