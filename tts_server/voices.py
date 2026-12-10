"""Voice catalog for Indic Parler-TTS.

Parler-TTS picks the speaker, pace and recording quality from a free-text
description. Speakers come from the model card's recommended and available
lists for each agent language. Every speaker gets a default description:
the card's example where it has one, otherwise the shared STYLE with the
speaker's name in front.
"""

from __future__ import annotations

STYLE = (
    "speaks at a moderate pace with a clear, warm and friendly voice, in a close-sounding "
    "environment. Very clear audio."
)

# Speakers per agent language. The first one is the language's default.
VOICES_BY_LANG: dict[str, list[str]] = {
    "en": [
        "Mary", "Thoma", "Swapna", "Dinesh", "Meera", "Jatin", "Aakash", "Sneha",
        "Kabir", "Tisha", "Chingkhei", "Thoiba", "Priya", "Tarun", "Gauri", "Nisha",
        "Raghav", "Kavya", "Ravi", "Vikas", "Riya",
    ],
    "hi": ["Divya", "Rohit", "Aman", "Rani"],
    "bn": ["Aditi", "Arjun", "Tapan", "Rashmi", "Arnav"],  # Riya is also on the card for Bengali; listed under English only
    "kn": ["Anu", "Suresh", "Chetan", "Vidya"],
    "te": ["Lalitha", "Prakash", "Kiran"],
    "ml": ["Anjali", "Anju", "Harish"],
    "ta": ["Jaya", "Kavitha"],
}

LANGUAGE_NAMES = {
    "en": "English", "hi": "Hindi", "bn": "Bengali", "kn": "Kannada",
    "te": "Telugu", "ml": "Malayalam", "ta": "Tamil",
}

# Language code -> default speaker name.
SPEAKERS = {code: names[0] for code, names in VOICES_BY_LANG.items()}

# Speaker -> language, for checking that a chosen speaker matches the sentence.
# A name in two languages (Riya) maps to the first one listed.
SPEAKER_LANGUAGE: dict[str, str] = {}
for _code, _names in VOICES_BY_LANG.items():
    for _name in _names:
        SPEAKER_LANGUAGE.setdefault(_name, _code)

# Speaker -> gender ("F" or "M"), so the reply's grammar can match the voice.
# Taken from the speaker names on the model card.
SPEAKER_GENDER: dict[str, str] = {
    "Mary": "F", "Thoma": "M", "Swapna": "F", "Dinesh": "M", "Meera": "F", "Jatin": "M",
    "Aakash": "M", "Sneha": "F", "Kabir": "M", "Tisha": "F", "Chingkhei": "M", "Thoiba": "F",
    "Priya": "F", "Tarun": "M", "Gauri": "F", "Nisha": "F", "Raghav": "M", "Kavya": "F",
    "Ravi": "M", "Vikas": "M", "Riya": "F",
    "Divya": "F", "Rohit": "M", "Aman": "M", "Rani": "F",
    "Aditi": "F", "Arjun": "M", "Tapan": "M", "Rashmi": "F", "Arnav": "M",
    "Anu": "F", "Suresh": "M", "Chetan": "M", "Vidya": "F",
    "Lalitha": "F", "Prakash": "M", "Kiran": "M",
    "Anjali": "F", "Anju": "F", "Harish": "M",
    "Jaya": "F", "Kavitha": "F",
}


def gender_for(speaker: str) -> str:
    """"F" or "M" for a speaker name. Unknown speakers default to "F" (Bree)."""
    return SPEAKER_GENDER.get(speaker, "F")


# Default descriptions taken from the model card's examples.
_CARD_DESCRIPTIONS: dict[str, str] = {
    "Aditi": (
        "Aditi speaks with a slightly higher pitch in a close-sounding environment. Her voice is clear, "
        "with subtle emotional depth and a normal pace, all captured in high-quality recording."
    ),
    "Tapan": (
        "Tapan speaks at a moderate pace with a slightly monotone tone. The recording is clear, "
        "with a close sound and only minimal ambient noise."
    ),
    "Anjali": (
        "Anjali speaks with a high pitch at a normal pace in a clear, close-sounding environment. "
        "Her neutral tone is captured with excellent audio quality."
    ),
}


def description_for(voice: str) -> str:
    """`voice` is a language code, a speaker name, or a full description sentence."""
    voice = (voice or "en").strip()
    if voice in SPEAKERS:                       # language code -> its default speaker
        return description_for(SPEAKERS[voice])
    if voice in _CARD_DESCRIPTIONS:
        return _CARD_DESCRIPTIONS[voice]
    if " " not in voice:                        # any other bare speaker name
        return f"{voice} {STYLE}"
    return voice                                # already a full description


def list_voices() -> list[dict[str, str | bool]]:
    """Every speaker for the agent languages, with its default description."""
    rows: list[dict[str, str | bool]] = []
    for code, names in VOICES_BY_LANG.items():
        for name in names:
            rows.append({
                "language": code,
                "language_name": LANGUAGE_NAMES[code],
                "speaker": name,
                "description": description_for(name),
                "default": name == SPEAKERS[code],
            })
    return rows
