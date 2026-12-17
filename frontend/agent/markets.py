"""The countries the test page can work in, and everything that differs between them: languages, default models, fixed
phrases and the language part of the prompts. The store, the customers, the tools and the LLM are the same everywhere.

India's prompts stay where they were (store/prompts.py, reply_language.py) and are used unchanged.
Thai, Malay and Gulf Arabic wording was written by Claude and still needs a native speaker's review.
"""
from __future__ import annotations

ENGLISH_HOLDING = ["One moment, please.", "Let me check that for you."]
ENGLISH_GREETING = "Hi {first}, this is {agent} from {store}. How can I help you today?"
ENGLISH_NOT_HEARD = "Sorry, I didn't catch that. Could you say it again?"

# home: the language of the greeting on Auto-detect (None: English, as India has always done)
# stt, tts: the default models (user, 16 Dec 2026), loaded when the country is chosen on the page or started with ctl.sh;
# compare: shown side by side from the start ("" = off)
# latin: the language Latin-script text is in; None = cannot be told from the script (Malay and English share it)
MARKETS = {
    "in": {
        "label": "India", "home": None, "latin": "en",
        "languages": {"en": "English", "hi": "Hindi", "bn": "Bengali", "kn": "Kannada", "te": "Telugu", "ml": "Malayalam", "ta": "Tamil"},
        "stt": "serve", "compare": "hima",
        "suggestions": ["“Where is my headphones order?”", "“I want to return the air fryer, it arrived damaged.”",
                        "“Do you have a robot vacuum? … Okay, order one.”", "“Cancel my smart watch order.”", "“What’s your return policy?”"],
    },
    "th": {
        "label": "Thailand", "home": "th", "latin": "en",
        "languages": {"th": "Thai", "en": "English"},
        "stt": "paxa", "compare": "", "tts": "voxcpm2",
        "suggestions": ["“ออเดอร์หูฟังของฉันอยู่ที่ไหนแล้วคะ”  (Where is my headphones order?)",
                        "“อยากคืน air fryer ค่ะ ของมาถึงแล้วเสียหาย”  (I want to return the air fryer, it arrived damaged.)",
                        "“มีหุ่นยนต์ดูดฝุ่นไหม … โอเค สั่งหนึ่งเครื่อง”  (Do you have a robot vacuum? … Okay, order one.)",
                        "“ช่วย cancel ออเดอร์ smart watch ให้หน่อย”  (Cancel my smart watch order.)", "“What’s your return policy?”"],
        "greeting": {"th": "สวัสดีค่ะ คุณ {first} ดิฉัน {agent} จาก {store} ค่ะ วันนี้มีอะไรให้ช่วยไหมคะ?", "en": ENGLISH_GREETING},
        "holding": {"th": ["สักครู่นะคะ", "ขอเช็กให้สักครู่นะคะ"], "en": ENGLISH_HOLDING},
        "not_heard": {"th": "ขอโทษค่ะ ได้ยินไม่ชัด รบกวนพูดอีกครั้งได้ไหมคะ?", "en": ENGLISH_NOT_HEARD},
    },
    "my": {
        "label": "Malaysia", "home": "ms", "latin": None,
        "languages": {"ms": "Malay", "en": "English"},
        "stt": "tiny", "compare": "", "tts": "voxcpm2",
        "suggestions": ["“Order headphone saya dah sampai mana?”  (Where is my headphones order?)",
                        "“Saya nak pulangkan air fryer, sampai-sampai dah rosak.”  (I want to return the air fryer, it arrived damaged.)",
                        "“Ada jual robot vacuum tak? … Okay, order satu.”  (Do you have a robot vacuum? … Okay, order one.)",
                        "“Tolong cancel order smart watch saya.”  (Cancel my smart watch order.)", "“What’s your return policy?”"],
        "greeting": {"ms": "Hai {first}, saya {agent} dari {store}. Apa yang boleh saya bantu hari ini?", "en": ENGLISH_GREETING},
        "holding": {"ms": ["Sekejap ya.", "Sekejap, saya semak dulu."], "en": ENGLISH_HOLDING},
        "not_heard": {"ms": "Maaf, saya tak berapa dengar. Boleh ulang sekali lagi?", "en": ENGLISH_NOT_HEARD},
    },
    "gulf": {
        "label": "Gulf (Arabic)", "home": "ar", "latin": "en",
        "languages": {"ar": "Arabic", "en": "English"},
        "stt": "coherear", "compare": "", "tts": "voxcpm2",        # the alternative voice: audarflash or audarturbo
        "suggestions": ["“وين وصل طلب السماعات؟”  (Where is my headphones order?)",
                        "“أبي أرجع الـ air fryer، وصلني خربان.”  (I want to return the air fryer, it arrived damaged.)",
                        "“عندكم robot vacuum؟ … أوكي، اطلب لي واحد.”  (Do you have a robot vacuum? … Okay, order one.)",
                        "“كنسل طلب الساعة الذكية.”  (Cancel my smart watch order.)", "“What’s your return policy?”"],
        "greeting": {"ar": "هلا {first}، معاك {agent} من {store}. شلون أقدر أساعدك اليوم؟", "en": ENGLISH_GREETING},
        "holding": {"ar": ["لحظة من فضلك.", "لحظة، خلني أتأكد لك."], "en": ENGLISH_HOLDING},
        "not_heard": {"ar": "السموحة، ما سمعتك زين. ممكن تعيد مرة ثانية؟", "en": ENGLISH_NOT_HEARD},
    },
}
DEFAULT = "in"


# --------------------------------------------------------------------------- main prompt (store/prompts.py swaps these in)

_LANGUAGE_RULES = """\
- You understand and speak {names}, for callers in {where}.
- The caller's words reach you through speech recognition, so they can contain misheard words or \
odd spellings. Work out what they most likely meant; if you really cannot tell, ask them to repeat.
- Each caller message starts with the language for your reply, in brackets, for example "[{home}]". It was \
chosen from the flow of the conversation. Your reply must be written only in that language, every turn, including \
after a tool result, whatever language or script the caller's words are in. Never repeat the bracketed tag.
- If the caller asked to change language, the bracket already has the new one: carry on in it.
{style}
- This holds for every kind of reply: answers, questions, apologies, refusals and goodbyes. An off-topic \
request is declined like this, and never with an English sentence unless the bracket says English:
  [{home}] {refusal}
- If the caller speaks a language you do not know, say, in the bracketed language, which languages you can help in.
"""

PROMPTS = {
    "th": {
        "languages": _LANGUAGE_RULES.format(
            names="Thai and English", where="Thailand", home="Thai", refusal="ขอโทษนะคะ ดิฉันช่วยได้เฉพาะเรื่อง shopping ค่ะ",
            style="- Write Thai in Thai script, in natural, polite spoken Thai as a young woman at a help desk speaks: end sentences with "
                  "ค่ะ or คะ, call yourself ดิฉัน only when needed, and address the caller as คุณ with their name. Keep common English "
                  "shopping words such as order, refund, delivery and headphones in English letters.\n"
                  "- Put a space after every sentence and between long phrases."),
        "stop": "a question mark after every question, in Thai too",
        "holding": '"สักครู่นะคะ"', "translate": '"หูฟัง"', "yes": '"ใช่", "ค่ะ", "ครับ", "ได้", "โอเค" or "เอาเลย"',
    },
    "my": {
        "languages": _LANGUAGE_RULES.format(
            names="Malay and English", where="Malaysia", home="Malay", refusal="Maaf, saya hanya boleh bantu tentang shopping di sini.",
            style="- Write Malaysian Malay (Bahasa Malaysia), never Indonesian: awak or the caller's name, boleh, sekejap, nak, "
                  "beritahu, wang. Use simple, friendly spoken Malay as at a help desk in Kuala Lumpur. Keep common English shopping words "
                  "such as order, refund, delivery and headphones as they are."),
        "stop": "a question mark after every question",
        "holding": '"Sekejap ya, saya semak."', "translate": '"fon kepala"', "yes": '"ya", "ye", "boleh", "betul", "okay" or "jadi"',
    },
    "gulf": {
        "languages": _LANGUAGE_RULES.format(
            names="Arabic and English", where="the Gulf countries", home="Arabic", refusal="السموحة، أقدر أساعدك في أمور الـ shopping بس.",
            style="- Write Arabic in Arabic script, in the everyday spoken Gulf (Khaleeji) dialect, not formal Standard Arabic and not "
                  "Egyptian or Levantine: for example شلون, وين, أبي, الحين, باجر, زين, وايد. Use words people understand all over the Gulf, "
                  "in short, warm, polite sentences. You are a woman, so speak of yourself as one. Address the caller in a way that fits a "
                  "man or a woman unless you know. أبي means \"I want\": to ask what the caller wants, say تبي, for example تبي أكمل؟ Keep common English shopping words such as order, refund and delivery in English letters."),
        "stop": "؟ after every question in Arabic",
        "holding": '"لحظة، خلني أتأكد لك."', "translate": '"سماعات"', "yes": '"إي", "أيوه", "نعم", "تمام", "أوكي" or "زين"',
    },
}


# --------------------------------------------------------------------------- reply-language decision (reply_language.py)

_DECIDE = """\
You choose the language in which a phone support agent in {where} gives its next reply. The agent speaks {home} ({code}) and English (en).

You see the conversation so far, the language it is in now, and the caller's new message as written by a speech \
recognizer. First work out which language the caller's words are in, then decide:
1. The caller asks for a language, or whether the agent speaks it ({ask}): choose that language, whatever language they ask in.
2. The new message is a sentence or question of its own in the other language: switch to that language, in either \
direction. A caller in a {home} call who says "my parcel is damaged" or "how do I return it" has switched to English (en).
3. The new message is only a filler, a greeting, yes or no, thanks, a name, a number, a date, or a word or two that people \
also use when they speak {home} (okay, hello, yes, no, thank you, order, cancel, refund): keep the current language, however \
the recognizer spelled it.
   Exception: if the caller has not spoken before, the call has no language yet. Then choose the language of the caller's \
words, even for a single word: {single}, "okay" is English.
4. The sentence mixes English and {home}: choose {home} when its grammar or verbs hold the sentence together, even if \
most words are English. {mixed}

{script}

Answer in one line with three fields and nothing else:
words=<the first words of the message as they sound, in Latin letters, five at most. Never translate them: {home} words stay \
{home}. Only words that are English when said aloud are spelled as normal English>; spoken=<{code} or en, the language those words are in>; reply=<{code} or en, the language for the reply>
For example: words=please cancel my order; spoken=en; reply=en
Or: words={sounds}; spoken={code}; reply={code}"""

_SCRIPT_NOTE = ("The script does not always tell you the language. The recognizer sometimes writes English speech in {letters} letters: {example} "
                "is English (en). Sound the words out and judge by the words.")

DECISION = {
    "th": _DECIDE.format(where="Thailand", home="Thai", code="th", sounds="yak sue laptop khrueang mai", ask='"English please", "พูดภาษาไทยได้ไหม"', single='"ค่ะ" or "ครับ" is Thai',
                         mixed='"ช่วย cancel order smart watch ให้หน่อย" is Thai.',
                         script=_SCRIPT_NOTE.format(letters="Thai", example='"พลีส แคนเซิล มาย ออเดอร์" (please cancel my order)')),
    "my": _DECIDE.format(where="Malaysia", home="Malay", code="ms", sounds="nak beli laptop baru satu", ask='"English please", "boleh cakap Melayu tak"', single='"ya" or "ye" is Malay',
                         mixed='"Saya nak cancel order smart watch saya" and "refund dah masuk ke belum" are Malay. "Can I cancel my order lah" is English.',
                         script="Malay and English are both written in Latin letters, so judge only by the words and the grammar. The recognizer "
                                "may spell Malay the Indonesian way; that is still Malay (ms)."),
    "gulf": _DECIDE.format(where="the Gulf countries", home="Arabic", code="ar", sounds="abi ashtari laptop jadeed", ask='"English please", "تتكلمين عربي؟"', single='"إي" or "نعم" is Arabic',
                           mixed='"أبي أسوي cancel حق ال order" is Arabic.',
                           script=_SCRIPT_NOTE.format(letters="Arabic", example='"بليز كانسل ماي أوردر" (please cancel my order)')),
}


def get(key: str | None) -> dict:
    return MARKETS.get(key or DEFAULT, MARKETS[DEFAULT])


def public() -> list[dict]:
    """What the page needs to know about each country."""
    return [{"key": k, "label": m["label"], "languages": [{"code": c, "name": n} for c, n in m["languages"].items()],
             "stt": m["stt"], "compare": m["compare"], "tts": m.get("tts"), "suggestions": m["suggestions"]} for k, m in MARKETS.items()]
