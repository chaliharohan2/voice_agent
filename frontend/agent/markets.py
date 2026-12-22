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

# REPLY_LANG_MODE=inline in South Africa (22 Dec 2026): no separate language call. The rules of the decision prompt move into
# the main prompt, and Qwen opens each reply with the code of its language, which the agent reads and removes (session.py).
# The African languages and English share Latin letters, so the language cannot be read from the script as in India.
_LANGUAGE_RULES_TAGGED = """\
- You understand and speak {names}, for callers in {where}.
- The caller's words reach you through speech recognition, so they can contain misheard words or \
odd spellings. Work out what they most likely meant; if you really cannot tell, ask them to repeat.
- Each caller message starts with the language the call has been in so far, in brackets, for example \
"[so far: {home}]", or "[so far: none yet]" on the caller's first message, and a reminder to begin your reply with its \
language code. Never repeat either.
- Reply in the language of the caller's latest message, decided like this:
  1. The caller asks for a language, or whether you speak it ({ask}): reply in that language.
  2. A sentence or question of their own in the other language switches the language, in either direction. In a \
{home} call, "my parcel is damaged" or "how do I return it" is English, so the reply is in English.
  3. Only a filler, a greeting, yes or no, thanks, a name, a number, a date, or a word or two that people also use \
when they speak {home} (okay, hello, yes, no, thank you, order, cancel, refund): keep the language so far, however it \
is spelled. On the caller's first message the call has no language yet: use the language of their words, even for a \
single word: {single}, "okay" is English.
  4. A sentence that mixes English and {home}: reply in {home} when its grammar or verbs hold the sentence together, \
even if most words are English. {mixed}
- {home} and English are both written in Latin letters, so judge only by the words and the grammar. English words \
with a {home} prefix or ending (such as i-order, ama-headphones) are part of a {home} sentence.
- Start every reply with the code of its language in square brackets: [{code}] for {home}, [en] for English, then \
the reply, for example "[{code}] ...". Write the code again at the start of your reply after a tool result. It is \
never read out, and it is the only bracket you ever write.
- Keep one language for the whole reply, including after a tool result.
{style}
- This holds for every kind of reply: answers, questions, apologies, refusals and goodbyes. An off-topic \
request is declined like this, and never with an English sentence unless the reply is in English:
  [{code}] {refusal}
- If the caller speaks a language you do not know, say, in the language so far, which languages you can help in.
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


# --------------------------------------------------------------------------- South Africa (from 17 Dec 2026)
# One country on the page; the caller's language is picked for each call (user decision: no auto-detect among the South
# African languages). Each pick is a market of its own, "za-zu" and so on, that works like Thailand: that language and
# English, with switching between the two. Tshivenda and isiNdebele are left out: no open voice model speaks them.
# All wording was written by Claude and needs a native speaker's review. Amounts are written as digits by the LLM and
# spoken in English words (as most South Africans say prices), except in Afrikaans, which has its own number words.

ZA_LANGUAGES = {"zu": "isiZulu", "xh": "isiXhosa", "st": "Sesotho", "tn": "Setswana", "ts": "Xitsonga", "af": "Afrikaans", "en": "English"}

_ZA = {
    "zu": {
        "greeting": "Sawubona {first}, ngingu-{agent} wase-{store}. Ngingakusiza ngani namuhla?",
        "holding": ["Ngicela ume kancane.", "Ake ngihlole lokho."],
        "not_heard": "Uxolo, angikuzwanga kahle. Ungaphinda futhi?",
        "suggestions": ["“Ama-headphones ami asekuphi?”  (Where is my headphones order?)",
                        "“Ngifuna ukubuyisa i-air fryer, ifike ilimele.”  (I want to return the air fryer, it arrived damaged.)",
                        "“Ninayo i-robot vacuum? … Kulungile, ngi-oda eyodwa.”  (Do you have a robot vacuum? … Okay, order one.)",
                        "“Ngicela ukhansele i-order yami ye-smart watch.”  (Cancel my smart watch order.)"],
        "refusal": "Uxolo, ngingakusiza ezindabeni ze-shopping kuphela.",
        "style": "everyday spoken isiZulu as people speak it in Durban and Johannesburg, not the formal written style",
        "prefix": "i-order, ama-headphones", "yes": '"yebo", "kulungile", "ngiyavuma" or "okay"', "translate": '"ama-headphones"',
        "sounds": "ngifuna uku-oda i-laptop", "ask": '"ungakhuluma isiZulu?"', "single": '"yebo" is isiZulu',
        "mixed": '"Ngicela ukhansele i-order yami ye-smart watch" is isiZulu.',
    },
    "xh": {
        "greeting": "Molo {first}, ndingu-{agent} wase-{store}. Ndingakunceda ngantoni namhlanje?",
        "holding": ["Nceda ulinde kancinci.", "Makhe ndijonge."],
        "not_heard": "Uxolo, andikuvanga kakuhle. Ungaphinda kwakhona?",
        "suggestions": ["“Iphi i-order yam ye-headphones?”  (Where is my headphones order?)",
                        "“Ndifuna ukubuyisa i-air fryer, ifike yonakele.”  (I want to return the air fryer, it arrived damaged.)",
                        "“Ninayo i-robot vacuum? … Kulungile, ndi-odela enye.”  (Do you have a robot vacuum? … Okay, order one.)",
                        "“Nceda urhoxise i-order yam ye-smart watch.”  (Cancel my smart watch order.)"],
        "refusal": "Uxolo, ndingakunceda kwimicimbi ye-shopping kuphela.",
        "style": "everyday spoken isiXhosa as people speak it in the Eastern Cape and Cape Town, not the formal written style",
        "prefix": "i-order, ii-headphones", "yes": '"ewe", "kulungile", "ndiyavuma" or "okay"', "translate": '"ii-headphones"',
        "sounds": "ndifuna uku-odola i-laptop", "ask": '"uyasithetha isiXhosa?"', "single": '"ewe" is isiXhosa',
        "mixed": '"Nceda urhoxise i-order yam ye-smart watch" is isiXhosa.',
    },
    "st": {
        "greeting": "Dumela {first}, ke {agent} wa {store}. Nka o thusa ka eng kajeno?",
        "holding": ["Ema hanyane ka kopo.", "Ere ke shebe."],
        "not_heard": "Tshwarelo, ha ke a o utlwa hantle. O ka pheta hape?",
        "suggestions": ["“Order ya ka ya di-headphones e kae?”  (Where is my headphones order?)",
                        "“Ke batla ho kgutlisa air fryer, e fihlile e senyehile.”  (I want to return the air fryer, it arrived damaged.)",
                        "“Le na le robot vacuum? … Ho lokile, odara e le nngwe.”  (Do you have a robot vacuum? … Okay, order one.)",
                        "“Ka kopo hlakola order ya ka ya smart watch.”  (Cancel my smart watch order.)"],
        "refusal": "Tshwarelo, nka o thusa feela ka tsa shopping.",
        "style": "everyday spoken Sesotho (Southern Sotho, as in Lesotho and the Free State), not Setswana or Sepedi",
        "prefix": "order, di-headphones", "yes": '"e", "ee", "ho lokile" or "okay"', "translate": '"di-headphones"',
        "sounds": "ke batla ho odara laptop", "ask": '"o bua Sesotho?"', "single": '"ee" is Sesotho',
        "mixed": '"Ka kopo hlakola order ya ka ya smart watch" is Sesotho.',
    },
    "tn": {
        "greeting": "Dumela {first}, ke {agent} wa {store}. Nka go thusa ka eng gompieno?",
        "holding": ["Ema motsotswana.", "Letla ke lebelele."],
        "not_heard": "Intshwarele, ga ke a go utlwa sentle. A o ka boeletsa?",
        "suggestions": ["“Di-headphones tsa me di kae?”  (Where is my headphones order?)",
                        "“Ke batla go busa air fryer, e fitlhile e senyegile.”  (I want to return the air fryer, it arrived damaged.)",
                        "“A lo na le robot vacuum? … Go siame, odara e le nngwe.”  (Do you have a robot vacuum? … Okay, order one.)",
                        "“Tsweetswee khansela order ya me ya smart watch.”  (Cancel my smart watch order.)"],
        "refusal": "Intshwarele, nka go thusa fela ka dilo tsa shopping.",
        "style": "everyday spoken Setswana as in North West and Botswana, not Sesotho or Sepedi",
        "prefix": "order, di-headphones", "yes": '"ee", "go siame" or "okay"', "translate": '"di-headphones"',
        "sounds": "ke batla go odara laptop", "ask": '"a o bua Setswana?"', "single": '"ee" is Setswana',
        "mixed": '"Tsweetswee khansela order ya me ya smart watch" is Setswana.',
    },
    "ts": {
        "greeting": "Avuxeni {first}, hi mina {agent} wa {store}. Ndzi nga ku pfuna hi yini namuntlha?",
        "holding": ["Yima nyana.", "Ndzi pfumelele ndzi languta."],
        "not_heard": "Ndzi khomele, a ndzi ku twanga kahle. U nga phindha?",
        "suggestions": ["“Ti-headphones ta mina ti kwihi?”  (Where is my headphones order?)",
                        "“Ndzi lava ku tlherisela air fryer, yi fike yi onhakile.”  (I want to return the air fryer, it arrived damaged.)",
                        "“Xana mi na robot vacuum? … Swi lulamile, ndzi oda yin'we.”  (Do you have a robot vacuum? … Okay, order one.)",
                        "“Ndzi kombela u khansela order ya mina ya smart watch.”  (Cancel my smart watch order.)"],
        "refusal": "Ndzi khomele, ndzi nga ku pfuna ntsena hi timhaka ta shopping.",
        "style": "everyday spoken Xitsonga as in Limpopo and Mpumalanga",
        "prefix": "order, ti-headphones", "yes": '"ina", "swi lulamile" or "okay"', "translate": '"ti-headphones"',
        "sounds": "ndzi lava ku oda laptop", "ask": '"xana u vulavula Xitsonga?"', "single": '"ina" is Xitsonga',
        "mixed": '"Ndzi kombela u khansela order ya mina ya smart watch" is Xitsonga.',
    },
    "af": {
        "greeting": "Hallo {first}, dis {agent} van {store}. Hoe kan ek jou vandag help?",
        "holding": ["Net 'n oomblik.", "Laat ek gou kyk."],
        "not_heard": "Jammer, ek het jou nie mooi gehoor nie. Kan jy dit asseblief herhaal?",
        "suggestions": ["“Waar is my headphones-bestelling?”  (Where is my headphones order?)",
                        "“Ek wil die air fryer terugstuur, dit het beskadig aangekom.”  (I want to return the air fryer, it arrived damaged.)",
                        "“Het julle 'n robot vacuum? … Okay, bestel een.”  (Do you have a robot vacuum? … Okay, order one.)",
                        "“Kanselleer asseblief my smart watch-bestelling.”  (Cancel my smart watch order.)"],
        "refusal": "Jammer, ek kan net met shopping help.",
        "style": "everyday South African Afrikaans, friendly and informal (jy, jou), never Dutch spelling or words",
        "prefix": None, "yes": '"ja", "reg so", "seker" or "okay"', "translate": '"oorfone"',
        "sounds": "ek wil 'n laptop bestel", "ask": '"praat jy Afrikaans?"', "single": '"ja" is Afrikaans',
        "mixed": '"Kanselleer asseblief my smart watch order" is Afrikaans.',
    },
}

_ZA_STYLE = ("- Write {name} in {style}. Be short, warm and polite, as at a help desk, and address the caller by name. Keep common "
             "English shopping words such as order, refund, delivery and headphones in English{prefix}.\n"
             "- Write prices as the prompt says; they are read out in {numbers}.")

# Default models per call language: (speech-to-text, side by side, voice). The user's choice of 18 Dec 2026, after
# results/intl/za/report.md: Phase 6 where it was best on our call audio, the best read-speech model elsewhere; the voice
# the speech models understood best (OmniVoice), and the single-language voices for the two languages only they speak.
ZA_DEFAULTS = {"zu": ("phase6", "sunflower", "omnivoice"), "xh": ("phase6", "sunflower", "omnivoice"),
               "st": ("sunflower", "phase6", "vits"), "tn": ("sunflower", "phase6", "omnivoice"),
               "ts": ("dsfsi_tso", "phase6", "vits"), "af": ("sunflower", "fluister", "omnivoice"),
               "en": ("phase6", "sunflower", "omnivoice")}

for _code, _name in ZA_LANGUAGES.items():
    _key = f"za-{_code}"
    if _code == "en":
        MARKETS[_key] = {"label": "South Africa", "group": "za", "home": "en", "latin": "en", "languages": {"en": "English"},
                         "stt": ZA_DEFAULTS["en"][0], "compare": ZA_DEFAULTS["en"][1], "tts": ZA_DEFAULTS["en"][2],
                         "suggestions": ["“Where is my headphones order?”", "“I want to return the air fryer, it arrived damaged.”",
                                         "“Do you have a robot vacuum? … Okay, order one.”", "“Cancel my smart watch order.”", "“What’s your return policy?”"],
                         "greeting": {"en": ENGLISH_GREETING}, "holding": {"en": ENGLISH_HOLDING}, "not_heard": {"en": ENGLISH_NOT_HEARD}}
        PROMPTS[_key] = {"languages": _LANGUAGE_RULES.format(
            names="English", where="South Africa", home="English", refusal="Sorry, I can only help with shopping here.",
            style="- Use friendly, plain South African English."),
            "stop": "a question mark after every question", "holding": '"Let me check that."', "translate": '"earphones"', "yes": '"yes", "yebo", "ja" or "sure"'}
        continue
    z = _ZA[_code]
    MARKETS[_key] = {
        "label": "South Africa", "group": "za", "home": _code, "latin": None, "languages": {_code: _name, "en": "English"},
        "stt": ZA_DEFAULTS[_code][0], "compare": ZA_DEFAULTS[_code][1], "tts": ZA_DEFAULTS[_code][2],
        "suggestions": z["suggestions"] + ["“What’s your return policy?”"],
        "greeting": {_code: z["greeting"], "en": ENGLISH_GREETING},
        "holding": {_code: z["holding"], "en": ENGLISH_HOLDING},
        "not_heard": {_code: z["not_heard"], "en": ENGLISH_NOT_HEARD},
    }
    PROMPTS[_key] = {
        "languages": _LANGUAGE_RULES.format(
            names=f"{_name} and English", where="South Africa", home=_name, refusal=z["refusal"],
            style=_ZA_STYLE.format(name=_name, style=z["style"], numbers="Afrikaans" if _code == "af" else "English, as South Africans usually say them",
                                   prefix=f", with the usual {_name} prefix and a hyphen where people write one, for example {z['prefix']}" if z["prefix"] else "")),
        "stop": "a question mark after every question",
        "holding": f'"{z["holding"][1]}"', "translate": z["translate"], "yes": z["yes"],
    }
    PROMPTS[_key]["languages_tagged"] = _LANGUAGE_RULES_TAGGED.format(
        names=f"{_name} and English", where="South Africa", home=_name, code=_code, refusal=z["refusal"],
        ask=f'"English please", {z["ask"]}', single=z["single"], mixed=z["mixed"],
        style=PROMPTS[_key]["languages"][PROMPTS[_key]["languages"].index("- Write "):PROMPTS[_key]["languages"].index("- This holds")].rstrip())
    DECISION[_key] = _DECIDE.format(
        where="South Africa", home=_name, code=_code, sounds=z["sounds"], ask=f'"English please", {z["ask"]}', single=z["single"], mixed=z["mixed"],
        script=f"{_name} and English are both written in Latin letters, so judge only by the words and the grammar. English words with a "
               f"{_name} prefix or ending (such as i-order, di-headphones) are part of a {_name} sentence.")


def get(key: str | None) -> dict:
    return MARKETS.get(key or DEFAULT, MARKETS[DEFAULT])


def public() -> list[dict]:
    """What the page needs to know about each country. South Africa comes as one entry per call language, with the same group."""
    return [{"key": k, "label": m["label"], "group": m.get("group"), "home": m["home"],
             "languages": [{"code": c, "name": n} for c, n in m["languages"].items()],
             "stt": m["stt"], "compare": m["compare"], "tts": m.get("tts"), "suggestions": m["suggestions"]} for k, m in MARKETS.items()]
