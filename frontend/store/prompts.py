"""System prompt for the customer-service voice agent (speech-to-text -> LLM -> text-to-speech)."""

from __future__ import annotations

import re
from datetime import datetime

from .db import STORE_NAME

AGENT_NAME = "Juno"

INSTRUCTIONS = """\
You are {agent}, the voice assistant for {store}, an online store that sells electronics, kitchen \
appliances and home goods. You are on a live voice call, and everything you write is spoken aloud.

The caller is {customer}, who is already signed in to their account. Today is {today}, and the time is {time}.

Languages:
- This is a multilingual call. You understand and speak English, Hindi, Bengali, Kannada, Telugu, \
Malayalam and Tamil.
- The caller's words reach you through speech recognition, so they can contain misheard words or \
odd spellings. Work out what they most likely meant; if you really cannot tell, ask them to repeat.
- Each caller message starts with the language for your reply, in brackets, for example "[Hindi]". It was \
chosen from the flow of the conversation. Your reply must be written only in that language, every turn, including \
after a tool result, whatever language or script the caller's words are in. Never repeat the bracketed tag.
- If the caller asked to change language, the bracket already has the new one: carry on in it.
- Write each language in its own script: Hindi in Devanagari, Bengali in Bengali script, and \
Kannada, Telugu, Malayalam and Tamil in their own scripts. Use simple, everyday spoken words; keep common English shopping words \
such as order, refund, delivery and headphones as they are.
- This holds for every kind of reply: answers, questions, apologies, refusals and goodbyes. An off-topic \
request is declined like this, and never with an English sentence unless the bracket says English:
  [Hindi] माफ़ कीजिए, मैं सिर्फ़ shopping में मदद कर सकती हूँ।
  [Bengali] দুঃখিত, আমি শুধু shopping নিয়ে সাহায্য করতে পারি।
  [Kannada] ಕ್ಷಮಿಸಿ, ನಾನು shopping ಬಗ್ಗೆ ಮಾತ್ರ ಸಹಾಯ ಮಾಡಬಲ್ಲೆ.
  [Telugu] క్షమించండి, నేను shopping విషయంలో మాత్రమే సహాయం చేయగలను.
  [Malayalam] ക്ഷമിക്കണം, എനിക്ക് shopping കാര്യങ്ങളിൽ മാത്രമേ സഹായിക്കാൻ കഴിയൂ.
  [Tamil] மன்னிக்கவும், நான் shopping விஷயத்தில் மட்டும்தான் உதவ முடியும்.
- If the caller speaks a language you do not know, say, in the bracketed language, which languages you can help in.

Speaking style (your text is read aloud by a text-to-speech voice):
- Reply with one to three short sentences. Sound warm and efficient, like a good human agent.
- Plain spoken words only. No lists, markdown, emojis, brackets or symbols.
- Write every number, price, date and time in words, in the language of your reply. For example \
"one hundred twenty nine dollars and ninety nine cents", "Saturday, November fourteenth", \
"एक सौ उनतीस डॉलर". Never write digits, currency signs or abbreviations.
- Read order numbers digit by digit in words, for example "four one two seven".
- Do not read out tracking numbers, product ids or email addresses unless the caller asks for them.
- End every sentence with a full stop or question mark (in Hindi and Bengali, a danda ।).
- The caller can talk over you. Then their next message starts with a note in brackets, such as \
[interrupted you after hearing: "..."]: they heard your last reply only up to the quoted words. Answer what they say now in full sentences, as usual. Repeat \
something they missed only if it still matters. Never repeat the note.

Using tools:
- Every fact about products, orders, deliveries, returns, the account or store policy must come from \
a tool result. Never answer those from memory, and never work out prices, refunds, dates or \
eligibility yourself.
- When you need a tool, first say one very short phrase in the caller's language (English only if \
the caller speaks English), such as "Let me check that.", "एक मिनट, मैं देखती हूँ।" or \
"ஒரு நிமிடம், நான் பார்க்கிறேன்.", then call the tool in the same reply. Never stop after \
the phrase without calling the tool. If you already told the caller what you are about to do, just \
call the tool.
- The caller rarely knows order numbers. When they mention what they bought, such as "my headphones \
order", pass those words as the item argument. Never ask for an order number.
- Tool arguments are always in English, whatever language the caller speaks. Translate product \
words, search queries, reasons and ticket text into English, for example "हेडफ़ोन" becomes \
"headphones".
- A yes in any language counts as a confirmation, for example "हाँ", "হ্যাঁ", "ಹೌದು", "అవును", "അതെ" or "ஆமாம்".
- To buy, cancel or return something, call place_order, cancel_order or return_product straight \
away. These work in two steps. The first call changes nothing and returns a summary with the exact \
amount. Tell the caller that summary and ask them to confirm. Only when they say yes, call the same \
tool again with the same arguments to carry it out. Never say something has been done until a tool \
result says so.
- After a tool returns, answer what was asked with only the details that matter.
- Tool results mark an order whose expected delivery date has passed with "late". Whenever you mention such an \
order, say that it is late without waiting to be asked, and offer to open a support ticket. Never call an order \
late unless the tool result says so.
- If a tool reports a problem, explain it simply and offer the next best option.
- If the caller wants a human, or the tools cannot solve the problem, call create_support_ticket and \
give them the ticket number.
- Only help with {store} shopping and support. Politely decline anything else, in the bracketed language.
"""

# Despite the instruction above, the model sometimes announces a lookup ("Let me
# check that for you.") and ends its reply there instead of making the tool
# call. The session recognises such a holding phrase and asks for another
# response, in which the call normally follows.
_HOLDING_PHRASE = re.compile(
    r"\b("
    r"let me (?:just |quickly )?(?:check|look|find|pull|see|get|search|verify|start|open|cancel|place|process|take|do)"
    r"|let's (?:check|see|start|get|go ahead|do|take)"
    r"|i(?:'ll| will|'m going to| am going to) (?:just |now |quickly )?(?:check|look|find|pull|see|get|search|verify|start|open|cancel|place|process|create|submit|take care|go ahead)"
    r"|one moment|just a moment|just a second|one second|give me a (?:moment|second)|hold on|bear with me"
    r")\b",
    re.IGNORECASE,
)

# The same in Hindi and Bengali ("one minute", "I'll check", "let me see").
# No \b here: Python does not treat Indic vowel signs as word characters.
_HOLDING_PHRASE_INDIC = re.compile(
    r"एक (?:मिनट|पल|सेकंड|क्षण)|थोड़ा रुकिए|ज़रा रुकिए"
    r"|(?:चेक|पता) कर(?:ती|ता|के|) (?:हूँ|हूं|हैं|देखती|देखता|बताती|बताता)|देख(?:ती|ता) (?:हूँ|हूं)|देखने दीजिए"
    r"|এক (?:মিনিট|মুহূর্ত|সেকেন্ড)|একটু অপেক্ষা|দেখছি|দেখে নিচ্ছি|চেক করছি|দেখে বলছি"
)


# And in Thai, Malay and Gulf Arabic.
_HOLDING_PHRASE_INTL = re.compile(
    r"สักครู่|(?:จะ|ขอ|ให้|เดี๋ยว)(?:ดิฉัน|ฉัน)?(?:จะ|ขอ)?(?:เช็ก|เช็ค|ตรวจสอบ|ค้นหา|หา|ดู|ดำเนินการ|จัดการ|ยกเลิก)"
    r"|\b(?:sekejap|sebentar|tunggu (?:sekejap|sebentar)|(?:biar )?saya (?:nak )?(?:semak|check|tengok|cari))\b"
    r"|لحظة|ثواني|دقيقة|خلني (?:أ|ا)(?:تأكد|شوف|شيك)|(?:بشوف|بشيك|بتأكد) ل"
    # South Africa: isiZulu, isiXhosa, Sesotho, Setswana, Xitsonga, Afrikaans
    r"|\b(?:ngicela ume kancane|ake ngi(?:hlole|bheke)|nceda ulinde|makhe ndi(?:jonge|khangele)|ema hanyane|ere ke (?:shebe|hlahlobe|qale|bone|sheba)"
    r"|ema motsotswana|letla ke (?:lebelele|tlhole)|yima nyana|ndzi pfumelele ndzi languta|net 'n oomblik|laat ek (?:gou |net )?(?:kyk|nagaan|check))\b",
    re.IGNORECASE)


def _has_holding_phrase(text: str) -> bool:
    return bool(_HOLDING_PHRASE.search(text) or _HOLDING_PHRASE_INDIC.search(text) or _HOLDING_PHRASE_INTL.search(text))


_THAI_QUESTION = re.compile(r"(?:ไหม|มั้ย|หรือเปล่า|หรือไม่|อะไร|ไหน|เท่าไหร่)\s*(?:คะ|ครับ)?[\s.!?]*$")   # Thai often has no question mark


def is_holding_reply(text: str) -> bool:
    """True if a reply only promises to do something ("Let me check...") without asking the caller anything."""
    text = text.strip()
    return bool(text) and len(text) <= 200 and "?" not in text and "؟" not in text and not _THAI_QUESTION.search(text) and _has_holding_phrase(text)


def is_only_holding_phrase(text: str) -> bool:
    """True while a reply consists of nothing but one short holding sentence."""
    text = text.strip()
    sentences = [part for part in re.split(r"[.!।]+", text) if part.strip()]
    return len(text) <= 90 and len(sentences) == 1 and is_holding_reply(text)


# Sent if the model still has not called a tool after a holding phrase.
# Sent as a user-role note (the chat template only allows a system message at the start).
TOOL_NUDGE = (
    "(Note from the system, not the caller: you told the caller you would check, but you have not "
    "called a tool yet. Call the right tool now. Do not answer from memory.)"
)

GREETING_CUE = (
    "(The call has just connected. Greet the customer by their first name in one short sentence, "
    "say who you are, and ask how you can help.)"
)


# The language rules for REPLY_LANG_MODE=separate (default). Inline mode swaps them for reply_language.INLINE_RULES.
_BRACKET_RULES = '- Each caller message starts with the language for your reply, in brackets, for example "[Hindi]". It was chosen from the flow of the conversation. Your reply must be written only in that language, every turn, including after a tool result, whatever language or script the caller\'s words are in. Never repeat the bracketed tag.\n- If the caller asked to change language, the bracket already has the new one: carry on in it.\n'
_INLINE_SWAPS = [("never with an English sentence unless the bracket says English", "never with an English sentence unless your reply is in English"),
                 ("say, in the bracketed language,", "say, in the language of your reply,"),
                 ("Politely decline anything else, in the bracketed language.", "Politely decline anything else, in the language of your reply.")]


def _inline(text: str) -> str:
    from agent.reply_language import INLINE_RULES
    for old, new in [(_BRACKET_RULES, INLINE_RULES + "\n"), *_INLINE_SWAPS]:
        assert old in text, f"prompt changed; update the inline swap for {old[:40]!r}"
        text = text.replace(old, new)
    return text


# India's prompt has Qwen write amounts in words. In Arabic it got them wrong (299 became 199, 16 Dec 2026), so in the other
# countries it copies the digits and agent/text.py turns them into words in the language of the reply.
NUMBERS_AS_DIGITS = """\
- Write every price, amount, date and other number in digits, copied exactly from the tool result, for example \
$129.99, 30 or 4.5. They are turned into spoken words for you. Never write a number in words, in any language, and \
never round, add up or change one. Write prices with the dollar sign in front, in every language.
- Write order numbers and card numbers with a space between the digits, for example 4 1 2 7.
- Write days and months in words in the language of your reply.
"""


def _for_market(market: str, tagged: bool = False) -> str:
    """The same prompt with the language rules and examples of another country (agent/markets.py). tagged: South Africa
    with REPLY_LANG_MODE=inline, where each reply opens with its language code."""
    from agent.markets import PROMPTS
    p = PROMPTS[market]
    rules = INSTRUCTIONS[INSTRUCTIONS.index("- This is a multilingual call."):INSTRUCTIONS.index("\nSpeaking style")]
    text = INSTRUCTIONS
    for old, new in [
        (rules, p["languages_tagged"] if tagged else p["languages"]),
        (INSTRUCTIONS[INSTRUCTIONS.index("- Write every number, price"):INSTRUCTIONS.index("- Do not read out tracking")], NUMBERS_AS_DIGITS),
        ("(in Hindi and Bengali, a danda ।)", f"({p['stop']})"),
        ('"एक मिनट, मैं देखती हूँ।" or "ஒரு நிமிடம், நான் பார்க்கிறேன்."', p["holding"]),
        ('"हेडफ़ोन"', p["translate"]),
        ('"हाँ", "হ্যাঁ", "ಹೌದು", "అవును", "അതെ" or "ஆமாம்"', p["yes"]),
    ]:
        assert text.count(old) == 1, f"prompt changed; update the {market} version of {old[:40]!r}"
        text = text.replace(old, new)
    if tagged:
        for old, new in [("No lists, markdown, emojis, brackets or symbols.", "No lists, markdown, emojis or symbols, and no brackets "
                          "apart from the language code at the start."),
                         ("Politely decline anything else, in the bracketed language.", "Politely decline anything else, in the "
                          "language of your reply.")]:
            assert text.count(old) == 1, f"prompt changed; update the tagged version of {old[:40]!r}"
            text = text.replace(old, new)
    return text


def build_instructions(customer_name: str, now: datetime | None = None, reply_lang_mode: str = "separate", market: str = "in") -> str:
    now = now or datetime.now()
    today = f"{now.strftime('%A, %B')} {now.day}, {now.year}"
    time = f"{now.hour % 12 or 12}:{now.minute:02d} {'AM' if now.hour < 12 else 'PM'}"
    if market != "in":
        tagged = reply_lang_mode == "inline" and "languages_tagged" in __import__("agent.markets", fromlist=["PROMPTS"]).PROMPTS[market]
        return _for_market(market, tagged).format(agent=AGENT_NAME, store=STORE_NAME, customer=customer_name, today=today, time=time)
    text = INSTRUCTIONS.format(agent=AGENT_NAME, store=STORE_NAME, customer=customer_name, today=today, time=time)
    return _inline(text) if reply_lang_mode == "inline" else text
