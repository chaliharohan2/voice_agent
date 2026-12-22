"""One live voice conversation, as a speech-to-text -> LLM -> text-to-speech cascade.

    client mic PCM ─► resample ─► VAD / turn detection ─► utterance
        ─► the selected STT test server (stt_models.py)      transcript (+ a second model, side by side)
        ─► reply language: Qwen decides (reply_language.py)
        ─► Qwen3.8-27B (vLLM, remote), streamed, with tools   text deltas, tool calls ─► store tools
        ─► sentence splitter ─► Indic Parler-TTS (local)      PCM chunks ─► client speaker

Speech starts as soon as the first sentence of the reply exists; the rest of
the reply is synthesised while that sentence plays. If the caller talks over
the agent, everything in flight is cancelled and the conversation history keeps
only the part of the reply the caller actually heard.

The client protocol is the same as the Qwen3-Omni agent's (README, "WebSocket API").
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import re
import time
import wave
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
import soxr
from fastapi import WebSocket, WebSocketDisconnect

from store import db
from store.prompts import AGENT_NAME, TOOL_NUDGE, build_instructions, is_holding_reply
from store.db import STORE_NAME
from store.tools import TOOL_SCHEMAS, WRITE_TOOLS, StoreTools, account_snapshot

from tts_server.voices import SPEAKER_LANGUAGE

from . import markets, reply_language, stt_models, tts_models
from .config import Settings
from .session_log import SessionLog
from .text import LANGUAGES, SentenceSplitter, normalize_for_market, normalize_for_speech, script_language, voice_for
from .vad import SAMPLE_RATE as VAD_RATE
from .vad import SileroVAD, TurnDetector

logger = logging.getLogger("voice_agent.session")

OUTPUT_RATE = 24_000          # PCM sent to the client
MAX_TOOL_ROUNDS = 6           # tool calls allowed in a row before we force a spoken answer
# South Africa, REPLY_LANG_MODE=inline: each reply opens with its language code, "[zu] ..." (agent/markets.py).
_TAG = re.compile(r"\[\s*([A-Za-z]{2})\s*\]\s*")
_BRACKETS = re.compile(r"\[[^\]\n]{0,10}\]\s*")   # codes as spoken text would contain them, "[zu]", also mangled ("[i-xh]")
_ENGLISH = set("""the an you your yours you're you'll you've we we're we'll we've our us me my mine i'm i'll i've i'd it it's its
is are was were be been being will won't can can't could would should shall may might must to of for in on at with and or but
not no yes this that that's these those there there's here here's have has had do does did don't doesn't didn't please thank
thanks sorry let let's check help what what's when where how which who why from by about today tomorrow yesterday just also
any all anything else something nothing more some other than then now again still very much many so if as up out over
okay ok sure great perfect fine alright right good nice welcome bye goodbye hello hi done certainly absolutely course
happy glad day days order orders return returns refund item items delivery delivered shipping account policy within full
free get got give make see know need want like look looking find found am he she they them their his her one two three
four five six seven eight nine ten thirty""".split())     # not "into" (isiZulu/isiXhosa "thing") nor "i"/"a" alone
_WORD = re.compile(r"[A-Za-z][A-Za-z']*(?:-[A-Za-z']+)*")


def _words_language(text: str, home: str) -> str | None:
    """The language of a reply's text when Qwen wrote no code, and of each sentence for its voice: "en", the home
    language, or None when there is too little to tell. English counts common English words; the home language
    counts vowel-final words of 4+ letters and hyphenated loanwords (i-order, ama-headphones). Capitalised words
    after the first (names, products) are left out. Checked on every reply of the 22 Dec RTX runs (1528, 1622)."""
    en = home_words = 0
    for k, t in enumerate(_WORD.findall(text.replace("\u2019", "'"))):
        w = t.lower()
        if k > 0 and t[0].isupper() and not (w == "i" or w.startswith("i'")):
            continue
        if "-" in w:
            home_words += 1
        elif w in _ENGLISH or w == "i" or w.startswith("i'"):
            en += 1
        elif len(w) >= 4 and w[-1] in "aeiou":
            home_words += 1
    if en and en >= 2 * home_words:
        return "en"
    if home_words and home_words >= 2 * en:
        return home
    return None


_TAG_START = re.compile(r"\[?\s*[A-Za-z]{0,2}\s*")     # what the start of a code looks like before it is complete
MAX_CONTINUATIONS = 1         # times per turn we push the model on after a bare "Let me check..."
PLAYBACK_TAIL_S = 0.5         # in half-duplex mode, keep the mic closed this long after playback

# Chat Completions wants {"type": "function", "function": {...}}; the store
# describes its tools in the flat Realtime format.
CHAT_TOOLS = [
    {"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}} for tool in TOOL_SCHEMAS
]

# Short phrases in each language. The Indic ones should get a native speaker's review.
HOLDING_PHRASES = {
    "en": ["One moment, please.", "Let me check that for you."],
    "hi": ["एक मिनट, मैं देखती हूँ।"],
    "bn": ["এক মিনিট, আমি দেখছি।"],
    "kn": ["ಒಂದು ನಿಮಿಷ, ನಾನು ನೋಡುತ್ತೇನೆ."],
    "te": ["ఒక్క నిమిషం, నేను చూస్తాను."],
    "ml": ["ഒരു നിമിഷം, ഞാൻ നോക്കട്ടെ."],
    "ta": ["ஒரு நிமிடம், நான் பார்க்கிறேன்."],
}
NEUTRAL_HOLDING = {"en": "One moment, please."}

GREETINGS = {
    "en": "Hi {first}, this is {agent} from {store}. How can I help you today?",
    "hi": "नमस्ते {first} जी, मैं {store} से {agent} बोल रही हूँ। मैं आपकी क्या मदद कर सकती हूँ?",
    "bn": "নমস্কার {first}, আমি {store} থেকে {agent} বলছি। আমি আপনাকে কীভাবে সাহায্য করতে পারি?",
    "kn": "ನಮಸ್ಕಾರ {first}, ನಾನು {store} ಇಂದ {agent} ಮಾತನಾಡುತ್ತಿದ್ದೇನೆ. ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಬಹುದು?",
    "te": "నమస్కారం {first} గారు, నేను {store} నుండి {agent} మాట్లాడుతున్నాను. నేను మీకు ఎలా సహాయం చేయగలను?",
    "ml": "നമസ്കാരം {first}, ഞാൻ {store}-ൽ നിന്ന് {agent} ആണ് സംസാരിക്കുന്നത്. ഞാൻ നിങ്ങളെ എങ്ങനെ സഹായിക്കാം?",
    "ta": "வணக்கம் {first}, நான் {store}-இலிருந்து {agent} பேசுகிறேன். நான் உங்களுக்கு எப்படி உதவ முடியும்?",
}

class STTBusy(Exception):
    """The STT server was busy (503), too slow (504 or our timeout) after the retry: say "sorry, again?" (A2)."""


NOT_HEARD = {
    "en": "Sorry, I didn't catch that. Could you say it again?",
    "hi": "माफ़ कीजिए, मैं ठीक से सुन नहीं पाई। क्या आप फिर से बता सकते हैं?",
    "bn": "দুঃখিত, আমি ঠিক বুঝতে পারিনি। আরেকবার বলবেন?",
    "kn": "ಕ್ಷಮಿಸಿ, ನನಗೆ ಸರಿಯಾಗಿ ಕೇಳಿಸಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೊಮ್ಮೆ ಹೇಳುತ್ತೀರಾ?",
    "te": "క్షమించండి, నాకు సరిగ్గా వినిపించలేదు. దయచేసి మళ్ళీ చెప్పగలరా?",
    "ml": "ക്ഷമിക്കണം, എനിക്ക് ശരിക്കും കേൾക്കാൻ കഴിഞ്ഞില്ല. ഒന്നുകൂടി പറയാമോ?",
    "ta": "மன்னிக்கவும், எனக்கு சரியாகக் கேட்கவில்லை. மீண்டும் ஒருமுறை சொல்ல முடியுமா?",
}

LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "bn": "Bengali", "kn": "Kannada", "te": "Telugu", "ml": "Malayalam", "ta": "Tamil"}
MAX_STT_SAMPLES = 30 * VAD_RATE
_USER_PREFIX = re.compile(r"^(?:\[[A-Za-z]+\] \(Reply only in [A-Za-z]+\.\)|\[so far: [A-Za-z ]+\]) (?:\[interrupted you[^\]]*\] )?")


def _wav_bytes(pcm: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return buf.getvalue()


@dataclass
class Segment:
    """A piece of the reply sent to the TTS, and where its audio sits in the turn."""

    text: str
    message: dict[str, Any]          # the assistant message (in history or pending) it belongs to
    char_start: int                  # span of `text` within message["content"]
    char_end: int
    holding: bool = False            # a filler phrase that is not part of any message
    audio_start_ms: float | None = None
    audio_ms: float = 0.0
    done: bool = False


@dataclass
class Turn:
    """One caller request and everything the assistant does to answer it."""

    id: int
    started_at: float                       # when the caller stopped speaking (or sent text)
    kind: str = "voice"                     # voice | text | greeting
    audio: np.ndarray | None = None         # the caller's speech (voice turns)
    speech_ms: float = 0.0
    user_message: dict[str, Any] | None = None   # the caller's message in history, once added
    note: str | None = None                 # interruption note sent with that message
    tool_rounds: int = 0
    continuations: int = 0
    stt_ms: float | None = None
    language_before: str | None = None      # the call's language before this turn
    decision_ms: float | None = None        # time Qwen took to choose the reply language
    llm_first_token_at: float | None = None
    first_text_at: float | None = None
    first_audio_at: float | None = None
    text: str = ""                          # assistant words so far (all rounds, as shown)
    audio_ms: float = 0.0                   # assistant audio sent to the client in this turn
    audio_started_at: float | None = None
    tool_calls: list[str] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)   # assistant messages created this turn
    speech: asyncio.Queue | None = None     # segments waiting for the TTS (None = end of reply)
    task: asyncio.Task | None = None
    speaker: asyncio.Task | None = None
    finished: bool = False
    reply_language: str | None = None       # inline mode: language read from the script of the reply so far
    reply_language_by: str | None = None    # South Africa inline: "code" (Qwen's code) or "words" (read from the words)


class VoiceSession:
    def __init__(self, ws: WebSocket, settings: Settings, vad: SileroVAD, http: httpx.AsyncClient,
                 llm: httpx.AsyncClient) -> None:
        self.ws = ws
        self.settings = settings
        self.http = http           # local services (Whisper, TTS)
        self.llm = llm             # remote LLM
        self.short_window = False    # SHORT_ANSWER_VAD window open (after a question)
        self.detector = TurnDetector(
            vad,
            threshold=settings.vad_threshold,
            min_speech_ms=settings.vad_min_speech_ms,
            silence_ms=settings.vad_silence_ms,
            refresh_s=settings.vad_refresh_s,
        )
        if db.ensure_seeded(settings.db_path):
            logger.info("store data was from an earlier day; made fresh data")
        self.conn = db.connect(settings.db_path)
        self.customer_id = 1
        self.tools: StoreTools | None = None
        self.messages: list[dict[str, Any]] = []

        self.input_rate = VAD_RATE
        self.resampler: soxr.ResampleStream | None = None
        self.barge_in = True
        self.voice_choice: str | None = None     # a TTS speaker picked by the caller, or None for the language default
        self.voice_description: str | None = None
        self.tts_temperature = settings.tts_temperature
        self.muted = False
        self._voice_warned: int | None = None             # the turn told that the loaded voice cannot speak its language
        self._voice_said: tuple | None = None            # (turn, speaking model) last shown on the page
        self.country = markets.DEFAULT           # agent/markets.py; "in" behaves exactly as before the other countries came
        self.market = markets.get(self.country)
        self.language_mode = settings.language if settings.language in LANGUAGES or settings.language == "auto" else "auto"
        self.call_language = self.language_mode if self.language_mode != "auto" else "en"
        self.stt_model = settings.stt_model if settings.stt_model in stt_models.MODELS else "flex"
        self.compare_model: str | None = None    # second model shown side by side; never answered from
        self.log = SessionLog()

        self._send_lock = asyncio.Lock()
        self._closed = False
        self._greet = True
        self.turn_seq = 0
        self.turn: Turn | None = None
        self.play_end_at = 0.0      # monotonic time the client finishes playing what we sent
        # Speech of a turn the caller talked over before it was answered; it is
        # joined to their next utterance instead of being lost.
        self.carry_audio: np.ndarray | None = None
        self.carry_speech_ms = 0.0
        # "[interrupted you ...]" note for the caller's next message (see _trim_history).
        self.interruption_note: str | None = None
        self.turn_discards = 0
        self.state = "connecting"
        self._tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ #
    # Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    async def run(self) -> None:
        await self.ws.accept()
        try:
            first = await self._read_start()
            await self._start_conversation()
        except WebSocketDisconnect:
            self._close_db()
            return
        except Exception as exc:
            logger.warning("session setup failed: %s", exc)
            await self._send({"type": "error", "message": f"Could not start the session: {exc}"})
            with contextlib.suppress(Exception):
                await self.ws.close()
            self._close_db()
            return
        try:
            await self._client_loop(first)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.error("session failed", exc_info=exc)
            await self._send({"type": "error", "message": f"Session ended: {exc}"})
        finally:
            self._closed = True
            await self._cancel_turn()
            for task in list(self._tasks):
                task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)
            with contextlib.suppress(Exception):
                await self.ws.close()
            self._close_db()
            logger.info("session closed (customer %s, %d turns)", self.customer_id, self.turn_seq)

    def _close_db(self) -> None:
        with contextlib.suppress(Exception):
            self.conn.close()

    async def _read_start(self) -> dict[str, Any] | None:
        """The first message should be `session.start`; anything else means "use defaults"."""
        message = await self.ws.receive()
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect()
        start: dict[str, Any] = {}
        leftover: dict[str, Any] | None = None
        if message.get("text"):
            try:
                payload = json.loads(message["text"])
            except json.JSONDecodeError:
                payload = {}
            if payload.get("type") == "session.start":
                start = payload
            else:
                leftover = message
        else:
            leftover = message

        self.customer_id = int(start.get("customer_id") or self.ws.query_params.get("customer_id") or 1)
        self.input_rate = int(start.get("sample_rate") or self.ws.query_params.get("sample_rate") or VAD_RATE)
        if not 8_000 <= self.input_rate <= 96_000:
            raise ValueError(f"unsupported sample_rate {self.input_rate}")
        self.barge_in = bool(start.get("barge_in", True))
        self._greet = bool(start.get("greet", True))
        self._set_country(start.get("country"))
        self._set_language_mode(start.get("language") or self.ws.query_params.get("language"))
        self._set_stt(start)
        self._set_voice(start.get("voice"), start.get("description"))
        self._set_tts_temperature(start.get("tts_temperature"))
        if self.input_rate != VAD_RATE:
            self.resampler = soxr.ResampleStream(self.input_rate, VAD_RATE, 1, dtype="int16", quality="HQ")

        snapshot = account_snapshot(self.conn, self.customer_id)
        if snapshot is None:
            raise ValueError(f"unknown customer_id {self.customer_id}")
        self.customer = snapshot["customer"]
        self.tools = StoreTools(self.conn, self.customer_id)
        return leftover

    def _set_voice(self, speaker: Any, description: Any = None) -> None:
        """Remember the caller's speaker and the description they typed. Unknown speakers are ignored."""
        name = str(speaker).strip() if speaker else ""
        if self.country == "in":
            self.voice_choice = name if name in SPEAKER_LANGUAGE else None
        else:                                    # checked against the loaded model when it speaks (_tts_request)
            self.voice_choice = name[:60] or None
        if description is not None:
            text = " ".join(str(description).split())
            self.voice_description = text[:500] if text else None

    def _set_tts_temperature(self, value: Any) -> None:
        if value is None:
            return
        try:
            temperature = float(value)
        except (TypeError, ValueError):
            return
        self.tts_temperature = min(1.5, max(0.0, temperature))

    def _voice_for_lang(self, lang: str) -> str:
        """The chosen description if that speaker matches this sentence; otherwise the language default."""
        if self.voice_choice and SPEAKER_LANGUAGE.get(self.voice_choice) == lang:
            return self.voice_description or self.voice_choice
        return lang

    def _set_country(self, value: Any) -> None:
        """Once, at the start of the call: the country decides the languages, the prompts and the fixed phrases."""
        if value not in markets.MARKETS or value == self.country:
            return
        self.country, self.market = value, markets.get(value)
        self.call_language = self.market["home"] or "en"
        self.language_mode = self.call_language if len(self.market["languages"]) == 1 else "auto"
        self.stt_model, self.compare_model = self.market["stt"], None

    def _phrase(self, kind: str) -> Any:
        """greeting | holding | not_heard, in the call's language."""
        india = {"greeting": GREETINGS, "holding": HOLDING_PHRASES, "not_heard": NOT_HEARD}
        table = india[kind] if self.country == "in" else self.market[kind]
        return table.get(self.call_language) or table["en"]

    def _language_name(self) -> str:
        return self.market["languages"][self.call_language]

    def _script_language(self, text: str) -> str | None:
        """The language of a text from its letters; None if they do not tell."""
        if self.country == "in":
            return voice_for(text, self.call_language)
        return script_language(text, self.market["latin"])

    def _speakable(self, text: str, language: str) -> str:
        return normalize_for_speech(text) if self.country == "in" else normalize_for_market(text, language)

    def _set_language_mode(self, value: Any) -> None:
        if not value:
            return
        value = str(value).lower()
        if len(self.market["languages"]) == 1:            # South Africa in English: nothing to choose between
            value = next(iter(self.market["languages"]))
        if value == "auto" or value in self.market["languages"]:
            self.language_mode = value
            if value != "auto":
                self.call_language = value

    def _set_stt(self, event: dict[str, Any]) -> None:
        here = {k for k, m in stt_models.MODELS.items() if self.country in m["countries"]}
        if event.get("stt_model") in here:
            self.stt_model = event["stt_model"]
        if "compare_model" in event:
            self.compare_model = event["compare_model"] if event["compare_model"] in here else None

    async def _start_conversation(self) -> None:
        self.messages = [{"role": "system", "content": build_instructions(self.customer["name"], reply_lang_mode=self.settings.reply_lang_mode, market=self.country)}]
        await self._send(
            {
                "type": "session.ready",
                "session": self.log.id,
                "model": {"stt": self.stt_model, "llm": self.settings.llm_model, "tts": tts_models.current()},
                "country": self.country,
                "customer": self.customer,
                "input_sample_rate": self.input_rate,
                "output_sample_rate": OUTPUT_RATE,
                "barge_in": self.barge_in,
                "language": self.language_mode,
            }
        )
        await self._send_account()
        if self._greet:
            # A fixed greeting: instant, and no model call needed.
            text = self._phrase("greeting").format(first=self.customer["name"].split()[0], agent=AGENT_NAME, store=STORE_NAME)
            turn = self._begin_turn("greeting")
            message = {"role": "assistant", "content": text}
            self.messages.append(message)
            turn.messages.append(message)
            turn.task = asyncio.create_task(self._speak_only(turn, message), name=f"turn-{turn.id}")
        else:
            await self._set_state("listening")

    # ------------------------------------------------------------------ #
    # Sending                                                             #
    # ------------------------------------------------------------------ #

    async def _send(self, event: dict[str, Any]) -> None:
        if self._closed:
            return
        try:
            async with self._send_lock:
                await self.ws.send_text(json.dumps(event, ensure_ascii=False))
        except Exception:
            self._closed = True

    async def _send_audio(self, pcm: bytes) -> None:
        if self._closed:
            return
        try:
            async with self._send_lock:
                await self.ws.send_bytes(pcm)
        except Exception:
            self._closed = True

    async def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            await self._send({"type": "state", "state": state})

    async def _send_account(self) -> None:
        await self._send({"type": "account.updated", "account": account_snapshot(self.conn, self.customer_id)})

    def _spawn(self, coro: Any) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # ------------------------------------------------------------------ #
    # Client -> agent                                                     #
    # ------------------------------------------------------------------ #

    async def _client_loop(self, first: dict[str, Any] | None) -> None:
        message = first
        while True:
            if message is None:
                message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                await self._on_audio(message["bytes"])
            elif message.get("text"):
                try:
                    await self._on_control(json.loads(message["text"]))
                except json.JSONDecodeError:
                    await self._send({"type": "error", "message": "Text frames must be JSON."})
            message = None

    async def _on_control(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "text":
            text = str(event.get("text") or "").strip()
            if text:
                await self._on_text(text)
        elif kind == "interrupt":
            await self._interrupt()
            await self._settle_state()
        elif kind == "set":
            if "barge_in" in event:
                self.barge_in = bool(event["barge_in"])
            if "muted" in event:
                self.muted = bool(event["muted"])
                if self.muted:
                    self.detector.reset()
            if "tts_temperature" in event:
                self._set_tts_temperature(event["tts_temperature"])
            if "voice" in event or "description" in event:
                self._set_voice(
                    event.get("voice", self.voice_choice),
                    event.get("description", self.voice_description),
                )
            self._set_stt(event)
            if "language" in event:
                self._set_language_mode(event["language"])
                await self._send({"type": "language", "language": self.language_mode})
        elif kind == "ping":
            await self._send({"type": "pong", "t": event.get("t")})
        elif kind == "session.start":
            await self._send({"type": "error", "message": "session.start must be the first message."})
        else:
            await self._send({"type": "error", "message": f"Unknown message type: {kind!r}"})

    def _assistant_busy(self) -> bool:
        turn = self.turn
        return (turn is not None and not turn.finished) or time.monotonic() < self.play_end_at

    async def _on_audio(self, data: bytes) -> None:
        if self.muted or not data:
            return
        pcm = np.frombuffer(data[: len(data) & ~1], dtype="<i2")
        if self.resampler is not None:
            pcm = self.resampler.resample_chunk(pcm)
        if not self.barge_in and not self.detector.in_speech:
            # Half-duplex: ignore the mic while the assistant is talking, so
            # speakers without echo cancellation do not interrupt the agent.
            if self._assistant_busy() or time.monotonic() < self.play_end_at + PLAYBACK_TAIL_S:
                self.detector.reset()
                return
        for event in self.detector.feed(pcm):
            if event.kind == "speech_start":
                await self._on_speech_start()
            else:
                await self._on_speech_end(event.audio, event.speech_ms)

    async def _on_speech_start(self) -> None:
        await self._send({"type": "user.speech_started"})
        turn = self.turn
        if (turn is not None and turn.kind == "voice" and not turn.finished and turn.audio is not None
                and turn.first_audio_at is None and not turn.tool_calls):
            # The caller paused, then went on talking before we said anything:
            # it is one utterance. Drop this turn and transcribe both parts together.
            await self._cancel_turn()
            turn.finished = True
            if turn.user_message is not None:
                self.messages = [m for m in self.messages if m is not turn.user_message]
            self.messages = [m for m in self.messages if not any(m is t for t in turn.messages)]
            self.carry_audio = turn.audio
            if turn.language_before and self.language_mode == "auto":
                self.call_language = turn.language_before   # decided on half a sentence
            self.log.update(turn.id, joined_to_next=True)
            self.interruption_note = self.interruption_note or turn.note
            self.carry_speech_ms = turn.speech_ms
            logger.info("turn %d: caller kept talking; joining it to the next utterance", turn.id)
            await self._send({"type": "assistant.interrupted", "turn_id": turn.id, "heard_ms": 0})
        elif self._assistant_busy():
            await self._interrupt()
        await self._set_state("user_speaking")

    async def _on_speech_end(self, audio: np.ndarray, speech_ms: float) -> None:
        if self.carry_audio is not None:
            gap = np.zeros(int(0.3 * VAD_RATE), dtype=audio.dtype)
            audio = np.concatenate([self.carry_audio.astype(audio.dtype), gap, audio])
            speech_ms += self.carry_speech_ms
            self.carry_audio = None
            self.carry_speech_ms = 0.0
        elif speech_ms < (self.settings.short_min_utterance_ms if self.short_window else self.settings.min_utterance_ms):
            await self._send({"type": "user.speech_discarded", "speech_ms": round(speech_ms)})
            self.turn_discards += 1
            self.log.update(9000 + self.turn_discards, audio=audio, speech_ms=round(speech_ms), discarded="shorter than the minimum utterance")
            await self._settle_state()
            return
        self._short_answer_window(False)
        turn = self._begin_turn("voice")
        turn.audio = audio
        turn.speech_ms = speech_ms
        await self._send(
            {"type": "user.speech_stopped", "turn_id": turn.id, "duration_ms": round(audio.size * 1000 / VAD_RATE)}
        )
        await self._set_state("thinking")
        turn.task = asyncio.create_task(self._run_turn(turn, audio=audio, speech_ms=speech_ms), name=f"turn-{turn.id}")

    async def _on_text(self, text: str) -> None:
        self.carry_audio = None
        if self._assistant_busy():
            await self._interrupt()
        turn = self._begin_turn("text")
        await self._send({"type": "user.transcript", "turn_id": turn.id, "text": text, "source": "typed"})
        await self._set_state("thinking")
        turn.task = asyncio.create_task(self._run_turn(turn, text=text), name=f"turn-{turn.id}")

    def _begin_turn(self, kind: str) -> Turn:
        self.turn_seq += 1
        self.turn = Turn(id=self.turn_seq, started_at=time.monotonic(), kind=kind)
        if self.tools is not None:
            self.tools.turn_id = self.turn_seq   # lets the tools require a customer reply before acting
        return self.turn

    # ------------------------------------------------------------------ #
    # Interruption (barge-in)                                             #
    # ------------------------------------------------------------------ #

    async def _cancel_turn(self) -> None:
        turn = self.turn
        if turn is None:
            return
        tasks = [t for t in (turn.task, turn.speaker) if t is not None and not t.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _interrupt(self) -> None:
        """Stop the assistant: cancel generation and speech, keep only what was heard."""
        now = time.monotonic()
        turn = self.turn
        if turn is None:
            return
        was_playing = now < self.play_end_at
        generating = not turn.finished
        await self._cancel_turn()
        heard_ms = 0.0
        if turn.audio_started_at is not None:
            heard_ms = max(0.0, min(turn.audio_ms, (now - turn.audio_started_at) * 1000))
        if generating or was_playing:
            self._trim_history(turn, heard_ms)
            kept = [m.get("content") for m in turn.messages if any(m is h for h in self.messages)]
            logger.info("turn %d interrupted after %.0f ms of speech; history keeps %r; note %r", turn.id, heard_ms,
                        [k[:120] + ("…" if len(k) > 120 else "") for k in kept if k], self.interruption_note)
            turn.finished = True
            self.play_end_at = now
            await self._send({"type": "assistant.interrupted", "turn_id": turn.id, "heard_ms": round(heard_ms)})

    def _trim_history(self, turn: Turn, heard_ms: float) -> None:
        """Cut this turn's assistant messages down to what the caller heard before interrupting.

        Only the sentences the caller heard in full stay in the history. The
        model copies the shape of its earlier replies: with cut-off fragments
        such as "Hi Bolgiu, ..." in the history it starts answering in two or
        three words and stops. The words heard of the interrupted sentence go
        into a note on the caller's next message instead.
        """
        whole: dict[int, int] = {}
        heard_text = ""      # the words the caller heard last, for the note
        heard_any = False
        for seg in turn.segments:
            if seg.holding or seg.audio_start_ms is None or seg.audio_start_ms >= heard_ms:
                continue
            heard_any = True
            played = heard_ms - seg.audio_start_ms
            if seg.done and played >= seg.audio_ms - 150:
                whole[id(seg.message)] = max(whole.get(id(seg.message), 0), seg.char_end)
                heard_text = seg.text
            else:
                fraction = played / max(seg.audio_ms, 1.0) if seg.done else played / max(seg.audio_ms + 500, 1.0)
                content = seg.message.get("content") or ""
                cut = seg.char_start + int(len(seg.text) * min(fraction, 1.0))
                space = content.rfind(" ", seg.char_start, cut + 1)
                if space > seg.char_start:
                    heard_text = content[seg.char_start:space].strip()
        cut_off = False
        for message in turn.messages:
            content = message.get("content") or ""
            upto = whole.get(id(message), 0)
            in_history = any(m is message for m in self.messages)
            if upto < len(content.rstrip()):
                cut_off = True
                kept = content[:upto].rstrip()
                message["content"] = kept if kept else (None if message.get("tool_calls") else "")
            if not message.get("content") and not message.get("tool_calls"):
                if in_history:   # nothing of it was heard: forget it
                    self.messages = [m for m in self.messages if m is not message]
            elif not in_history:
                self.messages.append(message)
        if cut_off and heard_any and heard_text:
            heard = " ".join(heard_text.replace('"', "'").split()[-8:])
            self.interruption_note = f'[interrupted you after hearing: "{heard}"]'

    async def _settle_state(self) -> None:
        if self.turn is not None and not self.turn.finished:
            await self._set_state("thinking")
        elif time.monotonic() < self.play_end_at:
            await self._set_state("speaking")
        else:
            await self._set_state("listening")

    # ------------------------------------------------------------------ #
    # A turn: STT -> LLM (+tools) -> TTS                                  #
    # ------------------------------------------------------------------ #

    async def _run_turn(self, turn: Turn, *, audio: np.ndarray | None = None, text: str | None = None,
                        speech_ms: float = 0.0) -> None:
        try:
            if audio is not None:
                try:
                    text = await self._transcribe(turn, audio, speech_ms)
                except STTBusy as exc:
                    logger.warning("turn %d: STT unavailable after a retry (%s); asking the caller to repeat", turn.id, exc)
                    await self._send({"type": "user.stt_unavailable", "turn_id": turn.id, "reason": str(exc)})
                    await self._speak_only(turn, {"role": "assistant", "content": self._phrase("not_heard")})
                    return
                if not text:
                    if speech_ms >= 800:
                        # Real speech that the recognizer could not make out: ask again.
                        await self._speak_only(turn, {"role": "assistant", "content": self._phrase("not_heard")})
                    else:
                        turn.finished = True
                        await self._settle_state()
                    return
            else:
                self.log.update(turn.id, kind="typed", typed=text, country=self.country)
                turn.language_before = self.call_language
                if self.language_mode == "auto" and not self._inline:
                    self.call_language, by = await self._reply_language(turn, text or "")
                    await self._send_reply_language(turn, by)
            # Tell the model which language the caller is speaking, and whether
            # they cut its last reply short (see the prompt).
            note = f"{self.interruption_note} " if self.interruption_note else ""
            turn.note, self.interruption_note = self.interruption_note, None
            lang = self._language_name()
            first = not any(m["role"] == "user" for m in self.messages)
            if self._tagged:
                codes = " or ".join(f"[{c}]" for c in self.market["languages"])
                prefix = f"[so far: {'none yet' if first else lang}] (Begin your reply with {codes}.)"
            else:
                prefix = reply_language.inline_prefix(self.call_language, first) if self._inline else f"[{lang}] (Reply only in {lang}.)"
            turn.user_message = {"role": "user", "content": f"{prefix} {note}{text}"}
            self.messages.append(turn.user_message)
            turn.speech = asyncio.Queue()
            turn.speaker = asyncio.create_task(self._speaker(turn), name=f"speaker-{turn.id}")
            await self._converse(turn)
            await turn.speech.put(None)
            await turn.speaker
            await self._finish_turn(turn)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("turn %d failed", turn.id)
            if turn.speaker is not None:
                turn.speaker.cancel()
            turn.finished = True
            await self._send({"type": "error", "message": f"Something went wrong: {exc}"})
            await self._settle_state()

    async def _speak_only(self, turn: Turn, message: dict[str, Any]) -> None:
        """Speak a fixed assistant message (the greeting, "sorry, I didn't catch that")."""
        turn.speech = asyncio.Queue()
        turn.speaker = asyncio.create_task(self._speaker(turn), name=f"speaker-{turn.id}")
        text = message["content"]
        turn.text = text
        turn.first_text_at = time.monotonic()
        await self._send({"type": "assistant.text.delta", "turn_id": turn.id, "delta": text})
        splitter = SentenceSplitter()
        offset = 0
        for sentence in splitter.feed(text) + splitter.flush():
            start = text.find(sentence, offset)
            offset = start + len(sentence)
            await self._queue_speech(turn, Segment(sentence, message, start, offset))
        await turn.speech.put(None)
        await turn.speaker
        await self._finish_turn(turn)

    # -- speech to text ------------------------------------------------- #

    async def _transcribe(self, turn: Turn, audio: np.ndarray, speech_ms: float) -> str:
        audio = audio[-MAX_STT_SAMPLES:]
        key, compare = self.stt_model, self.compare_model
        before = turn.language_before = self.call_language
        pinned = None if self.language_mode == "auto" else self.language_mode
        self.log.update(turn.id, kind="speech", audio=audio, speech_ms=round(speech_ms), selected=key, compare=compare,
                        pinned_language=pinned, language_before=before, country=self.country)
        if compare and compare != key:
            # After the selected model, so the two do not slow each other down on the GPU and the reply is not held up.
            history = self._history()
            first_done = asyncio.Event()
            self._spawn(self._compare(turn, compare, audio, pinned, before, history, first_done))
        else:
            first_done = None
        try:
            started = time.monotonic()
            result = await self._stt(key, audio, pinned)
            turn.stt_ms = (time.monotonic() - started) * 1000
        finally:
            if first_done:
                first_done.set()
        text = result["text"]
        self.log.result(turn.id, key, result)
        await self._send({"type": "user.transcript", "turn_id": turn.id, "text": text, "source": "speech", "model": key,
                          "language": result["language"], "raw_text": result.get("raw_text"),
                          "language_reported": result.get("language_reported", True),
                          "stt_ms": round(turn.stt_ms)})
        logger.info("turn %d heard by %s (%s, %.0f ms): %s", turn.id, key, result["language"], turn.stt_ms, text)
        if not text:
            return ""
        if self._inline:
            return text   # the reply language is read from Qwen's reply (_finish_turn)
        if not pinned:
            self.call_language, by = await self._reply_language(turn, text)
        else:
            by = "pinned"
        result.update(reply_language=self.call_language, reply_language_by=by)
        self.log.result(turn.id, key, result)
        await self._send_reply_language(turn, by)
        return text

    async def _compare(self, turn: Turn, key: str, audio: np.ndarray, pinned: str | None, before: str,
                       history: list[tuple[str, str]], first_done: asyncio.Event) -> None:
        """The second model of side-by-side mode: its transcript, and the reply language it would have led to."""
        await first_done.wait()
        event = {"type": "user.compare", "turn_id": turn.id, "model": key}
        try:
            started = time.monotonic()
            result = await self._stt(key, audio, pinned)
            ms = round((time.monotonic() - started) * 1000)
            text = result["text"]
            if pinned:
                result.update(reply_language=pinned, reply_language_by="pinned")
            elif text:
                lang, by, _ = await self._choose_language(history, before, text)
                result.update(reply_language=lang, reply_language_by=by)
            self.log.result(turn.id, key, result)
            await self._send({**event, "text": text, "language": result["language"], "raw_text": result.get("raw_text"),
                          "language_reported": result.get("language_reported", True),
                              "reply_language": result.get("reply_language"), "stt_ms": ms})
        except Exception as exc:
            logger.warning("turn %d: side-by-side model %s failed: %s", turn.id, key, exc)
            self.log.result(turn.id, key, {"error": str(exc)})
            await self._send({**event, "error": str(exc)})

    def _stt_language(self, spec: dict[str, Any], pinned: str | None) -> str | None:
        """The language sent with the audio, if any. South Africa: the call's language also while switching to English is
        on (the models that take one were trained with English inside it: Phase 6, SunflowerASR). A model with a language_map
        gets its own code for it, or nothing if the map has none (DSFSI multilingual takes no language)."""
        lang = pinned or spec.get("auto_language") or (self.market["home"] if self.market.get("group") == "za" else None)
        if lang and "language_map" in spec:
            lang = spec["language_map"].get(lang)
        return lang

    async def _stt(self, key: str, audio: np.ndarray, language: str | None) -> dict[str, Any]:
        spec = stt_models.MODELS[key]
        data = {"model": spec.get("api_model", key), "response_format": spec.get("answers", "verbose_json"), "temperature": "0"}
        if spec.get("prompt"):
            data["prompt"] = spec["prompt"]
        data.update(spec.get("form", {}))
        hint = self._stt_language(spec, language)
        if hint:
            data["language"] = hint
        elif stt_models.MODELS[key].get("external") and any(m["role"] == "user" for m in self.messages):
            # The production server's call-language hint (C2; used only when its HIMA_KEEP_MARGIN is above 0).
            data["call_language"] = self.call_language
        retry = self.settings.stt_retry and stt_models.MODELS[key].get("external")   # only the production server sheds load
        attempts = 2 if retry else 1
        for attempt in range(attempts):
            try:
                response = await self.http.post(
                    f"{stt_models.url(key)}/v1/audio/transcriptions", data=data,
                    files={"file": ("speech.wav", _wav_bytes(audio, VAD_RATE), "audio/wav")},
                    timeout=self.settings.serve_timeout_s if retry else 30,
                )
            except httpx.ConnectError:
                raise RuntimeError(f"{stt_models.MODELS[key]['label']} is not loaded. Load it in the Speech models panel.") from None
            except httpx.TimeoutException:
                if not retry:
                    raise
                reason = f"no answer within {self.settings.serve_timeout_s:g} s"
            else:
                if response.status_code not in (503, 504) or not retry:
                    break
                reason = f"HTTP {response.status_code}"
            if attempt + 1 == attempts:
                raise STTBusy(reason + " (after one retry)")
            logger.info("STT %s; retrying in %d ms", reason, self.settings.stt_retry_delay_ms)
            await asyncio.sleep(self.settings.stt_retry_delay_ms / 1000)
        response.raise_for_status()
        body = response.json()
        raw = (body.get("text") or "").strip()
        text = stt_models.clean(key, raw)
        if text != raw:
            body["raw_text"] = raw
        heard = body.get("language")
        if heard and "language_map" in spec:                # back from the model's own code (SunflowerASR: <|br|> is isiZulu)
            heard = next((ours for ours, theirs in spec["language_map"].items() if theirs == heard), heard)
        return {"text": text, "language": heard,
                **({"language_reported": False} if not spec.get("reports_language", True) else {}),
                "script_language": body.get("reply_language"), "latency_ms": body.get("latency_ms"),
                **({"raw_text": body["raw_text"]} if body.get("raw_text") else {})}

    # -- reply language ---------------------------------------------------- #

    def _history(self) -> list[tuple[str, str]]:
        """What was said so far, without the notes we add for the model."""
        out = []
        for m in self.messages:
            content = m.get("content")
            if m["role"] == "user" and content != TOOL_NUDGE:
                out.append(("Caller", _USER_PREFIX.sub("", content)))
            elif m["role"] == "assistant" and content:
                out.append(("Agent", content))
        return out

    async def _reply_language(self, turn: Turn, text: str) -> tuple[str, str]:
        lang, by, turn.decision_ms = await self._choose_language(self._history(), self.call_language, text)
        return lang, by

    def _decision_rules(self) -> dict[str, Any] | None:
        return None if self.country == "in" else {"system": markets.DECISION[self.country], "languages": self.market["languages"]}

    async def _choose_language(self, history: list[tuple[str, str]], before: str, text: str) -> tuple[str, str, float]:
        """(language, who decided, ms). The same for every speech model."""
        started = time.monotonic()
        try:
            response = await self.llm.post("/chat/completions", timeout=5,
                                           json=reply_language.payload(self.settings.llm_model, history, before, text, self._decision_rules()))
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]
            return reply_language.parse(answer, before, self._decision_rules()), "qwen", (time.monotonic() - started) * 1000
        except Exception as exc:
            lang = self._script_language(text) or before
            logger.warning("language decision failed (%s); using the script: %s", exc, lang)
            return lang, "script (Qwen did not answer)", (time.monotonic() - started) * 1000

    async def _send_reply_language(self, turn: Turn, by: str) -> None:
        self.log.update(turn.id, reply_language=self.call_language, reply_language_by=by, language_before=turn.language_before)
        await self._send({"type": "user.reply_language", "turn_id": turn.id, "language": self.call_language, "by": by,
                          "before": turn.language_before, "ms": round(turn.decision_ms) if turn.decision_ms is not None else None})

    # -- language model --------------------------------------------------- #

    async def _converse(self, turn: Turn) -> None:
        """Run model rounds until it answers without calling a tool."""
        tool_choice: Any = "auto"
        while True:
            message, calls = await self._llm_round(turn, tool_choice)
            if calls:
                turn.tool_rounds += 1
                for call in calls:
                    await self._run_tool(turn, call)
                await self._send_account()
                tool_choice = "none" if turn.tool_rounds >= MAX_TOOL_ROUNDS else "auto"
                if tool_choice == "none":
                    logger.warning("turn %d hit the tool-round limit", turn.id)
                continue
            content = message.get("content") or ""
            if self._tagged:
                content = _TAG.sub("", content.lstrip(), count=1)
            if (turn.continuations < MAX_CONTINUATIONS and turn.tool_rounds < MAX_TOOL_ROUNDS
                    and is_holding_reply(content)):
                # "Let me check that." and no tool call: make it call one now.
                turn.continuations += 1
                logger.info("turn %d: holding phrase without a tool call; asking for the call", turn.id)
                # (The chat template only allows a system message at the start.)
                self.messages.append({"role": "user", "content": TOOL_NUDGE})
                continue
            return

    async def _llm_round(self, turn: Turn, tool_choice: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """One streamed chat completion. Speaks the text as it arrives; returns the message and its tool calls."""
        s = self.settings
        payload: dict[str, Any] = {
            "model": s.llm_model,
            "messages": self.messages,
            "tools": CHAT_TOOLS,
            "tool_choice": tool_choice,
            "stream": True,
            "max_tokens": s.max_output_tokens,
            "temperature": s.llm_temperature,
            "top_p": 0.8,
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": s.llm_thinking},
        }
        message: dict[str, Any] = {"role": "assistant", "content": ""}
        turn.messages.append(message)
        splitter = SentenceSplitter(first_segment=not any(not seg.holding for seg in turn.segments))
        spoken_upto = 0
        calls: dict[int, dict[str, Any]] = {}
        filler_checked = False
        head = "" if self._tagged else None        # tagged mode: the start of the reply, until its language code is read
        text_from = 0                              # where the reply's text starts in message["content"] (after a code)
        finish_reason = None
        request_at = time.monotonic()
        if turn.text and not turn.text.endswith(" "):
            turn.text += " "

        async with self.llm.stream("POST", "/chat/completions", json=payload) as response:
            if response.status_code != 200:
                body = (await response.aread()).decode(errors="replace")[:300]
                raise RuntimeError(f"LLM server returned {response.status_code}: {body}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if not chunk.get("choices"):
                    continue
                delta = chunk["choices"][0].get("delta") or {}
                finish_reason = chunk["choices"][0].get("finish_reason") or finish_reason
                if turn.llm_first_token_at is None and (delta.get("content") or delta.get("tool_calls")):
                    turn.llm_first_token_at = time.monotonic()
                    logger.info("turn %d: first LLM token after %.0f ms", turn.id, (turn.llm_first_token_at - request_at) * 1000)
                piece = delta.get("content")
                if piece and head is not None:
                    tag, rest = self._read_tag(turn, head + piece)
                    if tag == "":                           # may still be a code: wait for the next piece
                        head, piece = head + piece, None
                    else:
                        head, piece = None, rest
                        message["content"] += tag or ""     # kept in the history, so the model keeps writing it
                        text_from = len(message["content"])
                if piece and len(message["content"]) == text_from:
                    piece = piece.lstrip()
                if piece:
                    if turn.first_text_at is None:
                        turn.first_text_at = time.monotonic()
                    message["content"] += piece
                    turn.text += piece
                    await self._send({"type": "assistant.text.delta", "turn_id": turn.id, "delta": piece})
                    for sentence in splitter.feed(piece):
                        spoken_upto = await self._queue_sentence(turn, message, sentence, spoken_upto)
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                    if not filler_checked and slot["name"]:
                        filler_checked = True
                        await self._maybe_holding_phrase(turn, slot["name"])

        if head and head.strip():                      # the reply was too short to tell: it is text, not a code
            head = head.strip()
            if turn.first_text_at is None:
                turn.first_text_at = time.monotonic()
            message["content"] += head
            turn.text += head
            await self._send({"type": "assistant.text.delta", "turn_id": turn.id, "delta": head})
            for sentence in splitter.feed(head.strip()):
                spoken_upto = await self._queue_sentence(turn, message, sentence, spoken_upto)
        for sentence in splitter.flush():
            spoken_upto = await self._queue_sentence(turn, message, sentence, spoken_upto)
        message["content"] = message["content"].rstrip()
        if finish_reason != "stop" and not (finish_reason == "tool_calls" and calls):
            logger.warning("turn %d: LLM stream ended with finish_reason=%r after %r", turn.id, finish_reason,
                           message["content"][-80:])
        ordered = [calls[i] for i in sorted(calls)]
        for i, call in enumerate(ordered):
            call["id"] = call["id"] or f"call_{turn.id}_{turn.tool_rounds}_{i}"
        if ordered:
            message["tool_calls"] = [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                for c in ordered
            ]
        if message["content"] or ordered:
            if not message["content"]:
                message["content"] = None if ordered else ""
            self.messages.append(message)
        else:
            turn.messages.remove(message)
        return message, ordered

    async def _queue_sentence(self, turn: Turn, message: dict[str, Any], sentence: str, search_from: int) -> int:
        content = message["content"]
        start = content.find(sentence, search_from)
        if start < 0:
            start = search_from
        end = start + len(sentence)
        await self._queue_speech(turn, Segment(sentence, message, start, end))
        return end

    async def _queue_speech(self, turn: Turn, segment: Segment) -> None:
        if not self._speakable(segment.text, self.call_language):
            return
        turn.segments.append(segment)
        await turn.speech.put(segment)

    async def _maybe_holding_phrase(self, turn: Turn, tool_name: str) -> None:
        """A tool call started and the caller has heard nothing yet this turn: say "One moment"."""
        # Skip if the model has already said something this turn, even a sentence still
        # waiting in the splitter for its trailing space (turn.segments misses those).
        if not self.settings.fillers or turn.kind == "greeting" or turn.text.strip():
            return
        lang = self.call_language
        phrases = self._phrase("holding")
        text = NEUTRAL_HOLDING.get(lang, phrases[0]) if tool_name in WRITE_TOOLS else phrases[turn.id % len(phrases)]
        if turn.first_text_at is None:
            turn.first_text_at = time.monotonic()
        turn.text += text + " "
        await self._send({"type": "assistant.text.delta", "turn_id": turn.id, "delta": text + " ", "holding": True})
        seg = Segment(text, {}, 0, len(text), holding=True)
        turn.segments.append(seg)
        await turn.speech.put(seg)

    # -- tools ------------------------------------------------------------ #

    async def _run_tool(self, turn: Turn, call: dict[str, Any]) -> None:
        name = call["name"]
        raw_args = call["arguments"] or "{}"
        try:
            shown_args = json.loads(raw_args)
        except json.JSONDecodeError:
            shown_args = raw_args
        await self._send({"type": "tool.call", "turn_id": turn.id, "call_id": call["id"], "name": name, "arguments": shown_args})
        started = time.perf_counter()
        result = self.tools.call(name, raw_args)
        elapsed_ms = (time.perf_counter() - started) * 1000
        turn.tool_calls.append(name)
        logger.info("tool %s(%s) -> %s", name, raw_args, json.dumps(result)[:300])
        await self._send({"type": "tool.result", "turn_id": turn.id, "call_id": call["id"], "name": name,
                          "result": result, "duration_ms": round(elapsed_ms, 1)})
        # Repeated here, as in production, so the language is read when the reply is written, not only when the turn began.
        self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False)
                              + self._reply_in_note()})

    # -- text to speech --------------------------------------------------- #

    async def _speaker(self, turn: Turn) -> None:
        """Synthesise queued segments in order and stream their audio to the client."""
        while True:
            seg = await turn.speech.get()
            if seg is None:
                return
            if self.country == "in":
                text = normalize_for_speech(seg.text)
                voice = self._voice_for_lang(self._segment_language(turn, seg, text))
                url, body = self.settings.tts_url, {"input": text, "voice": voice, "sample_rate": OUTPUT_RATE,
                                                    "temperature": self.tts_temperature}
            else:
                ahead = self.play_end_at - time.monotonic()        # seconds of this reply the caller has still to hear
                if self.settings.tts_lead_s > 0 and ahead > self.settings.tts_lead_s:
                    await asyncio.sleep(ahead - self.settings.tts_lead_s)
                lang = self._script_language(seg.text) or (self._segment_language(turn, seg, seg.text) if self._tagged else self.call_language)
                text = self._speakable(_BRACKETS.sub("", seg.text).strip() if self._tagged else seg.text, lang)
                if not text:
                    seg.done = True
                    continue
                try:
                    url, body = self._tts_request(text, lang)
                except RuntimeError as exc:
                    seg.done = True
                    if self._voice_warned != turn.id:          # once a reply, not once a sentence
                        self._voice_warned = turn.id
                        await self._send({"type": "error", "message": str(exc)})
                    continue
                if self._voice_said != (turn.id, body.get("speaker")):
                    self._voice_said = (turn.id, body.get("speaker"))
                    await self._send({"type": "assistant.voice", "turn_id": turn.id, "model": body.get("model_label"), "speaker": body.get("speaker"),
                                      "language": lang})
                body = {k: v for k, v in body.items() if k not in ("model_label", "speaker")}
                if tts_models.current() == "sema":     # its queue serves the sentence needed soonest first (intl/serving/engines.py)
                    body["priority"] = round(max(0.0, self.play_end_at - time.monotonic()), 2)
            seg.audio_start_ms = turn.audio_ms
            # OmniVoice returns no audio for about 3 in 10 very short sentences, at random (16 Dec 2026): ask again.
            tries = 1 if self.country == "in" else 5
            for attempt in range(1, tries + 1):
                carry = b""
                resample = None
                try:
                    async with self.http.stream(
                        "POST", f"{url}/v1/audio/speech", json=body, timeout=httpx.Timeout(30 if self.country == "in" else 90, connect=5),
                    ) as response:
                        if response.status_code != 200:
                            problem = (await response.aread()).decode(errors="replace")[:200]
                            logger.warning("TTS failed (%s) for %r: %s", response.status_code, text[:60], problem)
                            await self._send({"type": "error", "message": f"Text-to-speech failed: {problem}"})
                            continue
                        rate = int(response.headers.get("x-audio-sample-rate") or OUTPUT_RATE)    # vLLM-Omni: the model's own rate
                        if rate != OUTPUT_RATE:
                            resample = soxr.ResampleStream(rate, OUTPUT_RATE, 1, dtype="int16")
                        async for chunk in response.aiter_bytes():
                            chunk = carry + chunk
                            usable = len(chunk) & ~1
                            carry = chunk[usable:]
                            pcm = chunk[:usable]
                            if resample and pcm:
                                pcm = resample.resample_chunk(np.frombuffer(pcm, dtype="<i2")).tobytes()
                            if pcm:
                                seg.audio_ms += await self._emit_audio(turn, pcm)
                        if resample:
                            pcm = resample.resample_chunk(np.zeros(0, np.int16), last=True).tobytes()
                            if pcm:
                                seg.audio_ms += await self._emit_audio(turn, pcm)
                except httpx.HTTPError as exc:
                    logger.warning("TTS request failed for %r: %s", text[:60], exc)
                    await self._send({"type": "error", "message": f"Text-to-speech unavailable: {exc}"})
                finally:
                    seg.done = True
                if seg.audio_ms or attempt == tries:
                    break
                logger.warning("no audio for %r, trying again", text[:60])
                seg.done = False
            if not seg.audio_ms and self.country != "in":
                logger.warning("no audio for %r", text[:60])
                await self._send({"type": "error", "message": f"The voice model returned no audio for: {text[:80]}"})

    def _tts_request(self, text: str, language: str) -> tuple[str, dict[str, Any]]:
        """(server, request body) for the voice model that is loaded now. Countries other than India."""
        key = tts_models.current()
        spec = tts_models.MODELS.get(key or "")
        if spec is None or self.country not in spec["countries"]:
            raise RuntimeError(f"No voice model for {self.market['label']} is loaded. Load one in the Voice model panel.")
        if spec.get("speaks") and language not in spec["speaks"]:
            name = markets.ZA_LANGUAGES.get(language) or self.market["languages"].get(language, language)
            raise RuntimeError(f"{spec['label']} does not speak {name}, so this reply is text only. Load a voice model that speaks it.")
        voices = spec["voices"]
        voice = next((v["name"] for v in voices if v["name"] == self.voice_choice), None) or next(v["name"] for v in voices if v.get("default"))
        body = tts_models.request(key, text, voice, language, self.market["home"], self.tts_temperature, OUTPUT_RATE,
                                  group=self.market.get("group"))
        # which model speaks: shown with the reply (the single-language voices entry holds one model per language)
        return tts_models.url(key), {**body, "model_label": spec["label"], "speaker": spec.get("speakers", {}).get(language, spec["label"])}

    async def _emit_audio(self, turn: Turn, pcm: bytes) -> float:
        """Send speech to the client and keep the playback clock. Returns its length in ms."""
        now = time.monotonic()
        if turn.first_audio_at is None:
            turn.first_audio_at = now
            await self._send({"type": "assistant.audio.start", "turn_id": turn.id,
                              "latency_ms": round((now - turn.started_at) * 1000)})
        if now >= self.play_end_at:
            # Playback (re)starts now; anchor the "what has been heard" clock here.
            turn.audio_started_at = now - turn.audio_ms / 1000
        chunk_s = len(pcm) / 2 / OUTPUT_RATE
        self.play_end_at = max(now, self.play_end_at) + chunk_s
        turn.audio_ms += chunk_s * 1000
        await self._send_audio(pcm)
        await self._set_state("speaking")
        return chunk_s * 1000

    # -- end of turn ------------------------------------------------------ #

    @property
    def _inline(self) -> bool:
        """REPLY_LANG_MODE=inline in auto mode: no separate language call (Step 4b, A1). India reads the language from the
        script of the reply; South Africa from the code Qwen opens each reply with (_tagged)."""
        return (self.settings.reply_lang_mode == "inline" and self.language_mode == "auto"
                and (self.country == "in" or "languages_tagged" in markets.PROMPTS.get(self.country, {})))

    @property
    def _tagged(self) -> bool:
        return self._inline and self.country != "in"

    def _read_tag(self, turn: Turn, head: str) -> tuple[str | None, str]:
        """The start of a reply in tagged mode: (the tag as written, the text after it), or (None, head) when the reply
        does not start with a tag; ("", "") while it may still be one. Sets the turn's reply language from the tag."""
        lead = head.lstrip()
        m = _TAG.match(lead)
        if m:
            code = m.group(1).lower()
            if code in self.market["languages"]:
                turn.reply_language, turn.reply_language_by = code, "code"
            return f"[{m.group(1).lower()}] ", lead[m.end():]
        if _TAG_START.fullmatch(lead) and len(lead) < 8:
            return "", ""
        return None, head

    def _reply_in_note(self) -> str:
        """Added to tool results so the reply keeps (or finds) the right language."""
        if self._tagged:
            if self.turn is None or self.turn.reply_language is None:
                return "\nReply to the caller in the language of their latest message, as the language rules say, starting with its code in square brackets."
            code = self.turn.reply_language
            return f"\nReply to the caller in {self.market['languages'][code]} only, starting with [{code}]."
        if self._inline:
            if self.turn is None or self.turn.reply_language is None:
                return reply_language.INLINE_TOOL_NOTE
            return f"\nReply to the caller in {LANGUAGE_NAMES[self.turn.reply_language]} only."
        return f"\nReply to the caller in {self._language_name()} only."

    def _segment_language(self, turn: Turn, seg: Segment, text: str) -> str:
        """TTS language of a segment. Inline mode: the first segment with an Indian script sets the turn's language
        (Latin-only text before it counts as English); a holding phrase only uses its own script."""
        if not self._inline:
            return voice_for(text, self.call_language) or self.call_language
        if self._tagged:
            if seg.holding:                               # the agent's own phrase, in the call's language
                return self.call_language
            # Each sentence is voiced in the language of its own words (a reply can switch, and Qwen's code is often
            # missing or wrong); a sentence too short to tell takes the reply's language, then the call's.
            guess = _words_language(_BRACKETS.sub("", seg.text), self.market["home"])
            if guess and turn.reply_language is None:
                turn.reply_language, turn.reply_language_by = guess, "words"
            return guess or turn.reply_language or self.call_language
        lang = reply_language.language_of_reply(seg.text)
        if seg.holding:
            return lang or self.call_language
        if lang and (lang != "en" or turn.reply_language is None):
            turn.reply_language = lang
        return turn.reply_language or self.call_language

    def _short_answer_window(self, open_: bool) -> None:
        """SHORT_ANSWER_VAD: after a question, catch a quick "yes" / "no" (C1). Opening it also resets the VAD's state, so
        what it heard earlier in the call does not tip a borderline short answer either way."""
        open_ = open_ and self.settings.short_answer_vad
        if open_ == self.short_window:
            return
        self.short_window = open_
        if open_:
            if not self.detector.in_speech:
                self.detector.reset()
            self.detector.set_sensitivity(self.settings.short_vad_threshold, self.settings.short_vad_min_speech_ms)
        else:
            self.detector.set_sensitivity(self.settings.vad_threshold, self.settings.vad_min_speech_ms)

    async def _finish_turn(self, turn: Turn) -> None:
        turn.finished = True
        now = time.monotonic()
        self._short_answer_window(turn.text.strip().endswith(("?", "？", "؟")))
        if self._inline and turn.kind != "greeting" and turn.user_message is not None:
            turn.language_before = self.call_language
            if self._tagged:
                # The reply's language for the next turn: its words when they are clear, else Qwen's code.
                words = _words_language(_BRACKETS.sub("", " ".join(seg.text for seg in turn.segments if not seg.holding)),
                                        self.market["home"])
                if words:
                    if turn.reply_language_by == "code" and words != turn.reply_language:
                        logger.info("turn %d: code [%s] but the words are %s", turn.id, turn.reply_language, words)
                    if turn.reply_language_by != "code" or words != turn.reply_language:
                        turn.reply_language, turn.reply_language_by = words, "words"
                if turn.reply_language:
                    self.call_language = turn.reply_language
                by = {"code": "inline (the reply's language code)", "words": "inline (read from its words)"}
                await self._send_reply_language(turn, by.get(turn.reply_language_by, "inline (no code: unchanged)"))
            else:
                lang = reply_language.language_of_reply(" ".join(seg.text for seg in turn.segments if not seg.holding))
                if lang:
                    turn.reply_language = self.call_language = lang
                await self._send_reply_language(turn, "inline (read from the reply)")
        metrics = {
            "stt_ms": round(turn.stt_ms) if turn.stt_ms is not None else None,
            "language_decision_ms": round(turn.decision_ms) if turn.decision_ms is not None else None,
            "llm_first_token_ms": round((turn.llm_first_token_at - turn.started_at) * 1000) if turn.llm_first_token_at else None,
            "first_text_ms": round((turn.first_text_at - turn.started_at) * 1000) if turn.first_text_at else None,
            "first_audio_ms": round((turn.first_audio_at - turn.started_at) * 1000) if turn.first_audio_at else None,
            "generation_ms": round((now - turn.started_at) * 1000),
        }
        if self._tagged:
            turn.text = _BRACKETS.sub("", turn.text)
        await self._send({"type": "assistant.done", "turn_id": turn.id, "text": turn.text.strip(),
                          "audio_ms": round(turn.audio_ms), "tools": turn.tool_calls, "metrics": metrics})
        if turn.kind != "greeting":
            self.log.update(turn.id, reply_text=turn.text.strip(), reply_text_language=self._script_language(turn.text) or (self.call_language if self.country != "in" else None), tools=turn.tool_calls, metrics=metrics)
        logger.info("turn %d done: %s | %s", turn.id, metrics, turn.text.strip()[:200])
        remaining = self.play_end_at - now
        if remaining > 0:
            self._spawn(self._listen_after(remaining, turn.id))
        else:
            await self._set_state("listening")

    async def _listen_after(self, delay: float, turn_id: int) -> None:
        await asyncio.sleep(delay)
        if self.turn and self.turn.id == turn_id and not self._assistant_busy() and self.state == "speaking":
            await self._set_state("listening")
