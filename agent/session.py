"""One live voice conversation, as a speech-to-text -> LLM -> text-to-speech cascade.

    client mic PCM ─► resample ─► VAD / turn detection ─► utterance
        ─► Hima ASR on the batched STT server (STT_ENGINE=hima, default)  transcript + language
           or Whisper large-v3-turbo (vLLM, local; STT_ENGINE=whisper)
        ─► with Hima, the reply language is Qwen's decision (reply_language.py)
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
import uuid
import wave
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
import soxr
from fastapi import WebSocket, WebSocketDisconnect

from store import db
from store.prompts import AGENT_NAME, TOOL_NUDGE, build_instructions, is_holding_reply
from tts_server.voices import LANGUAGE_NAMES, SPEAKER_LANGUAGE, SPEAKERS, gender_for
from store.db import STORE_NAME
from store.tools import WRITE_TOOLS, StoreTools, account_snapshot, chat_tools_for, identify_caller, note_panel_cases

from .config import Settings
from . import reply_language
from .text import LANGUAGES, SentenceSplitter, normalize_for_speech, voice_for
from .vad import SAMPLE_RATE as VAD_RATE
from .vad import SileroVAD, TurnDetector

logger = logging.getLogger("voice_agent.session")

OUTPUT_RATE = 24_000          # PCM sent to the client
MAX_TOOL_ROUNDS = 6           # tool calls allowed in a row before we force a spoken answer
MAX_CONTINUATIONS = 1         # times per turn we push the model on after a bare "Let me check..."
PLAYBACK_TAIL_S = 0.5         # in half-duplex mode, keep the mic closed this long after playback

# --- TEMP-CONCURRENCY-TEST: in-flight request counters + per-turn timers (read by sts_concurrency_test) ---
INFLIGHT = {"stt": 0, "llm": 0, "tts": 0}


@contextlib.asynccontextmanager
async def _track(kind: str, turn: Any = None, field_name: str = ""):
    INFLIGHT[kind] += 1
    t0 = time.monotonic()
    try:
        yield
    finally:
        INFLIGHT[kind] -= 1
        if turn is not None:
            setattr(turn, field_name, getattr(turn, field_name) + (time.monotonic() - t0) * 1000)
# --- end TEMP-CONCURRENCY-TEST ---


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

NOT_HEARD = {
    "en": "Sorry, I didn't catch that. Could you say it again?",
    "hi": "माफ़ कीजिए, मैं ठीक से सुन नहीं पाई। क्या आप फिर से बता सकते हैं?",
    "bn": "দুঃখিত, আমি ঠিক বুঝতে পারিনি। আরেকবার বলবেন?",
    "kn": "ಕ್ಷಮಿಸಿ, ನನಗೆ ಸರಿಯಾಗಿ ಕೇಳಿಸಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೊಮ್ಮೆ ಹೇಳುತ್ತೀರಾ?",
    "te": "క్షమించండి, నాకు సరిగ్గా వినిపించలేదు. దయచేసి మళ్ళీ చెప్పగలరా?",
    "ml": "ക്ഷമിക്കണം, എനിക്ക് ശരിക്കും കേൾക്കാൻ കഴിഞ്ഞില്ല. ഒന്നുകൂടി പറയാമോ?",
    "ta": "மன்னிக்கவும், எனக்கு சரியாகக் கேட்கவில்லை. மீண்டும் ஒருமுறை சொல்ல முடியுமா?",
}

# The user-message prefix the agent adds for the model (see _run_turn); stripped for the reply-language history.
_USER_PREFIX = re.compile(r"^(?:\[[A-Za-z]+\] \(Reply only in [A-Za-z]+\.(?: You are [a-z]+; use [a-z]+ forms for yourself\.)?\)"
                          r"|\[so far: [A-Za-z ]+\](?: \(You are [a-z]+; use [a-z]+ forms for yourself\.\))?) "
                          r"(?:\[interrupted you[^\]]*\] )?")

class STTBusy(Exception):
    """The STT server was busy (503), too slow (504 or our timeout) after the retry: say "sorry, again?" (A2)."""


# Languages Whisper often reports for Hindi speech.
WHISPER_ALIASES = {"ur": "hi", "ne": "hi", "mr": "hi"}

# Whisper's usual inventions on noise, breaths and clicks.
_WHISPER_JUNK = {
    "", "you", "thank you", "thank you.", "thanks for watching", "thanks for watching!", "bye", "bye.",
    ".", "...", "okay", "so", "hmm", "uh", "um", "शुक्रिया", "धन्यवाद",
}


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
    # Per-stage times for assistant.done (Step 4b): each stage on its own, not counted from the end of speech.
    language_ms: float | None = None        # the separate reply-language call
    llm_ttft_ms: float | None = None        # first LLM round: request sent -> first token
    tts_first_ms: float | None = None       # first TTS request of the turn -> its first audio chunk
    llm_rounds: int = 0
    test_llm_ms: float = 0.0                # TEMP-CONCURRENCY-TEST: summed LLM stream time over all rounds
    test_tts_ms: float = 0.0                # TEMP-CONCURRENCY-TEST: summed TTS request time over all segments
    test_tts_first_ms: float = 0.0          # TEMP-CONCURRENCY-TEST: summed wait for the first audio of each segment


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
        self.conn = db.connect(settings.db_path)
        self.customer_id = 1
        self.tools: StoreTools | None = None
        self.messages: list[dict[str, Any]] = []

        self.input_rate = VAD_RATE
        self.resampler: soxr.ResampleStream | None = None
        self.barge_in = True
        self.muted = False
        self.language_mode = settings.language if settings.language in LANGUAGES or settings.language == "auto" else "auto"
        self.call_language = self.language_mode if self.language_mode != "auto" else "en"
        self.voice_choice: str | None = None
        self.voice_description: str | None = None
        self.tts_temperature = settings.tts_temperature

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
        self.state = "connecting"
        self._tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ #
    # Lifecycle                                                          #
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
        self._set_language_mode(start.get("language") or self.ws.query_params.get("language"))
        self._set_voice(start.get("voice"), start.get("description"))
        self._set_tts_temperature(start.get("tts_temperature"))
        if self.input_rate != VAD_RATE:
            self.resampler = soxr.ResampleStream(self.input_rate, VAD_RATE, 1, dtype="int16", quality="HQ")

        # Identify the caller in code, from the id the page sent. Not a model tool.
        customer = identify_caller(self.conn, self.customer_id)
        if customer is None:
            raise ValueError(f"unknown customer_id {self.customer_id}")
        self.customer = customer
        self.tools = StoreTools(self.conn, self.customer_id)
        self.call_id = uuid.uuid4().hex[:12]
        snapshot = account_snapshot(self.conn, self.customer_id)
        self.call_cases: list[dict[str, Any]] = list(snapshot["cases"]) if snapshot else []
        self.chat_tools = chat_tools_for(self.settings.tools_mode)
        return leftover

    def _set_voice(self, speaker: Any, description: Any = None) -> None:
        """Remember the speaker and the description typed in the page. Unknown speakers are ignored."""
        name = str(speaker).strip() if speaker else ""
        self.voice_choice = name if name in SPEAKER_LANGUAGE else None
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
        """The chosen description when that speaker matches this sentence; otherwise the language default."""
        if self.voice_choice and SPEAKER_LANGUAGE.get(self.voice_choice) == lang:
            return self.voice_description or self.voice_choice
        return lang

    def _set_language_mode(self, value: Any) -> None:
        if not value:
            return
        value = str(value).lower()
        if value == "auto" or value in LANGUAGES:
            self.language_mode = value
            if value != "auto":
                self.call_language = value

    async def _start_conversation(self) -> None:
        self.messages = [{"role": "system", "content": build_instructions(self.customer["name"], self.settings.tools_mode,
                                                                              reply_lang_mode="inline" if self.settings.inline_reply_language else "separate",
                                                                              timezone=self.settings.call_timezone)}]
        await self._send(
            {
                "type": "session.ready",
                "model": {"stt": self.settings.active_stt_model, "llm": self.settings.llm_model, "tts": "ai4bharat/indic-parler-tts"},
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
            lang = self.call_language
            text = GREETINGS[lang].format(first=self.customer["name"].split()[0], agent=AGENT_NAME, store=STORE_NAME)
            turn = self._begin_turn("greeting")
            message = {"role": "assistant", "content": text}
            self.messages.append(message)
            turn.messages.append(message)
            turn.task = asyncio.create_task(self._speak_only(turn, message), name=f"turn-{turn.id}")
        else:
            await self._set_state("listening")

    # ------------------------------------------------------------------ #
   #  Sending                                                             #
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
        await self._send({
            "type": "account.updated",
            "account": {"customer": self.customer, "cases": self.call_cases},
        })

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
                self._set_voice(event.get("voice", self.voice_choice), event.get("description", self.voice_description))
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
                and turn.first_audio_at is None and turn.first_text_at is None and not turn.tool_calls):
            # The caller paused, then went on talking before we said anything:
            # it is one utterance. Drop this turn and transcribe both parts together.
            await self._cancel_turn()
            turn.finished = True
            if turn.user_message is not None:
                self.messages = [m for m in self.messages if m is not turn.user_message]
            self.messages = [m for m in self.messages if not any(m is t for t in turn.messages)]
            self.carry_audio = turn.audio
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
                    await self._speak_only(turn, {"role": "assistant", "content": NOT_HEARD[self.call_language]})
                    return
                if not text:
                    if speech_ms >= 800:
                        # Real speech that Whisper could not make out: ask again.
                        await self._speak_only(turn, {"role": "assistant", "content": NOT_HEARD[self.call_language]})
                    else:
                        turn.finished = True
                        await self._settle_state()
                    return
            elif self.settings.inline_reply_language:
                pass   # the main reply decides it
            elif self.settings.stt_engine == "hima" and self.language_mode == "auto":
                self.call_language, _ = await self._reply_language(text or "")
            else:
                self._note_language_from_text(text or "")
            # Tell the model which language the caller is speaking, and whether
            # they cut its last reply short (see the prompt).
            note = f"{self.interruption_note} " if self.interruption_note else ""
            turn.note, self.interruption_note = self.interruption_note, None
            lang_name = LANGUAGE_NAMES[self.call_language]
            # The speaker that will actually talk this turn decides the grammar gender.
            speaker = self.voice_choice if self.voice_choice and SPEAKER_LANGUAGE.get(self.voice_choice) == self.call_language else SPEAKERS[self.call_language]
            you = "female" if gender_for(speaker) == "F" else "male"
            if self.settings.inline_reply_language and self.language_mode == "auto":
                first = not any(m["role"] == "user" for m in self.messages)
                prefix = f"{reply_language.inline_prefix(self.call_language, first)} (You are {you}; use {you} forms for yourself.)"
            else:
                prefix = f"[{lang_name}] (Reply only in {lang_name}. You are {you}; use {you} forms for yourself.)"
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
        if self.settings.stt_engine == "hima":
            return await self._transcribe_hima(turn, audio)
        started = time.monotonic()
        if self.language_mode != "auto":
            text, _ = await self._whisper(audio, self.language_mode)
            language = self.language_mode
        else:
            text, language = await self._whisper(audio, None)
            if language not in LANGUAGES:
                # Some other language: Urdu/Nepali/Marathi usually means Hindi;
                # anything else (or noise) is re-read as the language of the call so far.
                target = WHISPER_ALIASES.get(language or "", self.call_language)
                logger.info("whisper detected %r; re-transcribing as %r", language, target)
                text, _ = await self._whisper(audio, target)
                language = target
        turn.stt_ms = (time.monotonic() - started) * 1000
        text = text.strip()
        if not text:
            return ""
        if text.lower().strip(" .!?") in {j.strip(" .!?") for j in _WHISPER_JUNK} and speech_ms < 1500:
            logger.info("dropping likely non-speech transcript %r (%.0f ms of speech)", text, speech_ms)
            return ""
        if language in LANGUAGES and self.language_mode == "auto":
            self.call_language = language
        await self._send({"type": "user.transcript", "turn_id": turn.id, "text": text, "source": "speech",
                          "language": language, "stt_ms": round(turn.stt_ms)})
        logger.info("turn %d heard (%s, %.0f ms): %s", turn.id, language, turn.stt_ms, text)
        return text

    async def _transcribe_hima(self, turn: Turn, audio: np.ndarray) -> str:
        """Hima on the STT server (STT_ENGINE=hima). The server limits Hima to our 7 languages, so nothing is re-read
        here; the language the agent replies in is Qwen's decision from the conversation (as tested in Phase 2a)."""
        started = time.monotonic()
        pinned = None if self.language_mode == "auto" else self.language_mode
        data = {"model": self.settings.hima_model, "response_format": "json"}
        if pinned:
            data["language"] = pinned
        elif any(m["role"] == "user" for m in self.messages):
            # The call's current language, as a hint: the server keeps it unless Hima clearly hears another language
            # (HIMA_KEEP_MARGIN on the server; ignored when that is 0). Not sent before the caller's first turn.
            data["call_language"] = self.call_language
        attempts = 2 if self.settings.stt_retry else 1
        for attempt in range(attempts):
            last = attempt + 1 == attempts
            try:
                async with _track("stt"):   # TEMP-CONCURRENCY-TEST
                    response = await self.http.post(
                        f"{self.settings.hima_url}/v1/audio/transcriptions",
                        data=data,
                        files={"file": ("speech.wav", _wav_bytes(audio, VAD_RATE), "audio/wav")},
                        timeout=self.settings.hima_timeout_s if self.settings.stt_retry else 30,
                    )
            except httpx.TimeoutException:
                if not self.settings.stt_retry:
                    raise
                reason = f"no answer within {self.settings.hima_timeout_s:g} s"
            else:
                if response.status_code not in (503, 504) or not self.settings.stt_retry:
                    break
                reason = f"HTTP {response.status_code}"
            if last:
                raise STTBusy(reason + (" (after one retry)" if attempts > 1 else ""))
            logger.info("turn %d: STT %s; retrying in %d ms", turn.id, reason, self.settings.stt_retry_delay_ms)
            await asyncio.sleep(self.settings.stt_retry_delay_ms / 1000)
        response.raise_for_status()
        body = response.json()
        turn.stt_ms = (time.monotonic() - started) * 1000
        text, language = (body.get("text") or "").strip(), body.get("language")
        if not text:
            return ""
        by = "pinned"
        if pinned is None and self.settings.inline_reply_language:
            by = "inline (read from the reply)"
        elif pinned is None:
            t_lang = time.monotonic()
            self.call_language, by = await self._reply_language(text)
            turn.language_ms = (time.monotonic() - t_lang) * 1000
        await self._send({"type": "user.transcript", "turn_id": turn.id, "text": text, "source": "speech",
                          "language": language, "reply_language": None if by.startswith("inline") else self.call_language,
                          "reply_language_by": by,
                          "stt_ms": round(turn.stt_ms)})
        logger.info("turn %d heard (%s, %.0f ms; reply in %s by %s): %s", turn.id, language, turn.stt_ms,
                    self.call_language, by, text)
        return text

    # -- reply language (with Hima) --------------------------------------- #

    def _history(self) -> list[tuple[str, str]]:
        """What was said so far, without the notes added for the model."""
        out = []
        for m in self.messages:
            content = m.get("content")
            if m["role"] == "user" and content and content != TOOL_NUDGE:
                out.append(("Caller", _USER_PREFIX.sub("", content)))
            elif m["role"] == "assistant" and content:
                out.append(("Agent", content))
        return out

    async def _reply_language(self, text: str) -> tuple[str, str]:
        """(language, who decided): Qwen, or the script of the words if Qwen does not answer within 5 s."""
        before = self.call_language
        try:
            response = await self.llm.post("/chat/completions", timeout=5,
                                           json=reply_language.payload(self.settings.llm_model, self._history(), before, text))
            response.raise_for_status()
            return reply_language.parse(response.json()["choices"][0]["message"]["content"], before), "qwen"
        except Exception as exc:   # noqa: BLE001
            lang = voice_for(text, before) or before
            logger.warning("language decision failed (%s); using the script: %s", exc, lang)
            return lang, "script (Qwen did not answer)"

    async def _whisper(self, audio: np.ndarray, language: str | None) -> tuple[str, str | None]:
        data = {"model": self.settings.stt_model, "response_format": "verbose_json", "temperature": "0"}
        if language:
            data["language"] = language
        async with _track("stt"):   # TEMP-CONCURRENCY-TEST
            response = await self.http.post(
                f"{self.settings.stt_url}/v1/audio/transcriptions",
                data=data,
                files={"file": ("speech.wav", _wav_bytes(audio, VAD_RATE), "audio/wav")},
                timeout=120,
            )
        response.raise_for_status()
        body = response.json()
        detected = (body.get("language") or language or "").lower()
        names = {name.lower(): code for code, name in LANGUAGE_NAMES.items()}
        detected = names.get(detected, detected)
        return body.get("text") or "", detected or None

    async def _set_language_tool(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Switch the call to the language the caller asked for. The model calls this."""
        code = str(arguments.get("language") or "").lower()
        if code not in LANGUAGES:
            return {"status": "failed", "reason": f"language must be one of {', '.join(LANGUAGES)}"}
        self._set_language_mode(code)
        logger.info("caller asked for %s; keeping that language", code)
        await self._send({"type": "language", "language": code})
        name = LANGUAGE_NAMES[code]
        return {"status": "ok", "language": code,
                "message": f"Language switched to {name}. Reply to the caller in {name} only."}

    def _note_language_from_text(self, text: str) -> None:
        if self.language_mode != "auto":
            return
        lang = voice_for(text, self.call_language)
        if lang:
            self.call_language = lang

    def _reply_in_note(self) -> str:
        """Added to tool results so the reply language is read when the reply is written, not when the turn began."""
        if self.settings.inline_reply_language and self.language_mode == "auto":
            turn = self.turn
            if turn is None or turn.reply_language is None:
                return reply_language.INLINE_TOOL_NOTE
            reply_in = LANGUAGE_NAMES.get(turn.reply_language, "English")
            return f"\nReply to the caller in {reply_in} only."
        reply_in = LANGUAGE_NAMES.get(self.call_language, "English")
        return f"\nReply to the caller in {reply_in} only."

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
            if (self.chat_tools and turn.continuations < MAX_CONTINUATIONS and turn.tool_rounds < MAX_TOOL_ROUNDS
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
            "stream": True,
            "max_tokens": s.max_output_tokens,
            "temperature": s.llm_temperature,
            "top_p": 0.8,
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": s.llm_thinking},
            # Ollama ignores chat_template_kwargs; this is what turns thinking off there.
            "reasoning_effort": "medium" if s.llm_thinking else "none",
        }
        # An empty tools list is rejected by some servers, and there is nothing
        # to call until the predictor tools are filled in.
        if self.chat_tools:
            payload["tools"] = self.chat_tools
            payload["tool_choice"] = tool_choice
        message: dict[str, Any] = {"role": "assistant", "content": ""}
        turn.messages.append(message)
        splitter = SentenceSplitter(first_segment=not any(not seg.holding for seg in turn.segments))
        spoken_upto = 0
        calls: dict[int, dict[str, Any]] = {}
        filler_checked = False
        finish_reason = None
        request_at = time.monotonic()
        turn.llm_rounds += 1
        if turn.text and not turn.text.endswith(" "):
            turn.text += " "

        async with self.llm.stream("POST", "/chat/completions", json=payload) as response, _track("llm", turn, "test_llm_ms"):  # TEMP-CONCURRENCY-TEST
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
                    turn.llm_ttft_ms = (turn.llm_first_token_at - request_at) * 1000
                    logger.info("turn %d: first LLM token after %.0f ms", turn.id, (turn.llm_first_token_at - request_at) * 1000)
                piece = delta.get("content")
                if piece and not message["content"]:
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

        for sentence in splitter.flush():
            spoken_upto = await self._queue_sentence(turn, message, sentence, spoken_upto)
        message["content"] = message["content"].rstrip()
        if finish_reason != "stop" and not (finish_reason == "tool_calls" and calls):
            logger.warning("turn %d: LLM stream ended with finish_reason=%r after %r", turn.id, finish_reason,
                           message["content"][-80:])
            if finish_reason == "length":
                await self._send({
                    "type": "error",
                    "message": f"Reply cut off: the model hit the output limit ({self.settings.max_output_tokens} tokens).",
                })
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
        if not normalize_for_speech(segment.text):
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
        phrases = HOLDING_PHRASES.get(lang) or HOLDING_PHRASES["en"]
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
        if name == "set_language":
            result = await self._set_language_tool(shown_args if isinstance(shown_args, dict) else {})
        elif self.settings.tools_mode == "remote":
            result = await self._call_remote(name, shown_args if isinstance(shown_args, dict) else {})
        else:
            result = self.tools.call(name, raw_args)
        if isinstance(shown_args, dict):
            note_panel_cases(self.call_cases, shown_args, result)
        elapsed_ms = (time.perf_counter() - started) * 1000
        turn.tool_calls.append(name)
        logger.info("tool %s(%s) -> %s", name, raw_args, json.dumps(result)[:300])
        await self._send({"type": "tool.result", "turn_id": turn.id, "call_id": call["id"], "name": name,
                          "result": result, "duration_ms": round(elapsed_ms, 1)})
        self.messages.append({"role": "tool", "tool_call_id": call["id"],
                              "content": json.dumps(result, ensure_ascii=False) + self._reply_in_note()})

    async def _call_remote(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """POST /tools/run on the other server. The result JSON is what the model reads."""
        url = self.settings.tools_url
        if not url:
            logger.warning("TOOLS_MODE=remote but TOOLS_URL is empty")
            return {"status": "failed", "reason": "system_unavailable"}
        payload = {"tool": name, "call_id": self.call_id, "arguments": arguments}
        try:
            response = await self.http.post(f"{url}/tools/run", json=payload, timeout=8)
            if response.status_code != 200:
                logger.warning("remote tool %s returned %s", name, response.status_code)
                return {"status": "failed", "reason": "system_unavailable"}
            data = response.json()
        except Exception as exc:
            logger.warning("remote tool %s failed: %s", name, exc)
            return {"status": "failed", "reason": "system_unavailable"}
        return data if isinstance(data, dict) else {"status": "failed", "reason": "system_unavailable"}

    # -- text to speech --------------------------------------------------- #

    def _segment_language(self, turn: Turn, seg: Segment) -> str:
        """TTS language of a segment. Inline mode: read from the reply's script. The first segment with an Indian
        script sets the turn's language (Latin-only text before it counts as English); a holding phrase only uses its
        own script. Otherwise: the call language decided before the reply."""
        if not (self.settings.inline_reply_language and self.language_mode == "auto"):
            return self.call_language
        lang = reply_language.language_of_reply(seg.text)
        if seg.holding:
            return lang or self.call_language
        if lang and (lang != "en" or turn.reply_language is None):
            turn.reply_language = lang
        return turn.reply_language or self.call_language

    async def _speaker(self, turn: Turn) -> None:
        """Synthesise queued segments in order and stream their audio to the client."""
        while True:
            seg = await turn.speech.get()
            if seg is None:
                return
            text = normalize_for_speech(seg.text)
            voice = self._voice_for_lang(self._segment_language(turn, seg))
            seg.audio_start_ms = turn.audio_ms
            carry = b""
            seg_t0, seg_first = time.monotonic(), True   # TEMP-CONCURRENCY-TEST
            try:
                async with self.http.stream(
                    "POST", f"{self.settings.tts_url}/v1/audio/speech",
                    json={"input": text, "voice": voice, "sample_rate": OUTPUT_RATE,
                          "temperature": self.tts_temperature},
                    timeout=httpx.Timeout(120, connect=5),
                ) as response, _track("tts", turn, "test_tts_ms"):   # TEMP-CONCURRENCY-TEST
                    if response.status_code != 200:
                        body = (await response.aread()).decode(errors="replace")[:200]
                        logger.warning("TTS failed (%s) for %r: %s", response.status_code, text[:60], body)
                        await self._send({"type": "error", "message": f"Text-to-speech failed: {body}"})
                        continue
                    async for chunk in response.aiter_bytes():
                        if seg_first:   # TEMP-CONCURRENCY-TEST
                            seg_first = False
                            if turn.tts_first_ms is None:
                                turn.tts_first_ms = (time.monotonic() - seg_t0) * 1000
                            turn.test_tts_first_ms += (time.monotonic() - seg_t0) * 1000
                        chunk = carry + chunk
                        usable = len(chunk) & ~1
                        carry = chunk[usable:]
                        if usable:
                            seg.audio_ms += await self._emit_audio(turn, chunk[:usable])
            except httpx.HTTPError as exc:
                logger.warning("TTS request failed for %r: %s", text[:60], exc)
                await self._send({"type": "error", "message": f"Text-to-speech unavailable: {exc}"})
            finally:
                seg.done = True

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
        self._short_answer_window(turn.text.strip().endswith(("?", "？")))
        if self.settings.inline_reply_language and self.language_mode == "auto" and turn.kind != "greeting":
            spoken = " ".join(seg.text for seg in turn.segments if not seg.holding)
            lang = reply_language.language_of_reply(spoken)
            if lang:
                turn.reply_language = self.call_language = lang
        metrics = {
            "stt_ms": round(turn.stt_ms) if turn.stt_ms is not None else None,
            "llm_first_token_ms": round((turn.llm_first_token_at - turn.started_at) * 1000) if turn.llm_first_token_at else None,
            "first_text_ms": round((turn.first_text_at - turn.started_at) * 1000) if turn.first_text_at else None,
            "first_audio_ms": round((turn.first_audio_at - turn.started_at) * 1000) if turn.first_audio_at else None,
            "generation_ms": round((now - turn.started_at) * 1000),
            "language_ms": round(turn.language_ms) if turn.language_ms is not None else None,
            "llm_ttft_ms": round(turn.llm_ttft_ms) if turn.llm_ttft_ms is not None else None,
            "tts_first_ms": round(turn.tts_first_ms) if turn.tts_first_ms is not None else None,
            "llm_rounds": turn.llm_rounds,
            # TEMP-CONCURRENCY-TEST
            "llm_ms": round(turn.test_llm_ms), "tts_ms": round(turn.test_tts_ms),
            "tts_first_chunk_ms": round(turn.test_tts_first_ms),
        }
        await self._send({"type": "assistant.done", "turn_id": turn.id, "text": turn.text.strip(),
                          "audio_ms": round(turn.audio_ms), "tools": turn.tool_calls, "metrics": metrics,
                          "reply_language": turn.reply_language or self.call_language})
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
