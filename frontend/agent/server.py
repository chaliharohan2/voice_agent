"""HTTP + WebSocket API for the voice agent.

    GET  /                    web UI
    GET  /api/health          agent, speech-to-text, LLM and text-to-speech status
    GET  /api/customers       demo customers you can sign in as
    GET  /api/account/{id}    orders, returns and tickets for one customer
    GET  /api/tools           the tool definitions given to the model
    GET  /api/countries       countries with their languages, default models and things to try
    GET  /api/voices          India: Parler speakers per language, with default descriptions
    POST /api/reset           restore the synthetic store data
    GET  /api/stt             speech models: status and free memory
    POST /api/stt/{key}/load  start one (refused if memory is short); /unload stops it
    GET  /api/tts             voice models: status, engine, voices
    POST /api/tts/{key}/load  start one; any other voice model is stopped first. /unload stops it
    POST /api/feedback        the tester's marks for one turn
    GET  /record              yes/no word recording page (agent/yesno.py)
    WS   /ws/voice            live voice conversation (see README, "WebSocket API")
"""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from store import db
from store.db import STORE_NAME
from store.prompts import AGENT_NAME
from store.tools import TOOL_SCHEMAS, account_snapshot, list_customers
from tts_server.voices import list_voices

from . import markets, session_log, stt_models, tts_models
from .config import Settings
from .session import VoiceSession
from .vad import SileroVAD

logger = logging.getLogger("voice_agent.server")


class Feedback(BaseModel):
    session: str
    turn_id: int
    marks: dict[str, Literal["correct", "wrong"]] = {}     # per model
    reference: str = ""                                    # what was really said, if typed
    language: str | None = None                            # main language spoken
    right_reply_language: str | None = None                # the language the agent should have replied in
    noise: bool = False                                    # background noise or TV in this turn


load_lock = threading.Lock()   # two starts at once must not both pass the memory check


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # The app is served on two ports (http and https), so this runs twice:
        # set the shared pieces up on first entry and tear them down on last exit.
        app.state.servers = getattr(app.state, "servers", 0) + 1
        if app.state.servers == 1:
            db.ensure_seeded(settings.db_path)
            app.state.vad = SileroVAD()
            app.state.http = httpx.AsyncClient(limits=httpx.Limits(max_connections=32, max_keepalive_connections=8))
            headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
            app.state.llm = httpx.AsyncClient(
                base_url=settings.llm_url.rstrip("/"), headers=headers,
                timeout=httpx.Timeout(60, connect=10), http2=False,
            )
        yield
        app.state.servers -= 1
        if app.state.servers == 0:
            await app.state.http.aclose()
            await app.state.llm.aclose()

    app = FastAPI(title="Voice agent", lifespan=lifespan, docs_url="/api/docs", redoc_url=None)
    app.state.settings = settings

    def _conn():
        return db.connect(settings.db_path)

    async def _probe(client: httpx.AsyncClient, url: str) -> bool:
        try:
            return (await client.get(url, timeout=3)).status_code == 200
        except httpx.HTTPError:
            return False

    @app.get("/api/health")
    async def health(country: str = markets.DEFAULT) -> dict:
        def ready(models) -> bool:
            return any(models.status(k) == "ready" for k, m in models.MODELS.items() if country in m["countries"])

        stt, llm, tts = await asyncio.gather(
            asyncio.to_thread(ready, stt_models),
            _probe(app.state.llm, "/models"),
            _probe(app.state.http, f"{settings.tts_url}/health") if country == "in" else asyncio.to_thread(ready, tts_models),
        )
        services = {"stt": stt, "llm": llm, "tts": tts}
        return {
            "agent": "ok",
            "model_server": "ready" if all(services.values()) else "unavailable",
            "services": {k: "ready" if v else "unavailable" for k, v in services.items()},
            "models": {"stt": list(stt_models.MODELS), "llm": settings.llm_model, "tts": tts_models.current()},
            "store": STORE_NAME,
            "assistant": AGENT_NAME,
        }

    @app.get("/api/customers")
    def customers() -> list[dict]:
        conn = _conn()
        try:
            return list_customers(conn)
        finally:
            conn.close()

    @app.get("/api/account/{customer_id}")
    def account(customer_id: int) -> dict:
        conn = _conn()
        try:
            snapshot = account_snapshot(conn, customer_id)
        finally:
            conn.close()
        if snapshot is None:
            raise HTTPException(404, "Unknown customer")
        return snapshot

    @app.get("/api/tools")
    def tools() -> list[dict]:
        return TOOL_SCHEMAS

    @app.get("/api/countries")
    def countries() -> list[dict]:
        return markets.public()

    @app.get("/api/voices")
    def voices() -> list[dict]:
        return list_voices()

    @app.post("/api/reset")
    def reset() -> dict:
        db.seed(settings.db_path)
        return {"status": "reset"}

    @app.get("/api/stt")
    def stt_status() -> dict:
        return stt_models.snapshot()

    def _known(key: str) -> None:
        if key not in stt_models.MODELS:
            raise HTTPException(404, "Unknown model")

    @app.post("/api/stt/{key}/load")
    def stt_load(key: str) -> dict:
        _known(key)
        with load_lock:
            problem = stt_models.load(key)
        if problem:
            raise HTTPException(409, problem)
        return stt_models.snapshot()

    @app.post("/api/stt/{key}/unload")
    def stt_unload(key: str) -> dict:
        _known(key)
        stt_models.unload(key)
        return stt_models.snapshot()

    @app.get("/api/tts")
    def tts_status() -> dict:
        return tts_models.snapshot()

    @app.post("/api/tts/{key}/load")
    def tts_load(key: str) -> dict:
        if key not in tts_models.MODELS:
            raise HTTPException(404, "Unknown model")
        with load_lock:
            problem = tts_models.load(key)
        if problem:
            raise HTTPException(409, problem)
        return tts_models.snapshot()

    @app.post("/api/tts/{key}/unload")
    def tts_unload(key: str) -> dict:
        if key not in tts_models.MODELS:
            raise HTTPException(404, "Unknown model")
        with load_lock:
            tts_models.unload(key)
        return tts_models.snapshot()

    @app.post("/api/feedback")
    def feedback(body: Feedback) -> dict:
        try:
            session_log.save_feedback(body.session, body.turn_id, body.model_dump(exclude={"session", "turn_id"}))
        except FileNotFoundError:
            raise HTTPException(404, "Unknown turn")
        return {"status": "saved"}

    @app.websocket("/ws/voice")
    async def voice(ws: WebSocket) -> None:
        session = VoiceSession(ws, settings, app.state.vad, app.state.http, app.state.llm)
        await session.run()

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(settings.web_dir / "index.html", headers={"Cache-Control": "no-cache"})

    @app.exception_handler(404)
    async def not_found(_, exc):
        return JSONResponse({"detail": getattr(exc, "detail", "Not found")}, status_code=404)

    from . import yesno
    app.include_router(yesno.router)

    app.mount("/static", StaticFiles(directory=settings.web_dir), name="static")
    return app
