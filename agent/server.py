"""HTTP + WebSocket API for the voice agent.

    GET  /                    web UI
    GET  /api/health          agent, speech-to-text, LLM and text-to-speech status
    GET  /api/customers       demo customers you can sign in as
    GET  /api/account/{id}    name and complaint cases for one customer
    GET  /api/tools           the tool definitions given to the model
    POST /api/reset           restore the synthetic store data
    WS   /ws/voice            live voice conversation (see README, "WebSocket API")
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from store import db
from store.db import STORE_NAME
from store.prompts import AGENT_NAME
from store.tools import account_snapshot, list_customers, schemas_for
from tts_server.voices import list_voices

from .config import Settings
from .session import INFLIGHT, VoiceSession  # TEMP-CONCURRENCY-TEST (INFLIGHT)
from .test_system import snapshot as test_system_snapshot  # TEMP-CONCURRENCY-TEST
from .vad import SileroVAD

logger = logging.getLogger("voice_agent.server")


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
            app.state.http = httpx.AsyncClient(limits=httpx.Limits(max_connections=256, max_keepalive_connections=8))
            headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
            app.state.llm = httpx.AsyncClient(
                base_url=settings.llm_url.rstrip("/"), headers=headers,
                timeout=httpx.Timeout(120, connect=10), http2=False,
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
    async def health() -> dict:
        stt, llm, tts = await asyncio.gather(
            _probe(app.state.http, f"{settings.active_stt_url}/health"),
            _probe(app.state.llm, "/models"),
            _probe(app.state.http, f"{settings.tts_url}/health"),
        )
        services = {"stt": stt, "llm": llm, "tts": tts}
        return {
            "agent": "ok",
            "model_server": "ready" if all(services.values()) else "unavailable",
            "services": {k: "ready" if v else "unavailable" for k, v in services.items()},
            "models": {"stt": settings.active_stt_model, "llm": settings.llm_model, "tts": "ai4bharat/indic-parler-tts"},
            "store": STORE_NAME,
            "assistant": AGENT_NAME,
            "tools": settings.tools_mode,
        }

    @app.get("/api/test_metrics")   # TEMP-CONCURRENCY-TEST
    def test_metrics() -> dict:
        return dict(INFLIGHT)

    @app.get("/api/test_system")   # TEMP-CONCURRENCY-TEST
    def test_system() -> dict:
        return test_system_snapshot(settings.llm_url, settings.llm_model)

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
        return schemas_for(settings.tools_mode)

    @app.get("/api/voices")
    def voices() -> list[dict]:
        return list_voices()

    @app.post("/api/reset")
    def reset() -> dict:
        db.seed(settings.db_path)
        return {"status": "reset"}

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

    app.mount("/static", StaticFiles(directory=settings.web_dir), name="static")
    return app
