"""Run the voice agent backend:  python -m agent

Serves the same app twice: HTTPS (for browsers on other machines, which need a
secure page to use the microphone) and plain HTTP (for API clients and
localhost).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal

import uvicorn

from .config import Settings
from .server import create_app
from .tls import ensure_certificate, local_addresses


class _Server(uvicorn.Server):
    """uvicorn server that leaves signal handling to us (we run two of them)."""

    @contextlib.contextmanager
    def capture_signals(self):
        yield


async def _serve(settings: Settings) -> None:
    app = create_app(settings)
    cert, key = ensure_certificate(settings.cert_dir)
    common = dict(host=settings.host, log_level="info", ws_max_size=32 * 1024 * 1024)
    servers = [
        _Server(uvicorn.Config(app, port=settings.http_port, **common)),
        _Server(uvicorn.Config(app, port=settings.https_port, ssl_certfile=str(cert), ssl_keyfile=str(key), **common)),
    ]

    loop = asyncio.get_running_loop()

    def stop() -> None:
        for server in servers:
            server.should_exit = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop)

    lan = [a for a in local_addresses() if a != "127.0.0.1"]
    print("\nVoice agent is starting.", flush=True)
    print(f"  Speech-to-text: {settings.active_stt_url}  ({settings.active_stt_model}, STT_ENGINE={settings.stt_engine})")
    print(f"  LLM           : {settings.llm_url}  ({settings.llm_model})")
    print(f"  Text-to-speech: {settings.tts_url}  (ai4bharat/indic-parler-tts)")
    for address in lan:
        print(f"  Web UI (LAN) : https://{address}:{settings.https_port}/   <- open this from your laptop")
    print(f"  Web UI (here): http://localhost:{settings.http_port}/")
    for address in lan:
        print(f"  WebSocket API: ws://{address}:{settings.http_port}/ws/voice  or  wss://{address}:{settings.https_port}/ws/voice")
    print(flush=True)

    await asyncio.gather(*(server.serve() for server in servers))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)   # one line per health check otherwise
    settings = Settings()
    if not settings.llm_url:
        raise SystemExit("LLM_URL is not set. Put the LLM server's OpenAI-compatible base URL in .env "
                         "(see .env.example), e.g. LLM_URL=http://<host>:8000/v1")
    asyncio.run(_serve(settings))


if __name__ == "__main__":
    main()
