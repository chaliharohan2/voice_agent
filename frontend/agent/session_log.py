"""Log of every caller turn, for scoring later: sessions/<session>/turn_NNN.{json,wav} and the tester's marks in
turn_NNN.feedback.json. logs_to_manifest.py turns them into the cs_inhouse_v0 eval set."""
from __future__ import annotations

import json
import os
import re
import secrets
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

SESSIONS = Path(os.environ.get("SESSIONS_DIR") or Path(__file__).resolve().parent.parent / "sessions")   # SESSIONS_DIR: load tests
_ID = re.compile(r"^\d{8}_\d{6}_[0-9a-f]{4}$")


def _write(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


class SessionLog:
    def __init__(self) -> None:
        self.id = f"{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(2)}"
        self.dir = SESSIONS / self.id
        self.turns: dict[int, dict[str, Any]] = {}

    def update(self, turn_id: int, *, audio: np.ndarray | None = None, rate: int = 16_000, **fields: Any) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        row = self.turns.setdefault(turn_id, {"session": self.id, "turn_id": turn_id, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "results": {}})
        stem = self.dir / f"turn_{turn_id:03d}"
        if audio is not None:
            with wave.open(str(stem) + ".wav", "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(audio.astype("<i2", copy=False).tobytes())
            row.update(audio=f"turn_{turn_id:03d}.wav", duration=round(audio.size / rate, 3))
        row.update(fields)
        _write(stem.with_suffix(".json"), row)

    def result(self, turn_id: int, model: str, result: dict[str, Any]) -> None:
        self.turns.get(turn_id, {}).get("results", {})[model] = result
        self.update(turn_id)


def save_feedback(session: str, turn_id: int, feedback: dict[str, Any]) -> None:
    """Raises FileNotFoundError for an unknown turn."""
    if not _ID.match(session) or not (SESSIONS / session / f"turn_{turn_id:03d}.json").is_file():
        raise FileNotFoundError(f"{session} turn {turn_id}")
    _write(SESSIONS / session / f"turn_{turn_id:03d}.feedback.json", feedback)
