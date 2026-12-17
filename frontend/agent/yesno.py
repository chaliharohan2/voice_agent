"""Yes/no recording page (Step 3b.1): testers record each word of data/yesno/words.json 3 times.

    GET  /record               the page
    GET  /api/yesno/words      the word list
    POST /api/yesno/upload     one take: WAV file + speaker, language, word index, take
Takes are saved as data/yesno/recordings/<speaker>/<lang>_<word index>_<take>.wav (16 kHz mono, as recorded, with the
silence around the word) plus one line in data/yesno/recordings/takes.jsonl. Saving a take again replaces the file.
"""
from __future__ import annotations

import io
import json
import re
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

PROJECT = Path(__file__).resolve().parents[2]
WORDS_FILE = PROJECT / "data" / "yesno" / "words.json"
OUT = PROJECT / "data" / "yesno" / "recordings"
_lock = threading.Lock()
router = APIRouter()


def words() -> dict:
    return {k: v for k, v in json.loads(WORDS_FILE.read_text()).items() if not k.startswith("_")}


@router.get("/record")
def page() -> FileResponse:
    return FileResponse(Path(__file__).resolve().parents[1] / "web" / "record.html", headers={"Cache-Control": "no-cache"})


@router.get("/api/yesno/words")
def word_list() -> dict:
    return words()


@router.post("/api/yesno/upload")
async def upload(file: UploadFile = File(...), speaker: str = Form(...), lang: str = Form(...), word: int = Form(...),
                 take: int = Form(...), native: str = Form("")) -> dict:
    W = words()
    slug = re.sub(r"[^a-z0-9]+", "-", speaker.strip().lower()).strip("-")[:40]
    if not slug or lang not in W or not 0 <= word < len(W[lang]) or not 1 <= take <= 9:
        raise HTTPException(400, "bad speaker, language, word or take")
    try:
        x, sr = sf.read(io.BytesIO(await file.read()), dtype="float32")
    except Exception:
        raise HTTPException(400, "not a WAV file")
    x = x.mean(1) if x.ndim > 1 else x
    if not 0.3 <= len(x) / sr <= 15:
        raise HTTPException(400, "take must be 0.3-15 s")
    if sr != 16000:
        x = soxr.resample(x, sr, 16000)
    text, pol, hint = W[lang][word]
    d = OUT / slug
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{lang}_{word:02d}_{take}.wav"
    sf.write(path, np.clip(x, -1, 1), 16000, subtype="PCM_16")
    row = {"speaker": slug, "lang": lang, "word_index": word, "text": text, "polarity": pol, "take": take, "native_lang": native,
           "wav": str(path.relative_to(PROJECT)), "seconds": round(len(x) / 16000, 2), "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    with _lock, open(OUT / "takes.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"status": "saved", "seconds": row["seconds"]}
