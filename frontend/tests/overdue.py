"""Does the agent point out late orders by itself? Typed questions that never mention lateness.

1. Store data made 9 days ago but marked as today's, so it is not refreshed: Maya's headphones (out for
   delivery) and smart watch (processing) are past their expected dates.
2. Fresh data: nothing is late, so nothing should be called late.
Puts fresh data back at the end. Needs the page running (frontend/ctl.sh start).

usage: python3 frontend/tests/overdue.py [--list]
"""
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

FRONT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRONT))
from store import db  # noqa: E402

DB = FRONT / "data" / "store.db"
QUESTIONS = [
    ("gulf", "en", "What orders do I have open right now?"),
    ("gulf", "en", "Where is my headphones order?"),
    ("gulf", "en", "What's happening with my smart watch order?"),
    ("th", "auto", "ช่วยเช็คออเดอร์หูฟังของฉันหน่อยค่ะ"),
    ("my", "auto", "Boleh semak pesanan fon kepala saya?"),
    ("gulf", "auto", "ممكن تشيك على طلب السماعات حقي؟"),
]
FRESH = QUESTIONS[:3]
if "--list" in sys.argv:     # only the open-orders question, 4 times each way
    QUESTIONS = FRESH = [QUESTIONS[0]] * 4


def ask(country: str, language: str, text: str) -> str:
    r = subprocess.run([sys.executable, str(FRONT / "tests/call.py"), "--country", country, "--stt", "coherear", "--compare", "",
                        "--language", language, "--wait", "40", f"text:{text}"], capture_output=True, text=True, timeout=120)
    out = r.stdout.split(">>", 1)[-1]
    return out[out.find("AGENT:") + 6:].rsplit("{'stt_ms'", 1)[0].strip() if "AGENT:" in out else "(no reply) " + r.stderr[-300:]


def run(label: str, questions) -> None:
    print(f"\n######## {label}")
    for country, language, text in questions:
        print(f"\n[{country}] {text}\n   -> {ask(country, language, text)}")


now = datetime.now()
db.seed(DB, now - timedelta(days=9))
with sqlite3.connect(DB) as c:
    c.execute("UPDATE meta SET value = ? WHERE key = 'seeded_on'", (now.date().isoformat(),))
    print("Maya's open orders:", list(c.execute("SELECT id, status, estimated_delivery FROM orders WHERE customer_id = 1 "
                                                "AND status NOT IN ('delivered', 'cancelled')")))
try:
    run("Data from 9 days ago: two orders are late", QUESTIONS)
finally:
    db.seed(DB, now)
with sqlite3.connect(DB) as c:
    print("\nMaya's open orders:", list(c.execute("SELECT id, status, estimated_delivery FROM orders WHERE customer_id = 1 "
                                                  "AND status NOT IN ('delivered', 'cancelled')")))
run("Fresh data: nothing is late", FRESH)
