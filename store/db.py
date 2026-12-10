"""Local SQLite data for complaint cases.

There is one caller, Vaneet, and he is not stored in this database. His details
live in the environment, the same values the other server uses. This file only
keeps cases: the two open tickets he already has, plus any a local tool logs.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from pathlib import Path

STORE_NAME = "Theobroma"

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "store.db"

SCHEMA = """
CREATE TABLE cases (
    id TEXT PRIMARY KEY,               -- C-YYYYMMDD-NNNNNN
    complaint TEXT NOT NULL,
    status TEXT NOT NULL,              -- open | in_progress | resolved
    created_at TEXT NOT NULL,
    customer_id INTEGER NOT NULL DEFAULT 0   -- TEMP-CONCURRENCY-TEST: 0 = shared starting data, else the caller's own id
);
"""


def _open_tickets() -> list[str]:
    raw = os.environ.get("VOICE_MOCK_CALLER_OPEN_TICKETS", "C-20230726-000001,C-20230804-000002")
    return [part.strip() for part in raw.split(",") if part.strip()]


def connect(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _created_at(ticket: str) -> str:
    """C-20230726-000001 -> 2023-07-26T09:00:00. Anything else is logged now."""
    digits = ticket[2:10] if ticket.startswith("C-") and len(ticket) >= 10 else ""
    if len(digits) == 8 and digits.isdigit():
        return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}T09:00:00"
    return datetime.now().replace(microsecond=0).isoformat()


def seed(db_path: Path | str = DEFAULT_DB_PATH, now: datetime | None = None) -> None:
    """(Re)create the cases table. Drops the old customers table if it is still there.

    Tables are rebuilt in place, not by deleting the file, so a connection held
    by a live call keeps working after a reset.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(path)
    try:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("BEGIN IMMEDIATE")
        for table in ("cases", "customers"):
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        for statement in SCHEMA.split(";"):
            if statement.strip():
                conn.execute(statement)
        conn.executemany(
            "INSERT INTO cases (id, complaint, status, created_at, customer_id) VALUES (?,?,?,?,0)",   # TEMP-CONCURRENCY-TEST
            [(ticket, "Open ticket", "open", _created_at(ticket)) for ticket in _open_tickets()],
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.close()


def ensure_seeded(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Seed when the file is missing, still has customers, or has no cases."""
    path = Path(db_path)
    if path.exists():
        conn = connect(path)
        try:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            if "customers" not in tables and "cases" in tables:
                count = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
                # TEMP-CONCURRENCY-TEST: an old table without customer_id is rebuilt by seed() below
                has_owner = "customer_id" in {row[1] for row in conn.execute("PRAGMA table_info(cases)")}
                if count and has_owner:
                    return
        finally:
            conn.close()
    seed(path)


if __name__ == "__main__":
    seed()
    print(f"Seeded {DEFAULT_DB_PATH}")
