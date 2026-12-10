"""Tools the voice agent can call, plus the read-only helpers for the web panel.

The model sees two tools:

- create_ticket(summary, category)  logs a complaint as a case
- get_ticket_status(case_id?)   reads the status of the caller's cases

`identify_caller` is not a model tool. The session calls it in code when the
call starts, using the customer the page sent, so the greeting can use the name.

Each tool is a method on `StoreTools`, bound to one caller: the model never
passes a customer id, so it cannot read another customer's cases.

`TOOL_SCHEMAS` uses the OpenAI Realtime function format; the session converts
it to the Chat Completions format.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime
from typing import Any

STATUS_LABELS = {
    "open": "open, waiting to be reviewed",
    "in_progress": "in progress",
    "resolved": "resolved",
}

# Tools that change data. Only used to pick the holding phrase; there is no
# second confirmation step for a complaint.
WRITE_TOOLS: set[str] = {"create_ticket"}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "create_ticket",
        "description": (
            "Log a new complaint from the caller as a case. Use this when the caller reports a problem "
            "they want recorded. Returns the case number to read back to the caller."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "The caller's issue in one or two sentences, in English."},
                "category": {
                    "type": "string",
                    "enum": ["missing_product", "damaged", "wrong_item", "late_delivery", "quality", "other"],
                },
                "order_ref": {
                    "type": "string",
                    "description": "The order number, only if the caller gave one.",
                },
            },
            "required": ["summary", "category"],
        },
    },
    {
        "type": "function",
        "name": "get_ticket_status",
        "description": (
            "Check the status of a complaint. Pass ticket_number as the full number, for example "
            "C-20230726-000001. If the caller does not know it, leave ticket_number out to list their tickets. "
            "Never pass only the last digits."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ticket_number": {"type": "string", "description": "The full ticket number, if the caller gave one."},
            },
            "required": [],
        },
    },
]

# Same two tools, with the arguments the other server already expects.
REMOTE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "create_ticket",
        "description": (
            "Log a complaint for the caller. Use it once you know what went wrong. "
            "Returns the ticket number and how to say it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "The caller's issue in one or two sentences, in English."},
                "category": {
                    "type": "string",
                    "enum": ["missing_product", "damaged", "wrong_item", "late_delivery", "quality", "other"],
                },
                "order_ref": {
                    "type": "string",
                    "description": "The order number, only if the caller gave one.",
                },
            },
            "required": ["summary", "category"],
        },
    },
    {
        "type": "function",
        "name": "get_ticket_status",
        "description": (
            "Get the status of one ticket. Pass the full ticket number from this conversation, "
            "for example C-20261120-000009. Do not pass only the last digits."
        ),
        "parameters": {
            "type": "object",
            "properties": {"ticket_number": {"type": "string"}},
            "required": ["ticket_number"],
        },
    },
]


def schemas_for(mode: str) -> list[dict[str, Any]]:
    return REMOTE_TOOL_SCHEMAS if mode == "remote" else TOOL_SCHEMAS


def chat_tools_for(mode: str) -> list[dict[str, Any]]:
    """Chat Completions format. The schemas above are the flat Realtime format.

    set_language is handled by the session itself, so it is added on top of whichever
    store-tool set the mode selects.
    """
    return [
        {"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}}
        for tool in schemas_for(mode) + [SET_LANGUAGE_SCHEMA]
    ]


SET_LANGUAGE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "name": "set_language",
    "description": (
        "Switch the language you speak to the caller. Call this as soon as the caller clearly asks "
        "to be spoken to in a different language, for example \"talk to me in Telugu\" or the same "
        "request in any other language or script. Then continue the conversation in that language."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "language": {
                "type": "string",
                "enum": ["en", "hi", "bn", "kn", "te", "ml", "ta"],
                "description": "en English, hi Hindi, bn Bengali, kn Kannada, te Telugu, ml Malayalam, ta Tamil.",
            },
        },
        "required": ["language"],
    },
}


class ToolError(Exception):
    """A problem the agent should explain to the caller (not a crash)."""


_DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def spoken_digits(value: Any) -> str:
    """7101 -> "seven one zero one", so a text-to-speech voice never gets digits."""
    return " ".join(_DIGIT_WORDS[int(c)] if c.isdigit() else c for c in str(value))


def say_ticket(case_id: Any) -> str:
    """C-20230726-000001 -> "C, two zero two three, zero seven, two six, number zero zero zero zero zero one"."""
    match = re.fullmatch(r"C-(\d{8})-(\d{6})", str(case_id or ""))
    if not match:
        return spoken_digits(case_id)
    day, seq = match.group(1), match.group(2)
    return f"C, {spoken_digits(day[:4])}, {spoken_digits(day[4:6])}, {spoken_digits(day[6:])}, number {spoken_digits(seq)}"


def _ticket_id(value: Any) -> str:
    """Accept C-20230726-000001, "C 2023 07 26 1", or the same digits run together."""
    text = re.sub(r"[^A-Za-z0-9]", "", str(value or "")).upper()
    if text.startswith("C"):
        text = text[1:]
    if not text.isdigit() or len(text) < 9:
        raise ToolError(f"'{value}' is not a full ticket number. It looks like C-20230726-000001.")
    return f"C-{text[:8]}-{text[8:].zfill(6)}"


def _logged(value: str) -> str:
    day = datetime.fromisoformat(value)
    return f"{day.strftime('%B')} {day.day}"


class StoreTools:
    """Tool implementations bound to one caller."""

    def __init__(self, conn: sqlite3.Connection, customer_id: int) -> None:
        self.conn = conn
        self.customer_id = customer_id
        self.turn_id = 0

    def call(self, name: str, arguments: str | dict[str, Any] | None) -> dict[str, Any]:
        """Run a tool by name. Never raises: failures come back as {"error": ...}."""
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return {"error": f"Unknown tool '{name}'."}
        try:
            if isinstance(arguments, str):
                arguments = json.loads(arguments) if arguments.strip() else {}
            if not isinstance(arguments, dict):
                raise ToolError("Tool arguments must be a JSON object.")
            return handler(**arguments)
        except ToolError as exc:
            return {"error": str(exc)}
        except json.JSONDecodeError:
            return {"error": "Tool arguments were not valid JSON."}
        except TypeError as exc:
            return {"error": f"Invalid arguments for {name}: {exc}"}

    # ------------------------------------------------------------------ #
    # Tools                                                               #
    # ------------------------------------------------------------------ #

    def _next_ticket_id(self) -> str:
        today = datetime.now().strftime("%Y%m%d")
        prefix = f"C-{today}-"
        rows = self.conn.execute("SELECT id FROM cases WHERE id LIKE ?", (prefix + "%",)).fetchall()
        seq = 1 + max((int(str(row["id"]).rsplit("-", 1)[-1]) for row in rows), default=0)
        return f"{prefix}{seq:06d}"

    def _tool_create_ticket(self, complaint: str = "", summary: str = "", category: str = "", order_ref: str = "", **_: Any) -> dict[str, Any]:
        text = str(summary or complaint or "").strip()
        if not text:
            raise ToolError("A complaint is required to log a case.")
        kind = str(category or "").strip()
        allowed = {"missing_product", "damaged", "wrong_item", "late_delivery", "quality", "other"}
        if kind not in allowed:
            raise ToolError("category must be one of missing_product, damaged, wrong_item, late_delivery, quality, other.")
        case_id = self._next_ticket_id()
        now = datetime.now().replace(microsecond=0).isoformat()
        self.conn.execute(
            "INSERT INTO cases (id, complaint, status, created_at, customer_id) VALUES (?,?,?,?,?)",   # TEMP-CONCURRENCY-TEST
            (case_id, text, "open", now, self.customer_id),
        )
        result = {
            "case_id": case_id,
            "say_case_number_as": say_ticket(case_id),
            "say_as": say_ticket(case_id),
            "status": STATUS_LABELS["open"],
            "summary": text,
            "complaint": text,
            "category": kind,
            "message": "The complaint has been logged.",
        }
        ref = str(order_ref or "").strip()
        if ref:
            result["order_ref"] = ref
        return result

    def _tool_get_ticket_status(self, case_id: Any = None, ticket_number: Any = None, **_: Any) -> dict[str, Any]:
        raw = ticket_number if ticket_number not in (None, "") else case_id
        if raw not in (None, ""):
            cid = _ticket_id(raw)
            row = self.conn.execute("SELECT * FROM cases WHERE id = ? AND customer_id IN (0, ?)",   # TEMP-CONCURRENCY-TEST
                                    (cid, self.customer_id)).fetchone()
            if row is None:
                raise ToolError(f"There is no ticket {cid} for this caller. Ask the caller to check the number.")
            return {"case": self._case_view(row)}
        rows = self.conn.execute("SELECT * FROM cases WHERE customer_id IN (0, ?) ORDER BY created_at DESC",   # TEMP-CONCURRENCY-TEST
                                 (self.customer_id,)).fetchall()
        if not rows:
            return {"cases": [], "message": "This caller has no complaints logged."}
        return {"cases": [self._case_view(r) for r in rows], "count": len(rows)}

    def _case_view(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "case_id": row["id"],
            "say_case_number_as": say_ticket(row["id"]),
            "status": STATUS_LABELS.get(row["status"], row["status"]),
            "complaint": row["complaint"],
            "logged": _logged(row["created_at"]),
        }


def mock_caller() -> dict[str, Any]:
    """The one test caller. Same values the other server reads from the environment."""
    individual_id = int(os.environ.get("VOICE_MOCK_CALLER_INDIVIDUAL_ID", "21915"))
    raw = os.environ.get("VOICE_MOCK_CALLER_OPEN_TICKETS", "C-20230726-000001,C-20230804-000002")
    return {
        "id": individual_id,
        "name": os.environ.get("VOICE_MOCK_CALLER_NAME", "Vaneet"),
        "individual_id": individual_id,
        "biz_org_id": int(os.environ.get("VOICE_MOCK_CALLER_BIZ_ORG_ID", "45803")),
        "mobile": os.environ.get("VOICE_MOCK_CALLER_MOBILE", ""),
        "open_tickets": [part.strip() for part in raw.split(",") if part.strip()],
    }


def identify_caller(conn: sqlite3.Connection, customer_id: int) -> dict[str, Any] | None:
    """Who is calling. Code only, not a model tool.

    Always returns the one test caller's details, but with the id the page sent,
    so each id has its own cases. (TEMP-CONCURRENCY-TEST)
    """
    return {**mock_caller(), "id": int(customer_id)}


def list_customers(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    caller = mock_caller()
    return [{"id": caller["id"], "name": caller["name"]}]


def account_snapshot(conn: sqlite3.Connection, customer_id: int) -> dict[str, Any] | None:
    """The side panel: Vaneet, and the cases stored locally (his open tickets)."""
    customer = {**mock_caller(), "id": int(customer_id)}   # TEMP-CONCURRENCY-TEST
    cases = []
    if conn is not None:
        for row in conn.execute("SELECT * FROM cases WHERE customer_id IN (0, ?) ORDER BY created_at DESC",   # TEMP-CONCURRENCY-TEST
                                (int(customer_id),)).fetchall():
            cases.append({
                "case_id": row["id"],
                "complaint": row["complaint"],
                "status": row["status"],
                "logged": _logged(row["created_at"]),
            })
    return {"customer": customer, "cases": cases}


def _chip(status: str) -> tuple[str, str]:
    """A CSS status key and the words shown on the chip."""
    text = (status or "").strip()
    low = text.lower()
    if low.startswith("open") or low == "created":
        return "open", "Open"
    if "progress" in low:
        return "in_progress", "In progress"
    if low.startswith("resolved") or low in {"closed", "found"}:
        return "resolved", "Resolved"
    return "open", text or "Open"


def note_panel_cases(cases: list[dict[str, Any]], arguments: dict[str, Any], result: dict[str, Any]) -> None:
    """Add or update the side-panel rows from one tool result. Keeps only this call's tickets."""
    if not isinstance(result, dict):
        return
    if result.get("status") in {"failed", "not_found", "needs_more_info", "invalid_number", "need_full_number"}:
        return
    if result.get("error"):
        return

    rows: list[dict[str, Any]] = []
    if isinstance(result.get("case"), dict):
        rows.append(result["case"])
    if isinstance(result.get("cases"), list):
        rows.extend(row for row in result["cases"] if isinstance(row, dict))
    if result.get("case_id") is not None and "complaint" in result:
        rows.append(result)
    ticket = result.get("ticket_number")
    if ticket:
        key, label = ("resolved", result.get("status_in_words") or "Resolved") if result.get("is_closed") else _chip(
            "created" if result.get("status") == "created" else (result.get("status_in_words") or "in progress")
        )
        if result.get("status") == "found" and not result.get("is_closed"):
            key, label = "in_progress", result.get("status_in_words") or "In progress"
        rows.append({
            "case_id": ticket,
            "complaint": arguments.get("summary") or arguments.get("complaint") or "",
            "status": key,
            "label": label,
            "logged": result.get("opened_on") or "This call",
        })

    for row in rows:
        case_id = row.get("case_id")
        if case_id is None:
            continue
        key, label = (row.get("status"), row.get("label")) if row.get("label") else _chip(str(row.get("status") or ""))
        if key not in {"open", "in_progress", "resolved"}:
            key, label = _chip(str(key))
        entry = {
            "case_id": case_id,
            "complaint": row.get("complaint") or "",
            "status": key,
            "label": label,
            "logged": row.get("logged") or "This call",
        }
        previous = next((item for item in cases if str(item["case_id"]) == str(case_id)), None)
        if previous:
            if entry["complaint"]:
                previous["complaint"] = entry["complaint"]
            elif previous.get("complaint"):
                entry["complaint"] = previous["complaint"]
            previous.update(entry)
        else:
            cases.append(entry)
