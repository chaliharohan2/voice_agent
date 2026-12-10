"""The tools the model can call, and how a call is run.

TOOL_SPECS are OpenAI Realtime function definitions (name, description,
parameters). identify_caller is not here: it runs in code at call start.
The 8 s tool limit is applied by the call session, not here.
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from voice_agent.config.files import complaint_case
from voice_agent.tools.context import ToolContext
from voice_agent.tools.create_ticket import create_ticket
from voice_agent.tools.ticket_status import get_ticket_status

log = logging.getLogger("voice_agent.tools")

ToolFn = Callable[[ToolContext, dict[str, Any]], Awaitable[dict[str, Any]]]

_TOOLS: dict[str, ToolFn] = {
    "create_ticket": create_ticket,
    "get_ticket_status": get_ticket_status,
}


def tool_specs() -> list[dict[str, Any]]:
    categories = list(complaint_case()["categories"])
    return [
        {
            "type": "function",
            "name": "create_ticket",
            "description": (
                "Log a complaint for the caller. Use it once per separate issue, after you know what "
                "went wrong. The caller is already identified; never ask for their customer details. "
                "Returns the ticket number and how to say it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "The caller's issue in one or two sentences, in English.",
                    },
                    "category": {"type": "string", "enum": categories},
                    "order_ref": {
                        "type": "string",
                        "description": "The order number, only if the caller gave one, as they said it.",
                    },
                },
                "required": ["summary", "category"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "get_ticket_status",
            "description": (
                "Get the status of one of the caller's tickets. Pass the ticket number as the caller "
                "said it, in digits, e.g. 'C 2026 08 11 9', or only the last digits if that is all "
                "they gave."
            ),
            "parameters": {
                "type": "object",
                "properties": {"ticket_number": {"type": "string"}},
                "required": ["ticket_number"],
                "additionalProperties": False,
            },
        },
    ]


async def run_tool(ctx: ToolContext, name: str, args: dict[str, Any]) -> dict[str, Any]:
    fn = _TOOLS.get(name)
    if fn is None:
        return {"status": "failed", "reason": "unknown_tool"}
    if not isinstance(args, dict):
        args = {}
    try:
        return await fn(ctx, args)
    except Exception:  # a tool bug must not end the call
        log.exception("tool %s crashed call=%s", name, ctx.call_public_id)
        return {"status": "failed", "reason": "internal_error"}
