"""Customer-service tools the voice agent can call.

Each tool is a method on `StoreTools`, which is bound to one signed-in
customer: the model never passes a customer id, so it cannot read or change
another customer's orders. Results are small JSON objects written to be read
aloud (money as "$129.99", dates as "Saturday, November 14").

Tools that change something (place_order, cancel_order, return_product) are
two-step. The first call validates the request and returns a summary without
doing anything; the action only happens when the same call is repeated in a
later customer turn, i.e. after the customer has heard the summary and
answered. This is enforced here rather than left to the prompt.

`TOOL_SCHEMAS` describes the tools in the OpenAI Realtime function format.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import date, datetime, timedelta
from typing import Any, Callable

from . import db

STATUS_LABELS = {
    "processing": "processing, not shipped yet",
    "shipped": "shipped, in transit",
    "out_for_delivery": "out for delivery",
    "delivered": "delivered",
    "cancelled": "cancelled",
}

RETURN_STATUS_LABELS = {
    "label_sent": "return label emailed, waiting for the package to be dropped off",
    "in_transit": "return package is on its way back to the warehouse",
    "received": "return received, refund being processed",
    "refunded": "refund issued",
}

RETURN_REASONS = ["damaged", "defective", "wrong_item", "no_longer_needed", "other"]

# Tools that change something. They are two-step: see StoreTools._awaiting_confirmation.
WRITE_TOOLS = {"place_order", "cancel_order", "return_product"}

POLICIES = {
    "returns": (
        "Most items can be returned within 30 days of delivery for a full refund. Return shipping is "
        "free with the prepaid label we email. Refunds go back to the original payment method within "
        "3 to 5 business days after the warehouse receives the item."
    ),
    "shipping": (
        "Standard shipping takes 3 to 5 business days and costs $5.99, or free on orders of $50 or more. "
        "Express shipping takes 1 to 2 business days and costs $14.99. We ship within the United States."
    ),
    "warranty": (
        "Every product has a manufacturer warranty of 12 to 36 months depending on the item, covering "
        "defects but not accidental damage. Warranty claims are handled by our support team."
    ),
    "payment": (
        "We accept Visa, Mastercard, American Express and Juniper Lane store credit. Orders placed with "
        "the assistant are charged to the card saved on the account."
    ),
    "cancellation": (
        "An order can be cancelled free of charge any time before it ships. Once it has shipped it "
        "cannot be cancelled, but it can be returned after delivery."
    ),
    "price_match": (
        "If the price of an item drops within 14 days of purchase, we refund the difference as store "
        "credit on request."
    ),
    "loyalty": (
        "Members earn 1 point per dollar spent. Silver starts at 500 points and Gold at 2000 points. "
        "Gold members get free express shipping upgrades on request and early access to sales."
    ),
}


# Extra search words per product id, so "coffee" finds the espresso machine and
# "headset" finds the headphones even though the listing does not say so.
SEARCH_KEYWORDS = {
    101: "headset headphone noise cancelling bluetooth music",
    102: "earphone earbud headphone bluetooth music gym",
    103: "speaker music party portable",
    104: "tv television home theatre theater speaker",
    105: "screen display monitor office",
    106: "mouse office",
    107: "keyboard typing office gaming",
    108: "laptop computer notebook pc work",
    109: "adapter dock dongle",
    110: "smartwatch watch fitness running tracker",
    111: "tracker watch fitness running step",
    112: "heating cooling temperature energy",
    113: "security camera door",
    114: "light lamp lighting bulb",
    115: "security camera baby pet monitor",
    116: "coffee espresso latte cappuccino maker",
    117: "fryer cooking fries oven",
    118: "baking mixer dough cake bread",
    119: "kettle tea coffee water boil",
    120: "blender smoothie juice",
    121: "vacuum cleaner cleaning robot mop floor",
    122: "vacuum cleaner cleaning floor hoover",
    123: "pillow sleep bed bedding",
    124: "air purifier allergy filter dust",
    125: "blanket sleep bed bedding",
    126: "backpack bag hiking travel rucksack",
    127: "bottle water flask thermos hiking",
    128: "lantern light camping lamp",
    129: "charger battery phone charging portable",
    130: "cable charger charging cord phone",
}


class ToolError(Exception):
    """A problem the agent should explain to the customer (not a crash)."""


def money(cents: int) -> str:
    return f"${cents / 100:,.2f}"


def spoken_date(value: str | date | datetime | None, today: date) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    day = value.date() if isinstance(value, datetime) else value
    delta = (day - today).days
    if delta == 0:
        return "today"
    if delta == 1:
        return "tomorrow"
    if delta == -1:
        return "yesterday"
    return f"{day.strftime('%A, %B')} {day.day}"


def spoken_digits(value: Any) -> str:
    """4242 -> "4 2 4 2", so a text-to-speech voice reads it digit by digit."""
    return " ".join(str(value))


def _to_int(value: Any, what: str) -> int:
    """Accept 4127, "4127", "order 4127", "4 1 2 7" - speech models are loose with ids."""
    if isinstance(value, bool) or value is None:
        raise ToolError(f"A {what} is required.")
    if isinstance(value, (int, float)):
        return int(value)
    digits = re.sub(r"\D", "", str(value))
    if not digits:
        raise ToolError(f"'{value}' is not a valid {what}.")
    return int(digits)


def _words(text: str) -> list[str]:
    stop = {"a", "an", "the", "for", "of", "with", "and", "or", "some", "any", "new", "me", "my", "to", "in"}
    words = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in stop:
            continue
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        words.append(w)
    return words


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "search_products",
        "description": (
            "Search the store catalogue. Use this to find products, prices and availability before "
            "recommending or ordering anything. Returns up to 5 matches with their product ids."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What the customer is looking for, e.g. 'wireless headphones'."},
                "category": {
                    "type": "string",
                    "enum": ["audio", "computers", "wearables", "smart home", "kitchen", "home", "outdoors", "accessories"],
                    "description": "Optional category filter.",
                },
                "max_price": {"type": "number", "description": "Optional maximum price in dollars."},
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "get_product_details",
        "description": "Get full details for one product: description, price, stock, rating and warranty.",
        "parameters": {
            "type": "object",
            "properties": {"product_id": {"type": "integer", "description": "Product id from search_products."}},
            "required": ["product_id"],
        },
    },
    {
        "type": "function",
        "name": "place_order",
        "description": (
            "Buy a product for the customer: charges the card saved on the account and ships to the "
            "address on file. Two steps: the first call does not order anything, it returns the total "
            "to read to the customer. Call it again with the same arguments after the customer says yes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "product_id": {"type": "integer", "description": "Product id from search_products."},
                "quantity": {"type": "integer", "description": "How many to buy. Defaults to 1."},
                "shipping_method": {"type": "string", "enum": ["standard", "express"], "description": "Defaults to standard."},
            },
            "required": ["product_id"],
        },
    },
    {
        "type": "function",
        "name": "list_orders",
        "description": (
            "List the customer's orders, newest first, with status and items. Use this for questions "
            "about several orders, or 'my last order'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["all", "open", "delivered", "cancelled"],
                    "description": "'open' means not yet delivered. Defaults to all.",
                }
            },
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "get_order_status",
        "description": (
            "Check an order's delivery status: where the package is, the carrier, expected delivery "
            "date and any delays. Identify the order by its number or by the product the customer mentions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "integer", "description": "The four digit order number, if the customer said it."},
                "item": {
                    "type": "string",
                    "description": "Otherwise, a word or two naming the product in the order, e.g. 'headphones'.",
                },
            },
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "cancel_order",
        "description": (
            "Cancel an order that has not shipped yet and refund it. Identify the order by its number or "
            "by the product the customer mentions. Two steps: the first call does not cancel anything, it "
            "returns the refund to read to the customer. Call it again with the same arguments after the "
            "customer says yes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "integer", "description": "The four digit order number, if the customer said it."},
                "item": {
                    "type": "string",
                    "description": "Otherwise, a word or two naming the product in the order, e.g. 'headphones'.",
                },
            },
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "return_product",
        "description": (
            "Return a delivered item for a refund and issue a prepaid return label. Give the product the "
            "customer wants to return as `item`. Two steps: the first call does not start anything, it "
            "returns the refund to read to the customer. Call it again with the same arguments after the "
            "customer says yes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "item": {"type": "string", "description": "A word or two naming the product to return, e.g. 'air fryer'."},
                "reason": {"type": "string", "enum": RETURN_REASONS, "description": "Why the customer is returning it."},
                "order_id": {"type": "integer", "description": "The four digit order number, only if the customer said it."},
            },
            "required": ["item", "reason"],
        },
    },
    {
        "type": "function",
        "name": "get_return_status",
        "description": (
            "Check the status of a return and its refund. Identify the order by its number or by the "
            "product that was returned."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "integer", "description": "The four digit order number, if the customer said it."},
                "item": {
                    "type": "string",
                    "description": "Otherwise, a word or two naming the product in the order, e.g. 'headphones'.",
                },
            },
            "required": [],
        },
    },
    {
        "type": "function",
        "name": "get_account_info",
        "description": (
            "Look up the customer's account: name, delivery address, saved payment card, loyalty tier, "
            "points and store credit."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "type": "function",
        "name": "get_store_policy",
        "description": "Look up official store policy. Use this instead of guessing about policies.",
        "parameters": {
            "type": "object",
            "properties": {"topic": {"type": "string", "enum": sorted(POLICIES), "description": "The policy topic."}},
            "required": ["topic"],
        },
    },
    {
        "type": "function",
        "name": "create_support_ticket",
        "description": (
            "Hand the issue to a human support agent by opening a ticket. Use this when the customer "
            "asks for a person, or the problem cannot be solved with the other tools "
            "(for example a damaged item outside the return window or a billing dispute)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "subject": {"type": "string", "description": "Short title for the issue."},
                "summary": {"type": "string", "description": "What the customer needs, in one or two sentences."},
                "priority": {"type": "string", "enum": ["normal", "urgent"], "description": "Defaults to normal."},
            },
            "required": ["subject", "summary"],
        },
    },
]


class StoreTools:
    """Tool implementations bound to one customer."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        customer_id: int,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.conn = conn
        self.customer_id = customer_id
        self._now = now
        # Which customer turn the conversation is in. The voice session bumps
        # this each time the customer speaks; it drives two-step confirmation.
        self.turn_id = 0
        self._previewed: dict[str, int] = {}   # action -> turn in which its summary was returned

    # ------------------------------------------------------------------ #
    # Dispatch                                                            #
    # ------------------------------------------------------------------ #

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
    # Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _awaiting_confirmation(self, tool: str, action: tuple, summary: dict[str, Any]) -> dict[str, Any] | None:
        """Gate for tools that change something.

        Returns None when this exact action was already summarised in an
        earlier customer turn (so the customer has had the chance to answer) and
        may now be carried out. Otherwise records it and returns the summary
        for the agent to read back.
        """
        key = json.dumps([tool, *action])
        previewed_in = self._previewed.get(key)
        if previewed_in is not None and previewed_in < self.turn_id:
            del self._previewed[key]
            return None
        repeat = previewed_in is not None
        self._previewed.setdefault(key, self.turn_id)
        return {
            "status": "awaiting_customer_confirmation",
            "nothing_done_yet": True,
            **summary,
            "next_step": (
                "The customer has not answered yet. Ask them to confirm and wait for their reply."
                if repeat
                else "Tell the customer what this will do and the amount, then ask 'Shall I go ahead?'. "
                f"When they say yes, call {tool} again with the same arguments."
            ),
        }

    @property
    def today(self) -> date:
        return self._now().date()

    def _date(self, value: Any) -> str | None:
        return spoken_date(value, self.today)

    def _late(self, order: sqlite3.Row) -> str | None:
        """For an order not yet delivered whose expected delivery day has passed: how late it is."""
        if order["status"] in ("delivered", "cancelled") or not order["estimated_delivery"]:
            return None
        days = (self.today - date.fromisoformat(order["estimated_delivery"][:10])).days
        if days <= 0:
            return None
        return "yes, expected " + ("yesterday" if days == 1 else f"{days} days ago") + " and not delivered yet"

    def _customer(self) -> sqlite3.Row:
        return self.conn.execute("SELECT * FROM customers WHERE id = ?", (self.customer_id,)).fetchone()

    def _order(self, order_id: Any) -> sqlite3.Row:
        oid = _to_int(order_id, "order number")
        row = self.conn.execute(
            "SELECT * FROM orders WHERE id = ? AND customer_id = ?", (oid, self.customer_id)
        ).fetchone()
        if row is None:
            raise ToolError(
                f"There is no order {oid} on this account. Use list_orders to see the customer's orders."
            )
        return row

    def _matching_items(self, item: str) -> list[tuple[int, sqlite3.Row]]:
        """The customer's order lines that match a spoken product description, best match first.

        Each entry is (score, row) where row joins the order line, its order
        and its product. Newer orders come first among equal scores.
        """
        terms = _words(item)
        rows = self.conn.execute(
            "SELECT o.id AS order_id, o.status, o.placed_at, oi.product_id, oi.quantity, oi.unit_price_cents, "
            "p.name, p.brand, p.category FROM orders o JOIN order_items oi ON oi.order_id = o.id "
            "JOIN products p ON p.id = oi.product_id WHERE o.customer_id = ? ORDER BY o.placed_at DESC",
            (self.customer_id,),
        ).fetchall()
        scored = []
        for row in rows:
            name_words = _words(row["name"])
            other_words = _words(f"{row['brand']} {row['category']} {SEARCH_KEYWORDS.get(row['product_id'], '')}")
            score = sum(3 for t in terms if t in name_words) + sum(1 for t in terms if t in other_words)
            if score:
                scored.append((score, row))
        if not scored:
            return []
        best = max(score for score, _ in scored)
        return [(score, row) for score, row in scored if score == best]

    def _resolve(
        self, order_id: Any, item: Any, *, prefer: tuple[str, ...] = (), must_choose: bool = False
    ) -> tuple[sqlite3.Row, sqlite3.Row | None]:
        """Find the order (and the order line, when identified by product) the customer means.

        `prefer` lists order statuses that make sense for the action, e.g. only
        a delivered order can be returned. With `must_choose`, several equally
        good candidates are an error rather than "take the newest".
        """
        item = str(item).strip() if item not in (None, "") else ""
        if order_id not in (None, ""):
            order = self._order(order_id)
            line = None
            if item:
                line = next((row for _, row in self._matching_items(item) if row["order_id"] == order["id"]), None)
            return order, line
        if not item:
            raise ToolError("Say which order: give the order number, or the product as `item`.")
        matches = [row for _, row in self._matching_items(item)]
        if not matches:
            raise ToolError(
                f"None of this customer's orders contains '{item}'. Use list_orders to see what they ordered."
            )
        preferred = [row for row in matches if row["status"] in prefer] or matches
        if must_choose and len({row["order_id"] for row in preferred}) > 1:
            options = "; ".join(
                f"order {row['order_id']} ({row['name']}, {STATUS_LABELS[row['status']]})" for row in preferred
            )
            raise ToolError(f"Several orders match '{item}': {options}. Ask the customer which one, then pass order_id.")
        line = preferred[0]
        return self._order(line["order_id"]), line

    def _product(self, product_id: Any) -> sqlite3.Row:
        row = None
        if isinstance(product_id, str) and not re.sub(r"\D", "", product_id):
            # The model passed a product name instead of an id.
            row = self.conn.execute(
                "SELECT * FROM products WHERE lower(name) LIKE ?", (f"%{product_id.lower().strip()}%",)
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT * FROM products WHERE id = ?", (_to_int(product_id, "product id"),)
            ).fetchone()
        if row is None:
            raise ToolError(f"No product matches '{product_id}'. Use search_products to find the product id.")
        return row

    def _items(self, order_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT oi.product_id, oi.quantity, oi.unit_price_cents, p.name "
            "FROM order_items oi JOIN products p ON p.id = oi.product_id WHERE oi.order_id = ?",
            (order_id,),
        ).fetchall()

    def _item_summaries(self, order_id: int) -> list[dict[str, Any]]:
        return [
            {"product_id": i["product_id"], "name": i["name"], "quantity": i["quantity"], "price": money(i["unit_price_cents"])}
            for i in self._items(order_id)
        ]

    def _options(self, order: sqlite3.Row) -> dict[str, str]:
        """What can still be done with an order, spelled out so the model does not have to work it out."""
        status = order["status"]
        if status == "processing":
            return {"can_cancel": "yes, it has not shipped"}
        if status in ("shipped", "out_for_delivery"):
            return {"can_cancel": "no, it has already shipped", "can_return": "only after it is delivered"}
        if status == "delivered":
            delivered = datetime.fromisoformat(order["delivered_at"]).date()
            deadline = delivered + timedelta(days=db.RETURN_WINDOW_DAYS)
            if self.today <= deadline:
                return {"can_return": f"yes, until {self._date(deadline)}"}
            return {
                "can_return": f"no, the {db.RETURN_WINDOW_DAYS} day return window closed on {self._date(deadline)}; "
                "a support ticket can be opened if the item is faulty"
            }
        return {}

    def _card(self, customer: sqlite3.Row) -> str:
        return f"{customer['card_brand']} ending in {spoken_digits(customer['card_last4'])}"

    # ------------------------------------------------------------------ #
    # Catalogue                                                           #
    # ------------------------------------------------------------------ #

    def _tool_search_products(
        self, query: str = "", category: str | None = None, max_price: float | None = None, **_: Any
    ) -> dict[str, Any]:
        rows = self.conn.execute("SELECT * FROM products").fetchall()
        terms = _words(query or "")
        category = (category or "").lower().strip() or None
        scored = []
        for row in rows:
            if category and row["category"] != category:
                continue
            if max_price is not None and row["price_cents"] > float(max_price) * 100:
                continue
            name_words = _words(row["name"])
            other_words = _words(
                f"{row['brand']} {row['category']} {row['description']} {SEARCH_KEYWORDS.get(row['id'], '')}"
            )
            score = sum(3 for t in terms if t in name_words) + sum(1 for t in terms if t in other_words)
            if terms and score == 0:
                continue
            scored.append((score, row["rating"], row))
        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
        results = [
            {
                "product_id": row["id"],
                "name": row["name"],
                "category": row["category"],
                "price": money(row["price_cents"]),
                "in_stock": row["stock"] > 0,
                "rating": row["rating"],
            }
            for _, _, row in scored[:5]
        ]
        if not results and category and terms:
            # The model guessed the category (e.g. "smart home" for a robot vacuum,
            # which the catalog files under "home"). The query alone decides.
            return self._tool_search_products(query=query, max_price=max_price)
        if not results:
            return {
                "results": [],
                "message": "No products matched. Try a broader query or a different category.",
                "categories": sorted({r["category"] for r in rows}),
            }
        return {"results": results, "total_matches": len(scored)}

    def _tool_get_product_details(self, product_id: Any = None, **_: Any) -> dict[str, Any]:
        row = self._product(product_id)
        stock = row["stock"]
        return {
            "product_id": row["id"],
            "name": row["name"],
            "brand": row["brand"],
            "category": row["category"],
            "price": money(row["price_cents"]),
            "availability": "out of stock" if stock == 0 else ("only %d left" % stock if stock < 10 else "in stock"),
            "rating": f"{row['rating']} out of 5",
            "warranty": f"{row['warranty_months']} months",
            "description": row["description"],
        }

    # ------------------------------------------------------------------ #
    # Orders                                                              #
    # ------------------------------------------------------------------ #

    def _tool_place_order(
        self, product_id: Any = None, quantity: Any = 1, shipping_method: str = "standard", **_: Any
    ) -> dict[str, Any]:
        product = self._product(product_id)
        qty = _to_int(quantity, "quantity")
        if not 1 <= qty <= 10:
            raise ToolError("Quantity must be between 1 and 10 per order.")
        method = (shipping_method or "standard").lower()
        if method not in db.SHIPPING_CENTS:
            raise ToolError("Shipping method must be 'standard' or 'express'.")
        if product["stock"] < qty:
            if product["stock"] == 0:
                raise ToolError(f"{product['name']} is out of stock, so it cannot be ordered right now.")
            raise ToolError(f"Only {product['stock']} of {product['name']} are left in stock.")

        customer = self._customer()
        now = self._now()
        subtotal = product["price_cents"] * qty
        shipping = db.shipping_cost_cents(subtotal, method)
        tax = int(round(subtotal * db.TAX_RATE))
        total = subtotal + shipping + tax
        eta = (now + timedelta(days=db.SHIPPING_DAYS[method])).date()

        pending = self._awaiting_confirmation(
            "place_order",
            (product["id"], qty, method),
            {
                "action": f"Order {qty} x {product['name']}",
                "total_to_charge": money(total),
                "includes": f"shipping {'free' if shipping == 0 else money(shipping)}, tax {money(tax)}",
                "charge_to": self._card(customer),
                "shipping_method": method,
                "estimated_delivery": self._date(eta),
            },
        )
        if pending:
            return pending

        self.conn.execute("BEGIN IMMEDIATE")
        try:
            order_id = self.conn.execute("SELECT COALESCE(MAX(id), 4000) + 3 FROM orders").fetchone()[0]
            self.conn.execute(
                "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    order_id, self.customer_id, "processing", db.iso(now), subtotal, shipping, tax, total,
                    method, None, None, eta.isoformat(), None, None, customer["address"],
                ),
            )
            self.conn.execute(
                "INSERT INTO order_items VALUES (?,?,?,?)", (order_id, product["id"], qty, product["price_cents"])
            )
            self.conn.execute("UPDATE products SET stock = stock - ? WHERE id = ?", (qty, product["id"]))
            self.conn.execute(
                "UPDATE customers SET loyalty_points = loyalty_points + ? WHERE id = ?",
                (subtotal // 100, self.customer_id),
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

        return {
            "order_id": order_id,
            "say_order_number_as": spoken_digits(order_id),
            "status": "order placed",
            "item": product["name"],
            "quantity": qty,
            "subtotal": money(subtotal),
            "shipping": "free" if shipping == 0 else money(shipping),
            "tax": money(tax),
            "total_charged": money(total),
            "charged_to": self._card(customer),
            "shipping_method": method,
            "estimated_delivery": self._date(eta),
            "ships_to": customer["address"],
        }

    def _tool_list_orders(self, status: str = "all", **_: Any) -> dict[str, Any]:
        status = (status or "all").lower()
        rows = self.conn.execute(
            "SELECT * FROM orders WHERE customer_id = ? ORDER BY placed_at DESC", (self.customer_id,)
        ).fetchall()
        if status == "open":
            rows = [r for r in rows if r["status"] in ("processing", "shipped", "out_for_delivery")]
        elif status in ("delivered", "cancelled"):
            rows = [r for r in rows if r["status"] == status]
        orders = []
        for row in rows[:8]:
            entry = {
                "order_id": row["id"],
                "status": STATUS_LABELS[row["status"]],
                "placed": self._date(row["placed_at"]),
                "items": [
                    (f"{i['quantity']} x " if i["quantity"] > 1 else "") + i["name"] for i in self._items(row["id"])
                ],
                "total": money(row["total_cents"]),
            }
            if row["status"] == "delivered":
                entry["delivered"] = self._date(row["delivered_at"])
                entry.update(self._options(row))
            elif row["status"] != "cancelled":
                entry["estimated_delivery"] = self._date(row["estimated_delivery"])
                if late := self._late(row):
                    entry["late"] = late
                entry.update(self._options(row))
            orders.append(entry)
        return {"orders": orders, "count": len(orders)}

    def _tool_get_order_status(self, order_id: Any = None, item: Any = None, **_: Any) -> dict[str, Any]:
        order, _line = self._resolve(order_id, item, prefer=("out_for_delivery", "shipped", "processing"))
        result: dict[str, Any] = {
            "order_id": order["id"],
            "say_order_number_as": spoken_digits(order["id"]),
            "status": STATUS_LABELS[order["status"]],
            "placed": self._date(order["placed_at"]),
            "items": self._item_summaries(order["id"]),
            "total": money(order["total_cents"]),
        }
        status = order["status"]
        if status == "cancelled":
            result["note"] = "This order was cancelled and refunded."
            return result
        if status == "delivered":
            result["delivered"] = self._date(order["delivered_at"])
        else:
            result["estimated_delivery"] = self._date(order["estimated_delivery"])
            if late := self._late(order):
                result["late"] = late
        if status == "processing":
            result["note"] = "Being prepared at the warehouse."
        result.update(self._options(order))
        if order["carrier"]:
            result["carrier"] = order["carrier"]
            result["tracking_number"] = order["tracking_number"]
            last = self.conn.execute(
                "SELECT * FROM shipment_events WHERE order_id = ? ORDER BY at DESC LIMIT 1", (order["id"],)
            ).fetchone()
            if last:
                result["latest_update"] = {
                    "when": self._date(last["at"]),
                    "location": last["location"],
                    "event": last["description"],
                }
        if order["delay_reason"] and status != "delivered":
            result["delay"] = "Delayed by " + order["delay_reason"]
        returns = self._returns_for(order["id"])
        if returns:
            result["returns"] = returns
        return result

    def _tool_cancel_order(self, order_id: Any = None, item: Any = None, **_: Any) -> dict[str, Any]:
        order, _line = self._resolve(order_id, item, prefer=("processing",), must_choose=True)
        status = order["status"]
        if status == "cancelled":
            raise ToolError(f"Order {order['id']} is already cancelled.")
        if status == "delivered":
            raise ToolError(
                f"Order {order['id']} has already been delivered, so it cannot be cancelled. "
                "It may be eligible for a return instead."
            )
        if status != "processing":
            raise ToolError(
                f"Order {order['id']} has already shipped, so it cannot be cancelled. "
                "The customer can return it once it is delivered."
            )
        pending = self._awaiting_confirmation(
            "cancel_order",
            (order["id"],),
            {
                "action": f"Cancel order {spoken_digits(order['id'])}",
                "items": [i["name"] for i in self._items(order["id"])],
                "refund": money(order["total_cents"]),
                "refund_to": self._card(self._customer()),
            },
        )
        if pending:
            return pending

        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.execute("UPDATE orders SET status = 'cancelled', estimated_delivery = NULL WHERE id = ?", (order["id"],))
            for item in self._items(order["id"]):
                self.conn.execute(
                    "UPDATE products SET stock = stock + ? WHERE id = ?", (item["quantity"], item["product_id"])
                )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return {
            "order_id": order["id"],
            "say_order_number_as": spoken_digits(order["id"]),
            "status": "cancelled",
            "refund": money(order["total_cents"]),
            "refunded_to": self._card(self._customer()),
            "refund_timing": "3 to 5 business days",
        }

    # ------------------------------------------------------------------ #
    # Returns                                                             #
    # ------------------------------------------------------------------ #

    def _returns_for(self, order_id: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT r.*, p.name FROM returns r JOIN products p ON p.id = r.product_id "
            "WHERE r.order_id = ? ORDER BY r.created_at DESC",
            (order_id,),
        ).fetchall()
        return [
            {
                "return_id": r["id"],
                "item": r["name"],
                "status": RETURN_STATUS_LABELS[r["status"]],
                "refund_amount": money(r["refund_cents"]),
                "started": self._date(r["created_at"]),
            }
            for r in rows
        ]

    def _tool_return_product(
        self, item: Any = None, reason: str = "other", order_id: Any = None, product_id: Any = None, **_: Any
    ) -> dict[str, Any]:
        if product_id not in (None, "") and not item:
            item = self._product(product_id)["name"]   # tolerate a product id instead of a name
        order, line = self._resolve(order_id, item, prefer=("delivered",), must_choose=True)
        if order["status"] != "delivered":
            if order["status"] == "processing":
                raise ToolError(
                    f"Order {order['id']} has not shipped yet. It can be cancelled instead of returned."
                )
            if order["status"] == "cancelled":
                raise ToolError(f"Order {order['id']} was cancelled, so there is nothing to return.")
            raise ToolError(f"Order {order['id']} has not been delivered yet. A return can be started once it arrives.")

        items = self._items(order["id"])
        names = ", ".join(i["name"] for i in items)
        if line is not None:
            item_row = next(i for i in items if i["product_id"] == line["product_id"])
        elif item:
            raise ToolError(f"Order {order['id']} does not contain '{item}'. It contains: {names}.")
        elif len(items) == 1:
            item_row = items[0]
        else:
            raise ToolError(f"Order {order['id']} has several items: {names}. Ask which one to return, then pass it as item.")
        item = item_row

        delivered = datetime.fromisoformat(order["delivered_at"]).date()
        days_since = (self.today - delivered).days
        if days_since > db.RETURN_WINDOW_DAYS:
            raise ToolError(
                f"Order {order['id']} was delivered {days_since} days ago, which is outside the "
                f"{db.RETURN_WINDOW_DAYS} day return window. If the item is faulty, a support ticket can be "
                "opened for a warranty claim."
            )
        existing = self.conn.execute(
            "SELECT id FROM returns WHERE order_id = ? AND product_id = ?", (order["id"], item["product_id"])
        ).fetchone()
        if existing:
            raise ToolError(
                f"A return for {item['name']} from order {order['id']} already exists (return {existing['id']}). "
                "Use get_return_status to check it."
            )

        reason = (reason or "other").lower().replace(" ", "_")
        if reason not in RETURN_REASONS:
            reason = "other"
        refund = item["unit_price_cents"] * item["quantity"]
        refund += int(round(refund * db.TAX_RATE))
        customer = self._customer()

        pending = self._awaiting_confirmation(
            "return_product",
            (order["id"], item["product_id"]),
            {
                "action": f"Return {item['name']} from order {spoken_digits(order['id'])}",
                "refund": money(refund),
                "refund_to": self._card(customer),
            },
        )
        if pending:
            return pending

        return_id = self.conn.execute("SELECT COALESCE(MAX(id), 300) + 1 FROM returns").fetchone()[0]
        self.conn.execute(
            "INSERT INTO returns VALUES (?,?,?,?,?,?,?,?)",
            (return_id, order["id"], item["product_id"], item["quantity"], reason, "label_sent", refund, db.iso(self._now())),
        )
        return {
            "return_id": return_id,
            "order_id": order["id"],
            "item": item["name"],
            "status": "return started",
            "refund_amount": money(refund),
            "refund_to": self._card(customer),
            "next_steps": (
                f"A prepaid return label has been emailed to {customer['email']}. Drop the package at any "
                "SwiftParcel location within 14 days. The refund is issued 3 to 5 business days after we receive it."
            ),
        }

    def _tool_get_return_status(self, order_id: Any = None, item: Any = None, **_: Any) -> dict[str, Any]:
        order, _line = self._resolve(order_id, item, prefer=("delivered",))
        returns = self._returns_for(order["id"])
        if not returns:
            return {"order_id": order["id"], "returns": [], "message": "No return has been started for this order."}
        return {"order_id": order["id"], "returns": returns}

    # ------------------------------------------------------------------ #
    # Account, policy, hand-off                                           #
    # ------------------------------------------------------------------ #

    def _tool_get_account_info(self, **_: Any) -> dict[str, Any]:
        c = self._customer()
        return {
            "name": c["name"],
            "email": c["email"],
            "delivery_address": c["address"],
            "payment_card": self._card(c),
            "loyalty_tier": c["loyalty_tier"],
            "loyalty_points": c["loyalty_points"],
            "store_credit": money(c["store_credit_cents"]),
        }

    def _tool_get_store_policy(self, topic: str = "", **_: Any) -> dict[str, Any]:
        key = (topic or "").lower().strip().replace(" ", "_")
        aliases = {"return": "returns", "refund": "returns", "refunds": "returns", "delivery": "shipping",
                   "cancel": "cancellation", "cancellations": "cancellation", "payments": "payment",
                   "points": "loyalty", "rewards": "loyalty", "price_matching": "price_match"}
        key = aliases.get(key, key)
        if key not in POLICIES:
            raise ToolError(f"No policy on '{topic}'. Available topics: {', '.join(sorted(POLICIES))}.")
        return {"topic": key, "policy": POLICIES[key]}

    def _tool_create_support_ticket(
        self, subject: str = "", summary: str = "", priority: str = "normal", **_: Any
    ) -> dict[str, Any]:
        if not (subject or summary):
            raise ToolError("A subject or summary is required to open a ticket.")
        priority = "urgent" if str(priority).lower() == "urgent" else "normal"
        ticket_id = self.conn.execute("SELECT COALESCE(MAX(id), 9000) + 1 FROM tickets").fetchone()[0]
        self.conn.execute(
            "INSERT INTO tickets VALUES (?,?,?,?,?,?,?)",
            (ticket_id, self.customer_id, subject or summary[:60], summary or subject, priority, "open", db.iso(self._now())),
        )
        customer = self._customer()
        return {
            "ticket_id": ticket_id,
            "status": "open",
            "priority": priority,
            "response_time": "within 2 hours" if priority == "urgent" else "within 1 business day",
            "contact": f"A support specialist will email {customer['email']}.",
        }


# ---------------------------------------------------------------------- #
# Read-only views for the UI (not model tools)                            #
# ---------------------------------------------------------------------- #


def list_customers(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT id, name, loyalty_tier FROM customers ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def account_snapshot(conn: sqlite3.Connection, customer_id: int) -> dict[str, Any] | None:
    """Everything the side panel shows for one customer."""
    customer = conn.execute("SELECT * FROM customers WHERE id = ?", (customer_id,)).fetchone()
    if customer is None:
        return None
    tools = StoreTools(conn, customer_id)
    orders = []
    for row in conn.execute(
        "SELECT * FROM orders WHERE customer_id = ? ORDER BY placed_at DESC", (customer_id,)
    ).fetchall():
        returns = tools._returns_for(row["id"])
        orders.append(
            {
                "order_id": row["id"],
                "status": row["status"],
                "placed": tools._date(row["placed_at"]),
                "eta": tools._date(row["delivered_at"] or row["estimated_delivery"]),
                "delayed": bool(row["delay_reason"]) and row["status"] != "delivered",
                "total": money(row["total_cents"]),
                "items": [
                    (f"{i['quantity']} × " if i["quantity"] > 1 else "") + i["name"] for i in tools._items(row["id"])
                ],
                "returns": [{"item": r["item"], "status": r["status"]} for r in returns],
            }
        )
    tickets = [
        {"ticket_id": t["id"], "subject": t["subject"], "priority": t["priority"]}
        for t in conn.execute(
            "SELECT * FROM tickets WHERE customer_id = ? ORDER BY id DESC", (customer_id,)
        ).fetchall()
    ]
    return {
        "customer": {
            "id": customer["id"],
            "name": customer["name"],
            "tier": customer["loyalty_tier"],
            "points": customer["loyalty_points"],
            "store_credit": money(customer["store_credit_cents"]),
            "card": f"{customer['card_brand']} •••• {customer['card_last4']}",
            "address": customer["address"],
        },
        "orders": orders,
        "tickets": tickets,
    }
