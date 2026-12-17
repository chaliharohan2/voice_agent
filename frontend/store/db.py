"""Synthetic store database (SQLite) for the customer-service voice agent.

Everything here is made up: "Juniper Lane" is a fictional online shop selling
electronics and home goods. `seed()` builds a small but varied data set whose
dates are relative to the moment it is seeded, so there is always an order
that is out for delivery today, one that is still returnable, and so on.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

STORE_NAME = "Juniper Lane"

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "store.db"

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    phone TEXT NOT NULL,
    address TEXT NOT NULL,
    loyalty_tier TEXT NOT NULL,
    loyalty_points INTEGER NOT NULL,
    store_credit_cents INTEGER NOT NULL,
    card_brand TEXT NOT NULL,
    card_last4 TEXT NOT NULL
);
CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    brand TEXT NOT NULL,
    category TEXT NOT NULL,
    price_cents INTEGER NOT NULL,
    stock INTEGER NOT NULL,
    rating REAL NOT NULL,
    warranty_months INTEGER NOT NULL,
    description TEXT NOT NULL
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    status TEXT NOT NULL,              -- processing | shipped | out_for_delivery | delivered | cancelled
    placed_at TEXT NOT NULL,
    subtotal_cents INTEGER NOT NULL,
    shipping_cents INTEGER NOT NULL,
    tax_cents INTEGER NOT NULL,
    total_cents INTEGER NOT NULL,
    shipping_method TEXT NOT NULL,     -- standard | express
    carrier TEXT,
    tracking_number TEXT,
    estimated_delivery TEXT,
    delivered_at TEXT,
    delay_reason TEXT,
    address TEXT NOT NULL
);
CREATE TABLE order_items (
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL,
    unit_price_cents INTEGER NOT NULL
);
CREATE TABLE shipment_events (
    order_id INTEGER NOT NULL REFERENCES orders(id),
    at TEXT NOT NULL,
    location TEXT NOT NULL,
    description TEXT NOT NULL
);
CREATE TABLE returns (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL,              -- label_sent | in_transit | received | refunded
    refund_cents INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE tickets (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    subject TEXT NOT NULL,
    summary TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

# (id, name, brand, category, price, stock, rating, warranty months, description)
PRODUCTS = [
    (101, "Aurora Wireless Headphones", "Solace", "audio", 129.99, 42, 4.6, 24,
     "Over-ear Bluetooth headphones with active noise cancelling and 40 hours of battery life."),
    (102, "Pebble True Wireless Earbuds", "Solace", "audio", 59.99, 120, 4.3, 12,
     "Compact earbuds with a pocket charging case, water resistant, 8 hours per charge."),
    (103, "Canyon Bluetooth Speaker", "Ridgeline", "audio", 79.99, 35, 4.5, 12,
     "Portable waterproof speaker with deep bass and 20 hours of playtime."),
    (104, "Studio One Soundbar", "Ridgeline", "audio", 249.00, 8, 4.4, 24,
     "Slim soundbar with a wireless subwoofer and Dolby Atmos support."),
    (105, "Lumen 27 inch 4K Monitor", "Vantage", "computers", 329.00, 15, 4.7, 36,
     "27 inch 4K IPS monitor with USB-C charging and an adjustable stand."),
    (106, "Glide Wireless Mouse", "Vantage", "computers", 34.99, 200, 4.4, 12,
     "Quiet ergonomic mouse with a rechargeable battery that lasts three months."),
    (107, "Tactile Mechanical Keyboard", "Vantage", "computers", 89.99, 60, 4.6, 24,
     "Compact mechanical keyboard with hot-swappable switches and white backlighting."),
    (108, "Nomad 14 Laptop", "Vantage", "computers", 899.00, 6, 4.5, 24,
     "14 inch laptop with 16 gigabytes of memory, a 512 gigabyte drive and 14 hours of battery."),
    (109, "Dockside USB-C Hub", "Vantage", "computers", 49.99, 0, 4.2, 12,
     "Seven port USB-C hub with HDMI, card reader and 100 watt pass-through charging."),
    (110, "Orbit Smart Watch", "Kairo", "wearables", 199.00, 25, 4.3, 12,
     "Fitness smart watch with heart rate tracking, GPS and five day battery life."),
    (111, "Pulse Fitness Band", "Kairo", "wearables", 49.99, 80, 4.1, 12,
     "Slim fitness band that tracks steps, sleep and workouts for two weeks per charge."),
    (112, "Ember Smart Thermostat", "Hearthly", "smart home", 149.00, 30, 4.6, 24,
     "Learning thermostat that saves energy and works with voice assistants."),
    (113, "Halo Video Doorbell", "Hearthly", "smart home", 119.00, 18, 4.2, 12,
     "Battery video doorbell with motion alerts and two-way talk."),
    (114, "Glow Smart Bulb 4 Pack", "Hearthly", "smart home", 39.99, 150, 4.5, 24,
     "Four colour-changing smart bulbs, no hub required."),
    (115, "Sentry Indoor Camera", "Hearthly", "smart home", 44.99, 55, 4.3, 12,
     "Indoor security camera with night vision and a privacy shutter."),
    (116, "Barista Pro Espresso Machine", "Morrow", "kitchen", 449.00, 9, 4.7, 24,
     "Semi-automatic espresso machine with a built-in grinder and milk steamer."),
    (117, "Whirl Air Fryer", "Morrow", "kitchen", 99.99, 40, 4.6, 12,
     "Five and a half litre air fryer with eight presets and a dishwasher-safe basket."),
    (118, "Summit Stand Mixer", "Morrow", "kitchen", 279.00, 12, 4.8, 36,
     "Five litre stand mixer with ten speeds, a dough hook, whisk and beater."),
    (119, "Drift Electric Kettle", "Morrow", "kitchen", 44.99, 70, 4.4, 12,
     "Temperature-controlled gooseneck kettle that boils in under three minutes."),
    (120, "Blendwell Blender", "Morrow", "kitchen", 69.99, 0, 4.2, 12,
     "High speed blender with a travel cup, good for smoothies and soups."),
    (121, "Breeze Robot Vacuum", "Tidewell", "home", 299.00, 14, 4.4, 12,
     "Robot vacuum and mop with room mapping and a self-emptying base."),
    (122, "Stratus Cordless Vacuum", "Tidewell", "home", 229.00, 20, 4.5, 24,
     "Lightweight cordless stick vacuum with 50 minutes of run time."),
    (123, "Cloudrest Memory Foam Pillow", "Tidewell", "home", 39.99, 90, 4.3, 12,
     "Cooling memory foam pillow with a washable cover."),
    (124, "Alpine Air Purifier", "Tidewell", "home", 179.00, 22, 4.6, 24,
     "HEPA air purifier for rooms up to 45 square metres, whisper quiet at night."),
    (125, "Linen Weighted Blanket", "Tidewell", "home", 89.99, 28, 4.5, 12,
     "Seven kilogram weighted blanket with a breathable linen cover."),
    (126, "Trailhead Daypack", "Ridgeline", "outdoors", 64.99, 45, 4.5, 24,
     "Twenty-four litre water resistant daypack with a padded laptop sleeve."),
    (127, "Insulated Steel Bottle", "Ridgeline", "outdoors", 27.99, 300, 4.7, 12,
     "One litre vacuum insulated bottle, keeps drinks cold for 24 hours."),
    (128, "Ember Camp Lantern", "Ridgeline", "outdoors", 34.99, 65, 4.4, 12,
     "Rechargeable lantern with warm dimmable light that doubles as a power bank."),
    (129, "PowerCore 20K Power Bank", "Kairo", "accessories", 45.99, 110, 4.5, 18,
     "Twenty thousand milliamp hour power bank with fast charging for two devices."),
    (130, "Braided USB-C Cable 2 Pack", "Kairo", "accessories", 14.99, 400, 4.6, 12,
     "Two durable two metre USB-C cables rated for 100 watt charging."),
]

# (id, name, email, phone, address, tier, points, store credit, card brand, last4)
CUSTOMERS = [
    (1, "Maya Patel", "maya.patel@example.com", "555-0142",
     "48 Harbour Street, Apartment 5, Portland, Oregon 97205", "Gold", 2480, 25.00, "Visa", "4242"),
    (2, "Daniel Okafor", "daniel.okafor@example.com", "555-0187",
     "912 Maple Avenue, Austin, Texas 78704", "Silver", 860, 0.00, "Mastercard", "5519"),
    (3, "Sofia Lindqvist", "sofia.lindqvist@example.com", "555-0111",
     "7 Birchwood Lane, Minneapolis, Minnesota 55408", "Member", 120, 10.00, "Visa", "3081"),
    (4, "James Carter", "james.carter@example.com", "555-0165",
     "2301 Orchard Road, Raleigh, North Carolina 27607", "Gold", 3915, 0.00, "Amex", "1007"),
]

HUBS = {
    1: ["Reno, Nevada", "Sacramento, California", "Portland, Oregon"],
    2: ["Memphis, Tennessee", "Dallas, Texas", "Austin, Texas"],
    3: ["Columbus, Ohio", "Chicago, Illinois", "Minneapolis, Minnesota"],
    4: ["Memphis, Tennessee", "Charlotte, North Carolina", "Raleigh, North Carolina"],
}

# Order scenarios. `placed` / `eta` / `delivered` are day offsets from "now"
# (negative = past). `items` is a list of (product_id, quantity).
ORDERS = [
    # --- Maya Patel -----------------------------------------------------
    dict(id=4127, customer=1, status="out_for_delivery", placed=-3, eta=0,
         items=[(101, 1)], method="standard", carrier="SwiftParcel"),
    dict(id=4093, customer=1, status="delivered", placed=-12, delivered=-8,
         items=[(117, 1), (119, 1)], method="standard", carrier="SwiftParcel"),
    dict(id=4156, customer=1, status="processing", placed=0, eta=5,
         items=[(110, 1)], method="standard", carrier=None),
    dict(id=3871, customer=1, status="delivered", placed=-64, delivered=-59,
         items=[(105, 1)], method="express", carrier="NorthStar Express"),
    dict(id=4012, customer=1, status="delivered", placed=-24, delivered=-20,
         items=[(102, 1)], method="standard", carrier="SwiftParcel",
         returned=dict(product=102, reason="defective", status="in_transit", days_ago=4)),
    # --- Daniel Okafor --------------------------------------------------
    dict(id=4138, customer=2, status="shipped", placed=-4, eta=2,
         items=[(121, 1)], method="standard", carrier="SwiftParcel",
         delay="a weather delay at the Dallas sorting facility"),
    dict(id=4149, customer=2, status="processing", placed=-1, eta=4,
         items=[(107, 1), (106, 1)], method="standard", carrier=None),
    dict(id=4051, customer=2, status="delivered", placed=-15, delivered=-11,
         items=[(116, 1)], method="express", carrier="NorthStar Express"),
    dict(id=3990, customer=2, status="cancelled", placed=-30,
         items=[(104, 1)], method="standard", carrier=None),
    # --- Sofia Lindqvist ------------------------------------------------
    dict(id=4144, customer=3, status="shipped", placed=-2, eta=1,
         items=[(124, 1), (123, 2)], method="express", carrier="NorthStar Express"),
    dict(id=4102, customer=3, status="delivered", placed=-9, delivered=-5,
         items=[(126, 1), (127, 2)], method="standard", carrier="SwiftParcel"),
    dict(id=3804, customer=3, status="delivered", placed=-80, delivered=-75,
         items=[(118, 1)], method="standard", carrier="SwiftParcel"),
    # --- James Carter ---------------------------------------------------
    dict(id=4151, customer=4, status="processing", placed=0, eta=3,
         items=[(108, 1), (130, 1)], method="express", carrier=None),
    dict(id=4120, customer=4, status="out_for_delivery", placed=-4, eta=0,
         items=[(112, 1), (114, 2)], method="standard", carrier="SwiftParcel"),
    dict(id=4077, customer=4, status="delivered", placed=-14, delivered=-10,
         items=[(122, 1)], method="standard", carrier="SwiftParcel"),
    dict(id=4033, customer=4, status="delivered", placed=-21, delivered=-17,
         items=[(113, 1), (115, 1)], method="standard", carrier="SwiftParcel",
         returned=dict(product=115, reason="no_longer_needed", status="refunded", days_ago=12)),
]

TAX_RATE = 0.08
FREE_SHIPPING_THRESHOLD_CENTS = 5000
SHIPPING_CENTS = {"standard": 599, "express": 1499}
SHIPPING_DAYS = {"standard": 5, "express": 2}
RETURN_WINDOW_DAYS = 30


def cents(dollars: float) -> int:
    return int(round(dollars * 100))


def shipping_cost_cents(subtotal_cents: int, method: str) -> int:
    if method == "standard" and subtotal_cents >= FREE_SHIPPING_THRESHOLD_CENTS:
        return 0
    return SHIPPING_CENTS[method]


def iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat()


def connect(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _tracking_number(rng: random.Random, carrier: str) -> str:
    prefix = "SP" if carrier.startswith("Swift") else "NX"
    return prefix + "".join(rng.choice("0123456789") for _ in range(10))


def _shipment_events(order: dict, now: datetime) -> list[tuple[datetime, str, str]]:
    """Build a plausible tracking history for an order that has left the warehouse."""
    hubs = HUBS[order["customer"]]
    placed = now + timedelta(days=order["placed"])
    shipped_at = placed + timedelta(hours=20)
    events = [(shipped_at, "Juniper Lane warehouse, " + hubs[0], "Package picked up by carrier")]
    status = order["status"]
    if status == "shipped":
        last = min(now - timedelta(hours=5), shipped_at + timedelta(days=1, hours=6))
        last = max(last, shipped_at + timedelta(hours=2))
        events.append((last, hubs[1], "Arrived at regional sorting facility"))
        if order.get("delay"):
            events.append((now - timedelta(hours=3), hubs[1], "Delayed: " + order["delay"]))
    elif status in ("out_for_delivery", "delivered"):
        end = now if status == "out_for_delivery" else now + timedelta(days=order["delivered"])
        events.append((shipped_at + (end - shipped_at) * 0.45, hubs[1], "Arrived at regional sorting facility"))
        events.append((shipped_at + (end - shipped_at) * 0.8, hubs[2], "Arrived at local delivery depot"))
        if status == "out_for_delivery":
            out_at = now.replace(hour=7, minute=40, second=0, microsecond=0)
            if out_at > now:
                out_at = now - timedelta(minutes=30)
            events.append((out_at, hubs[2], "Out for delivery"))
        else:
            delivered_at = end.replace(hour=14, minute=15, second=0, microsecond=0)
            events.append((delivered_at - timedelta(hours=6), hubs[2], "Out for delivery"))
            events.append((delivered_at, hubs[2], "Delivered, left at front door"))
    return events


def seed(db_path: Path | str = DEFAULT_DB_PATH, now: datetime | None = None) -> None:
    """(Re)create the database with fresh synthetic data."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now()
    rng = random.Random(7)
    conn = connect(db_path)
    try:
        # Rebuild in place (rather than deleting the file) so connections held
        # by live voice sessions keep working after a reset.
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("BEGIN IMMEDIATE")
        for table in ("meta", "tickets", "returns", "shipment_events", "order_items", "orders", "products", "customers"):
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        for statement in SCHEMA.split(";"):
            if statement.strip():
                conn.execute(statement)
        conn.executemany(
            "INSERT INTO products VALUES (?,?,?,?,?,?,?,?,?)",
            [(p[0], p[1], p[2], p[3], cents(p[4]), p[5], p[6], p[7], p[8]) for p in PRODUCTS],
        )
        conn.executemany(
            "INSERT INTO customers VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(c[0], c[1], c[2], c[3], c[4], c[5], c[6], cents(c[7]), c[8], c[9]) for c in CUSTOMERS],
        )
        prices = {p[0]: cents(p[4]) for p in PRODUCTS}
        addresses = {c[0]: c[4] for c in CUSTOMERS}
        return_id = 300
        for order in ORDERS:
            subtotal = sum(prices[pid] * qty for pid, qty in order["items"])
            shipping = shipping_cost_cents(subtotal, order["method"])
            tax = int(round(subtotal * TAX_RATE))
            placed_at = now + timedelta(days=order["placed"], hours=-rng.randint(1, 5))
            delivered_at = None
            eta = None
            if order["status"] == "delivered":
                delivered_at = (now + timedelta(days=order["delivered"])).replace(
                    hour=14, minute=15, second=0, microsecond=0
                )
                eta = delivered_at.date().isoformat()
            elif order["status"] != "cancelled":
                eta = (now + timedelta(days=order["eta"])).date().isoformat()
            carrier = order["carrier"]
            tracking = _tracking_number(rng, carrier) if carrier else None
            conn.execute(
                "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    order["id"], order["customer"], order["status"], iso(placed_at), subtotal,
                    shipping, tax, subtotal + shipping + tax, order["method"], carrier, tracking,
                    eta, iso(delivered_at) if delivered_at else None, order.get("delay"),
                    addresses[order["customer"]],
                ),
            )
            conn.executemany(
                "INSERT INTO order_items VALUES (?,?,?,?)",
                [(order["id"], pid, qty, prices[pid]) for pid, qty in order["items"]],
            )
            if carrier:
                conn.executemany(
                    "INSERT INTO shipment_events VALUES (?,?,?,?)",
                    [(order["id"], iso(at), loc, desc) for at, loc, desc in _shipment_events(order, now)],
                )
            returned = order.get("returned")
            if returned:
                return_id += 1
                qty = dict(order["items"])[returned["product"]]
                refund = prices[returned["product"]] * qty
                refund += int(round(refund * TAX_RATE))
                conn.execute(
                    "INSERT INTO returns VALUES (?,?,?,?,?,?,?,?)",
                    (
                        return_id, order["id"], returned["product"], qty, returned["reason"],
                        returned["status"], refund,
                        iso(now - timedelta(days=returned["days_ago"])),
                    ),
                )
        conn.execute("INSERT INTO meta VALUES ('seeded_on', ?)", (now.date().isoformat(),))
        conn.execute("COMMIT")
    finally:
        conn.close()


def seeded_on(db_path: Path | str = DEFAULT_DB_PATH) -> str | None:
    """The day the data was made, or None if there is no data (older databases have no date either)."""
    if not Path(db_path).exists():
        return None
    conn = connect(db_path)
    try:
        if not conn.execute("SELECT name FROM sqlite_master WHERE name = 'meta'").fetchone():
            return None
        row = conn.execute("SELECT value FROM meta WHERE key = 'seeded_on'").fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def ensure_seeded(db_path: Path | str = DEFAULT_DB_PATH, now: datetime | None = None) -> bool:
    """Make fresh data if there is none or it was made on an earlier day.

    The order dates are relative to the day of seeding, so data left from an earlier
    day has orders "out for delivery" for days and deliveries due in the past.
    Tickets and orders made in test calls are lost then, as with the page's Reset.
    Returns True if it seeded.
    """
    now = now or datetime.now()
    if seeded_on(db_path) == now.date().isoformat():
        return False
    seed(db_path, now)
    return True


if __name__ == "__main__":
    seed()
    print(f"Seeded {DEFAULT_DB_PATH}")
