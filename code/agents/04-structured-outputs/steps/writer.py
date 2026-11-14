"""GENERATED orders, and a STAND-IN for a model that turns an order's note into JSON.
Knobs: MODES, the rate of each way the writer breaks a reply, drawn per reply with its own
seed; CANCELLED, the share of orders the schema cannot hold; fix, in repair()."""
import json
import random
from datetime import date, timedelta

ITEMS = ("pencils", "rulers", "notebooks", "erasers", "maps", "globes")
NAMES = ("Ada", "Ines", "Kofi", "Mei", "Omar", "Sven", "Tara", "Yuki")
CITIES = ("Paris", "Lagos", "Lima", "Oslo", "Pune", "Quito", "Riga")
MODES = {"trailing comma": 0.01, "cut short": 0.01, "prose around": 0.01,
         "string number": 0.01, "decimal price": 0.005, "extra field": 0.005,
         "missing field": 0.005, "wrong total": 0.01, "shipped first": 0.005,
         "wrong qty": 0.005}
CANCELLED = 0.003  # orders whose status the schema does not list


def make_order(rng):
    qty, price, day = rng.randint(1, 20), rng.randint(50, 900), rng.randrange(300)
    day = date(2026, 1, 1) + timedelta(day)
    status = rng.choice(("paid", "pending", "refunded"))
    return {"order": rng.randint(1000, 9999),
            "customer": {"name": rng.choice(NAMES), "city": rng.choice(CITIES)},
            "item": rng.choice(ITEMS), "qty": qty, "price": price, "total": qty * price,
            "status": "cancelled" if rng.random() < CANCELLED else status,
            "ordered": day.isoformat(),
            "shipped": (day + timedelta(rng.randint(1, 9))).isoformat()}


ORDERS = [make_order(random.Random(f"order:{i}")) for i in range(1000)]


def note(o):
    """The text the writer reads: every fact of the order, in words."""
    c = o["customer"]
    return (f"Order {o['order']} from {c['name']} in {c['city']}: {o['qty']} {o['item']} "
            f"at {o['price']} cents each, {o['status']}; ordered {o['ordered']}, "
            f"shipped {o['shipped']}.")


def write(o, mode):
    """The order as JSON, broken the way `mode` says (None: not broken)."""
    r = dict(o)
    if mode == "string number":
        r["qty"] = str(o["qty"])
    elif mode == "decimal price":
        r["price"] = o["price"] / 100  # euros where the schema says cents
    elif mode == "extra field":
        r["discount"] = 0
    elif mode == "missing field":
        del r["shipped"]
    elif mode == "wrong total":
        r["total"] = o["price"]  # the unit price where the total belongs
    elif mode == "shipped first":
        r["ordered"], r["shipped"] = o["shipped"], o["ordered"]
    elif mode == "wrong qty":
        r["qty"], r["total"] = o["qty"] + 1, (o["qty"] + 1) * o["price"]
    text = json.dumps(r)
    if mode == "trailing comma":
        text = text[:-1] + ", }"
    elif mode == "cut short":
        text = text[:len(text) * 2 // 3]
    elif mode == "prose around":
        text = f"Here is the order:\n{text}\nPrices are in cents {{as asked}}."
    return text


def ask(o, i, seed=0):
    """(reply, mode): the writer's first reply to order i; mode is drawn with MODES' rates."""
    u, mode = random.Random(f"{seed}:{i}").random(), None
    for name, rate in MODES.items():
        if mode is None and u < rate:
            mode = name
        u -= rate
    return write(o, mode), mode


def repair(o, mode, rng, fix):
    """The reply after the writer is shown its errors: right with chance fix, else broken
    the same way. Right means true: a cancelled order is written as cancelled."""
    return write(o, None) if rng.random() < fix else write(o, mode)
