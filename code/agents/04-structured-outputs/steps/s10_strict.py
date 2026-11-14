import json
from datetime import date

from lab.tools import validate
from writer import ITEMS, ORDERS, ask

replies = [ask(o, i) for i, o in enumerate(ORDERS)]  # STAND-IN writer, its rates in MODES
DAY = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["order", "customer", "item", "qty", "price", "total", "status",
                       "ordered", "shipped"],
          "properties": {
              "order": {"type": "integer", "minimum": 1000, "maximum": 9999},
              "customer": {"type": "object", "required": ["name", "city"],
                           "properties": {"name": {"type": "string", "maxLength": 12},
                                          "city": {"type": "string", "maxLength": 12}}},
              "item": {"enum": list(ITEMS)},
              "qty": {"type": "integer", "minimum": 1},
              "price": {"type": "integer", "minimum": 1},
              "total": {"type": "integer", "minimum": 1},
              "status": {"enum": ["paid", "pending", "refunded"]},
              "ordered": DAY, "shipped": DAY}}


def decode(text):
    """The JSON value that starts at the first {, and nothing after it."""
    return json.JSONDecoder().raw_decode(text, text.index("{"))[0]


def semantic(r):
    """What the schema cannot say: the total is the product; the days exist, in order."""
    problems = [] if r["total"] == r["qty"] * r["price"] else ["total is not qty x price"]
    try:
        if date.fromisoformat(r["shipped"]) < date.fromisoformat(r["ordered"]):
            problems.append("shipped before it was ordered")
    except ValueError as e:
        problems.append(str(e))
    return problems


def lenient(r):
    """Coerce what reads as a number where the schema wants an integer: "16", 4.41."""
    r = dict(r)
    for k in ("order", "qty", "price", "total"):
        if isinstance(r.get(k), (str, float)):
            try:
                r[k] = int(float(r[k]))
            except ValueError:
                pass
    return r


for name, read in (("strict", lambda r: r), ("lenient", lenient)):
    accepted = right = caught = silent = 0
    for (text, _), order in zip(replies, ORDERS, strict=True):
        try:
            r = read(decode(text))
        except (json.JSONDecodeError, ValueError):
            continue
        if validate(r, SCHEMA):
            continue
        accepted += 1
        right += r == order
        caught += r != order and bool(semantic(r))
        silent += r != order and not semantic(r)
    print(f"{name:8} accepts {accepted}: right {right}; wrong {caught} flagged by the "
          f"semantic check, {silent} silent")
