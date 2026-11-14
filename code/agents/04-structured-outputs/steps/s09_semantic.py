import json
from collections import Counter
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


flags = {"valid": Counter(), "semantic": Counter(), "source": Counter()}
shown = set()
for (text, mode), order in zip(replies, ORDERS, strict=True):
    try:
        r = decode(text)
    except (json.JSONDecodeError, ValueError):
        continue
    if validate(r, SCHEMA):
        continue
    flags["valid"][mode] += 1
    flags["semantic"][mode] += bool(semantic(r))
    flags["source"][mode] += r != order  # possible only where the truth is at hand
    if semantic(r) and mode not in shown:
        shown.add(mode)
        print(f"{mode}: {semantic(r)}")
print("mode            valid  semantic  source")
for mode in sorted(flags["valid"], key=lambda m: m or ""):
    print(f"{mode or 'correct':15} {flags['valid'][mode]:5} {flags['semantic'][mode]:9} "
          f"{flags['source'][mode]:7}")
