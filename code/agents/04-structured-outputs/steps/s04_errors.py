import json
from collections import Counter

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


CAUGHT = {"parser": Counter(), "validator": Counter(), "neither": Counter()}
for text, mode in replies:
    try:
        record = decode(text)
    except (json.JSONDecodeError, ValueError):
        CAUGHT["parser"][mode] += 1
        continue
    CAUGHT["validator" if validate(record, SCHEMA) else "neither"][mode] += 1
for where, modes in CAUGHT.items():
    print(f"{where:9}", ", ".join(f"{m or 'correct'} {n}" for m, n in modes.most_common()))
text = next(t for t, mode in replies if mode == "string number")
r = json.loads(text)  # parses: a string where the integer belongs
line = f"{r['qty']} {r['item']}: {r['qty'] * r['price']} cents"
print(f"{line[:60]}... ({len(line)} characters)")
