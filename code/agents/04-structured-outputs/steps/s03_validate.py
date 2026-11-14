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


valid, shown = Counter(), set()
for (text, mode), order in zip(replies, ORDERS, strict=True):
    try:
        errors = validate(decode(text), SCHEMA)
    except (json.JSONDecodeError, ValueError):
        continue
    valid[mode] += not errors
    if errors and mode not in shown:
        shown.add(mode)
        print(f"{mode or order['status']:14} {'; '.join(errors)}")
print(f"valid: {sum(valid.values())} of 1000")
