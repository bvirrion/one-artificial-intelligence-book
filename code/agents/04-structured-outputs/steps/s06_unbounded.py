import json
import random
import textwrap

from lab.chat import load_tokenizer
from lab.tools import validate
from writer import ITEMS, ORDERS, ask, note, repair

tok = load_tokenizer()  # the chat tokeniser of Books 5 and 9, to count tokens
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


def errors_of(text):
    try:
        return validate(decode(text), SCHEMA)
    except (json.JSONDecodeError, ValueError) as e:
        return [f"not JSON: {e}"]


i = next(i for i, o in enumerate(ORDERS) if o["status"] == "cancelled")
o, rng, rounds, tokens = ORDERS[i], random.Random(f"repair:0:{i}"), 0, 0
text, mode = ask(o, i)  # STAND-IN writer
print(textwrap.fill(note(o), 90))
CAP = 1000  # stands for "until it is valid": this loop has no other end
while errors_of(text) and rounds < CAP:
    shown = f"{text}\nFix these errors:\n" + "\n".join(errors_of(text))
    text = repair(o, mode, rng, fix=0.9)  # a writer that fixes 90 % of what it is shown
    rounds += 1
    tokens += len(tok.encode(note(o))) + len(tok.encode(shown)) + len(tok.encode(text))
print(f"round {rounds}, {tokens} tokens so far")
print(errors_of(text)[0])
