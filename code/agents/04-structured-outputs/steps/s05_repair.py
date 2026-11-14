import json
import random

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


def run(fix, rounds=4, seed=0):
    """Per order, the round at which its reply became valid (0: the first reply) or None;
    the calls made, and the tokens sent and received."""
    done, calls, tokens = [], 0, 0
    for i, o in enumerate(ORDERS):
        text, mode = ask(o, i)  # STAND-IN writer, its rates in MODES
        rng, asked = random.Random(f"repair:{seed}:{i}"), len(tok.encode(note(o)))
        calls, tokens = calls + 1, tokens + asked + len(tok.encode(text))
        for r in range(rounds + 1):
            errors = errors_of(text)
            if not errors or r == rounds:
                done.append(None if errors else r)
                break
            shown = f"{text}\nFix these errors:\n" + "\n".join(errors)
            text = repair(o, mode, rng, fix)  # right with chance fix
            calls += 1
            tokens += asked + len(tok.encode(shown)) + len(tok.encode(text))
    return done, calls, tokens


for fix in (0.3, 0.6, 0.9):
    done, calls, tokens = run(fix)
    share = [sum(d is not None and d <= r for d in done) / 1000 for r in range(5)]
    print(f"fix {fix}: valid after 0-4 rounds " + " ".join(f"{s:.3f}" for s in share)
          + f"; {calls} calls, {tokens} tokens")
