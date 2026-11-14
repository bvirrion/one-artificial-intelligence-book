import json

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, constrained_generate, json_schema_to_regex, regex_to_dfa
from lab.tools import validate
from writer import ITEMS, ORDERS

torch.set_num_threads(1)
model, tok = base_model()  # BASE, Book 5's model of the corpus: 128 tokens of context
LINE = {"type": "object", "properties": {  # one line of an order: a whole order does not fit
    "item": {"enum": list(ITEMS)},
    "qty": {"type": "integer", "minimum": 0, "maximum": 99},
    "price": {"type": "integer", "minimum": 0, "maximum": 999},
    "total": {"type": "integer", "minimum": 0, "maximum": 99999}},
    "required": ["item", "qty", "price", "total"], "additionalProperties": False}
dfa = regex_to_dfa(json_schema_to_regex(LINE))
index = TokenIndex(dfa, tok)
print(f"automaton: {len(dfa.trans)} states; index: {index.next.shape[0]} states "
      f"x {index.next.shape[1]} tokens")
right = {"item": 0, "qty": 0, "price": 0, "total = qty x price": 0}
valid = 0
for o in ORDERS[:100]:
    prompt = f"{o['qty']} {o['item']} at {o['price']} cents each.\nJSON: "
    ids = torch.tensor([tok.encode(prompt)])
    out = constrained_generate(model, tok, index, ids, 60, temperature=0)
    text = tok.decode(out[0, ids.shape[1]:].tolist())
    r = json.loads(text)
    valid += not validate(r, LINE)
    for k in ("item", "qty", "price"):
        right[k] += r[k] == o[k]
    right["total = qty x price"] += r["total"] == r["qty"] * r["price"]
    if o is ORDERS[0]:
        print(prompt + text)
print(f"parse 100 of 100, valid {valid} of 100; right: "
      + ", ".join(f"{k} {n}" for k, n in right.items()))
