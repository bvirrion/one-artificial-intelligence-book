import json
from collections import Counter

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, constrained_generate, json_schema_to_regex, regex_to_dfa
from lab.kv import generate_cached

model, tok = base_model()
SCHEMA = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12},
                                           "field": {"enum": ["math", "physics", "biology"]},
                                           "age": {"type": "integer", "minimum": 0, "maximum": 120}}}
PROMPT = torch.tensor([tok.encode("A record of the scientist, in JSON:\n")])
index = TokenIndex(regex_to_dfa(json_schema_to_regex(SCHEMA)), tok)


def parsed(text):
    """The JSON value at the start of text, or None: an unconstrained model may write on after it."""
    try:
        return json.JSONDecoder().raw_decode(text.lstrip())[0]
    except json.JSONDecodeError:
        return None


free = [tok.decode(generate_cached(model, PROMPT, 60, temperature=1.0, seed=s)[0, PROMPT.shape[1]:].tolist())
        for s in range(100)]
held = [tok.decode(constrained_generate(model, tok, index, PROMPT, 60, temperature=1.0, seed=s)[0, PROMPT.shape[1]:]
                   .tolist()) for s in range(100)]
for name, texts in (("unconstrained", free), ("constrained", held)):
    values = [parsed(t) for t in texts]
    print(f"{name:13}: {sum(v is not None for v in values)}/100 start with a JSON value, "
          f"{sum(isinstance(v, dict) for v in values)}/100 with an object")
records = [json.loads(t) for t in held]
print("fields:", dict(Counter(r["field"] for r in records)))
print("ages: from", min(r["age"] for r in records), "to", max(r["age"] for r in records),
      "; names with a letter:", sum(any(c.isalpha() for c in r["name"]) for r in records))
print("unconstrained, first sample:", repr(free[0][:70]))
