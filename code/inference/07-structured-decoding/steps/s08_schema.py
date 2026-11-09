import json

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, constrained_generate, json_schema_to_regex, regex_to_dfa

model, tok = base_model()
SCHEMA = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12},
                                           "field": {"enum": ["math", "physics", "biology"]},
                                           "age": {"type": "integer", "minimum": 0, "maximum": 120}}}
PROMPT = torch.tensor([tok.encode("A record of the scientist, in JSON:\n")])


def follows_schema(record):
    """The schema's rules, checked on the parsed value, independently of the pattern."""
    return (list(record) == ["name", "field", "age"] and isinstance(record["name"], str)
            and len(record["name"]) <= 12 and record["field"] in ("math", "physics", "biology")
            and isinstance(record["age"], int) and 0 <= record["age"] <= 120)


pattern = json_schema_to_regex(SCHEMA)
index = TokenIndex(regex_to_dfa(pattern), tok)
print(pattern)
print(f"{len(index.next)} states, {int((index.next >= 0).sum()):,} allowed (state, token) pairs, "
      f"at least {index.left[index.start]} tokens to finish")
for seed in (1, 2, 3):
    out = constrained_generate(model, tok, index, PROMPT, 60, temperature=1.0, seed=seed)
    text = tok.decode(out[0, PROMPT.shape[1]:].tolist())
    print(f"{text}  ->  schema: {follows_schema(json.loads(text))}")
