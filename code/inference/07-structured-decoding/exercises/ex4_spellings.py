"""Exercise 7.4: the mask allows every way of writing the text in tokens, not only the tokeniser's own. How often
does a constrained sample use a spelling that tok.encode would never produce, and where?"""
from collections import Counter

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, constrained_generate, json_schema_to_regex, regex_to_dfa

model, tok = base_model()
SCHEMA = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12},
                                           "field": {"enum": ["math", "physics", "biology"]},
                                           "age": {"type": "integer", "minimum": 0, "maximum": 120}}}
PROMPT = torch.tensor([tok.encode("A record of the scientist, in JSON:\n")])
index = TokenIndex(regex_to_dfa(json_schema_to_regex(SCHEMA)), tok)
odd, fields = 0, Counter()
for seed in range(100):
    out = constrained_generate(model, tok, index, PROMPT, 60, temperature=1.0, seed=seed)[0, PROMPT.shape[1]:]
    text = tok.decode(out.tolist())
    odd += out.tolist() != tok.encode(text)
    start = text.index('"field": "') + 10
    value = text[start: text.index('"', start)]
    spelled, at = [], 0  # the tokens that wrote the field's value
    for piece in map(tok.token_text, out.tolist()):
        if start <= at < start + len(value):
            spelled.append(piece)
        at += len(piece)
    fields[value, "/".join(spelled), "/".join(tok.token_text(t) for t in tok.encode(value))] += 1
print(f"samples whose tokens differ from tok.encode of their own text: {odd}/100")
print("field     spelled as          tok.encode spells it  samples")
for (value, spelled, canonical), n in fields.most_common(8):
    print(f"{value:8}  {spelled:18}  {canonical:20}  {n:7}")
