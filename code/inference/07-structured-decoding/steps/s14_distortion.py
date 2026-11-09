from collections import defaultdict

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, json_schema_to_regex, regex_to_dfa
from lab.kv import KVCache, forward_cached

model, tok = base_model()
SCHEMA = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12},
                                           "field": {"enum": ["math", "physics", "biology"]},
                                           "age": {"type": "integer", "minimum": 0, "maximum": 120}}}
PROMPT = torch.tensor([tok.encode("A record of the scientist, in JSON:\n")])
index = TokenIndex(regex_to_dfa(json_schema_to_regex(SCHEMA)), tok)
removed = defaultdict(list)  # part of the record -> share of the model's probability that the mask removed


@torch.no_grad()
def sample(seed, n=60):
    g, cache, state, text = torch.Generator().manual_seed(seed), KVCache(model.cfg), index.start, ""
    logits = forward_cached(model, PROMPT, cache)[0, -1]
    for i in range(n):
        allowed = index.allowed(state, n - i)
        p = logits.softmax(dim=-1)
        part = "fixed text" if allowed.sum() == 1 else ("name", "field", "age")[min(text.count('": '), 3) - 1]
        removed[part].append(1 - p[allowed].sum().item())
        token = int(torch.multinomial(p.masked_fill(~allowed, 0), 1, generator=g))
        text, state = text + tok.token_text(token), index.advance(state, token)
        if index.finished(state):
            return text
        logits = forward_cached(model, torch.tensor([[token]]), cache)[0, -1]


for seed in range(100):
    sample(seed)
print("part        steps  mask removed, mean  median  steps where it removed over 99 %")
for part, shares in removed.items():
    shares = sorted(shares)
    print(f"{part:10}  {len(shares):5}  {sum(shares) / len(shares):18.3f}  {shares[len(shares) // 2]:6.3f}  "
          f"{sum(s > 0.99 for s in shares):33}")
