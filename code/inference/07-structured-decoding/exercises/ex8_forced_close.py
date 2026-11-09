"""Exercise 7.8: the budget of s11 ends the note when the tokens run out. How likely did the model itself find the
closing quote at the step where the budget forced it?"""
import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, json_schema_to_regex, regex_to_dfa
from lab.kv import KVCache, forward_cached

model, tok = base_model()
PROMPT = torch.tensor([tok.encode("A note about the experiment, in JSON:\n")])
index = TokenIndex(regex_to_dfa(json_schema_to_regex({"type": "object", "properties": {"note": {"type": "string"}}})),
                   tok)
QUOTE = tok.encode('"')[0]


@torch.no_grad()
def closing(seed, n):
    """The model's probability of the closing quote at the step it was written, and whether the budget forced it."""
    g, cache, state = torch.Generator().manual_seed(seed), KVCache(model.cfg), index.start
    logits, text = forward_cached(model, PROMPT, cache)[0, -1], ""
    for i in range(n):
        p = logits.softmax(dim=-1)
        allowed = index.allowed(state, n - i)
        token = int(torch.multinomial(p.masked_fill(~allowed, 0), 1, generator=g))
        if len(text) >= len('{"note": "') and token == QUOTE:  # no token holds a quote and something else
            return p[QUOTE].item(), int(allowed.sum()) == 1
        text += tok.token_text(token)
        state = index.advance(state, token)
        logits = forward_cached(model, torch.tensor([[token]]), cache)[0, -1]


for n in (40, 20):
    runs = [closing(s, n) for s in range(100)]
    forced = sorted(p for p, f in runs if f)
    free = sorted(p for p, f in runs if not f)
    print(f"limit {n}: {len(forced)} closed by force, model's probability of the quote then: median "
          f"{forced[len(forced) // 2]:.4f}; {len(free)} closed freely, median {free[len(free) // 2]:.4f}")
