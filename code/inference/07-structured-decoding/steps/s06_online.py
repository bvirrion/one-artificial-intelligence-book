import json
import time

import torch
from lab.base_model import base_model
from lab.grammar import json_schema_to_regex, regex_to_dfa
from lab.kv import KVCache, forward_cached

model, tok = base_model()
SCHEMA = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12},
                                           "field": {"enum": ["math", "physics", "biology"]},
                                           "age": {"type": "integer", "minimum": 0, "maximum": 120}}}
PROMPT = torch.tensor([tok.encode("A record of the scientist, in JSON:\n")])
dfa = regex_to_dfa(json_schema_to_regex(SCHEMA))
SPENT = {"mask": 0.0, "model": 0.0, "steps": 0}


def walk(state, token):
    """Run all of a token's bytes through the automaton: the state after them, or -1."""
    for b in tok.vocab[token]:
        state = int(dfa.trans[state, b])
        if state < 0:
            break
    return state


def allowed_online(state):
    start = time.perf_counter()
    mask = torch.tensor([t < 512 and walk(state, t) >= 0 for t in range(tok.vocab_size)])
    SPENT["mask"], SPENT["steps"] = SPENT["mask"] + time.perf_counter() - start, SPENT["steps"] + 1
    return mask


@torch.no_grad()
def sample(seed, n=60):
    """One constrained sample at temperature 1: a token is allowed if all its characters fit the automaton."""
    g, cache, state, out = torch.Generator().manual_seed(seed), KVCache(model.cfg), dfa.start, []
    logits = forward_cached(model, PROMPT, cache)[0, -1]
    for _ in range(n):
        allowed = allowed_online(state)
        token = int(torch.multinomial(logits.masked_fill(~allowed, float("-inf")).softmax(dim=-1), 1, generator=g))
        out.append(token)
        state = walk(state, token)
        if dfa.accept[state] and not (dfa.trans[state] >= 0).any():
            break
        start = time.perf_counter()
        logits = forward_cached(model, torch.tensor([[token]]), cache)[0, -1]
        SPENT["model"] += time.perf_counter() - start
    return tok.decode(out)


def parses(text):
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


torch.set_num_threads(1)
texts = [sample(seed) for seed in range(100)]
steps = SPENT["steps"]
print(f"parse as JSON: {sum(map(parses, texts))}/100; match the schema's pattern: {sum(map(dfa.matches, texts))}/100")
print(f"{steps} steps; per step: mask {1000 * SPENT['mask'] / steps:.3f} ms, "
      f"model {1000 * SPENT['model'] / steps:.3f} ms")
for text in texts[:3]:
    print(repr(text))
