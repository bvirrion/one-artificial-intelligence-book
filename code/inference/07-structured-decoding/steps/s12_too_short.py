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


@torch.no_grad()
def sample(n, seed=1):
    """Budget-masked sampling, without checking first that n tokens can hold the shortest finished text."""
    g, cache, state, out = torch.Generator().manual_seed(seed), KVCache(model.cfg), index.start, []
    logits = forward_cached(model, PROMPT, cache)[0, -1]
    for i in range(n):
        logits = logits.masked_fill(~index.allowed(state, n - i), float("-inf"))
        out.append(int(torch.multinomial(logits.softmax(dim=-1), 1, generator=g)))
        state = index.advance(state, out[-1])
        if index.finished(state):
            break
        logits = forward_cached(model, torch.tensor([out[-1:]]), cache)[0, -1]
    return tok.decode(out)


print(f"the shortest finished text takes {index.left[index.start]} tokens")
for n in (40, 20):
    try:
        print(f"{n} tokens: {sample(n)}")
    except RuntimeError as error:  # the message only: a traceback's line numbers are not part of the lesson
        print(f"{n} tokens: RuntimeError: {error}")
