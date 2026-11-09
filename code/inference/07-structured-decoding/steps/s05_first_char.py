import json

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
FIRST = torch.tensor([tok.vocab[t][0] for t in range(tok.vocab_size)])  # each token's first byte
ORDINARY = torch.arange(tok.vocab_size) < 512


@torch.no_grad()
def sample(seed, n=60):
    """One constrained sample at temperature 1: a token is allowed if its first character fits the automaton."""
    g, cache, state, out = torch.Generator().manual_seed(seed), KVCache(model.cfg), dfa.start, []
    logits = forward_cached(model, PROMPT, cache)[0, -1]
    for _ in range(n):
        allowed = torch.from_numpy(dfa.trans[state] >= 0)[FIRST] & ORDINARY
        token = int(torch.multinomial(logits.masked_fill(~allowed, float("-inf")).softmax(dim=-1), 1, generator=g))
        out.append(token)
        state = int(dfa.trans[state, tok.vocab[token][0]])  # the automaton reads the first character
        if dfa.accept[state] and not (dfa.trans[state] >= 0).any():
            break
        logits = forward_cached(model, torch.tensor([[token]]), cache)[0, -1]
    return tok.decode(out)


def parses(text):
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


texts = [sample(seed) for seed in range(100)]
print(f"parse as JSON: {sum(map(parses, texts))}/100; match the schema's pattern: {sum(map(dfa.matches, texts))}/100")
for text in [t for t in texts if not dfa.matches(t)][:4]:
    print(repr(text))
