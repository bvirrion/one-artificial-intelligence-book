import time

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, json_schema_to_regex, regex_to_dfa

model, tok = base_model()
torch.set_num_threads(1)


def schema(size):
    return {"type": "object", "properties": {"name": {"type": "string", "maxLength": size},
                                             "field": {"enum": ["math", "physics", "biology"]},
                                             "age": {"type": "integer", "minimum": 0, "maximum": 120}}}


def online(dfa, state):
    """The mask of s06: every token's bytes walked through the automaton, now."""
    out = []
    for t in range(tok.vocab_size):
        s = state
        for b in tok.vocab[t]:
            s = int(dfa.trans[s, b])
            if s < 0:
                break
        out.append(t < 512 and s >= 0)
    return torch.tensor(out)


def best(f, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return 1000 * min(times)


print("maxLength  states  index entries  build ms  online mask ms per step  index mask ms per step")
for size in (12, 48, 192):
    dfa = regex_to_dfa(json_schema_to_regex(schema(size)))
    build = best(lambda dfa=dfa: TokenIndex(dfa, tok), 3)
    index = TokenIndex(dfa, tok)
    states = range(len(dfa.trans))
    walk = best(lambda dfa=dfa, states=states: [online(dfa, s) for s in states], 3) / len(states)
    look = best(lambda index=index, states=states: [index.allowed(s, 20) for s in states], 20) / len(states)
    assert all(torch.equal(online(dfa, s), index.allowed(s)) for s in states)
    print(f"{size:9}  {len(states):6}  {int((index.next >= 0).sum()):13,}  {build:8.1f}  {walk:23.3f}  {look:22.4f}")
