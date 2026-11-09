import json

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, constrained_generate, json_schema_to_regex, regex_to_dfa
from lab.kv import KVCache, forward_cached

model, tok = base_model()
UNBOUNDED = {"type": "object", "properties": {"note": {"type": "string"}}}  # no maxLength
PROMPT = torch.tensor([tok.encode("A note about the experiment, in JSON:\n")])
index = TokenIndex(regex_to_dfa(json_schema_to_regex(UNBOUNDED)), tok)


@torch.no_grad()
def until_finished(seed):
    """Constrained sampling with no limit on tokens: stop when the text is finished, and only then."""
    g, cache, state, out = torch.Generator().manual_seed(seed), KVCache(model.cfg), index.start, []
    logits = forward_cached(model, PROMPT, cache)[0, -1]
    while not index.finished(state):
        logits = logits.masked_fill(~index.allowed(state), float("-inf"))
        out.append(int(torch.multinomial(logits.softmax(dim=-1), 1, generator=g)))
        state = index.advance(state, out[-1])
        logits = forward_cached(model, torch.tensor([out[-1:]]), cache)[0, -1]
    return tok.decode(out)


for seed in range(3):
    try:
        print(repr(until_finished(seed)))
    except ValueError as error:  # the message only: a traceback's line numbers are not part of the lesson
        print(f"seed {seed}: ValueError: {error}")
cut = [tok.decode(constrained_generate(model, tok, index, PROMPT, 40, temperature=1.0, seed=s, budget=False)
                  [0, PROMPT.shape[1]:].tolist()) for s in range(100)]
finished = sum(t.endswith('"}') for t in cut)
print(f"with a limit of 40 tokens and no budget: {finished}/100 finished; one cut: {cut[0][-30:]!r}")
try:
    json.loads(cut[0])
except json.JSONDecodeError as error:
    print(f"json.loads: {error}")
