import json

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, constrained_generate, json_schema_to_regex, regex_to_dfa

model, tok = base_model()
UNBOUNDED = {"type": "object", "properties": {"note": {"type": "string"}}}
PROMPT = torch.tensor([tok.encode("A note about the experiment, in JSON:\n")])
index = TokenIndex(regex_to_dfa(json_schema_to_regex(UNBOUNDED)), tok)


def parses(text):
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


shortest = int(index.left[index.start])
print(f"the shortest finished text takes {shortest} tokens")
for n in (40, 20, shortest):  # the budget: a token is allowed only if the text can still end in the tokens left
    outs = [constrained_generate(model, tok, index, PROMPT, n, temperature=1.0, seed=s)[0, PROMPT.shape[1]:]
            for s in range(100)]
    texts = [tok.decode(out.tolist()) for out in outs]
    print(f"limit {n:2}: {sum(map(parses, texts))}/100 parse, {sum(len(o) < n for o in outs)} closed before the"
          f" limit; {texts[0]!r}")
