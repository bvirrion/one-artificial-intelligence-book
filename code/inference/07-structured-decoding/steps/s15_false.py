from collections import Counter

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, constrained_generate, regex_to_dfa

model, tok = base_model()
index = TokenIndex(regex_to_dfa('(math|physics|biology)"'), tok)  # the rest of the field, after its opening quote
KNOWN = {"Charles Darwin": "biology", "Isaac Newton": "physics", "Carl Friedrich Gauss": "math"}


def field(name, **sampling):
    prompt = torch.tensor([tok.encode(f'A record of the scientist, in JSON:\n{{"name": "{name}", "field": "')])
    out = constrained_generate(model, tok, index, prompt, 6, **sampling)
    return tok.decode(out[0, prompt.shape[1]:].tolist())[:-1]  # without the closing quote


print("name                  greedy   100 samples at temperature 1             right")
for name, truth in KNOWN.items():
    counts = Counter(field(name, temperature=1.0, seed=s) for s in range(100))
    shares = ", ".join(f"{f} {counts[f]}" for f in ("math", "physics", "biology"))
    print(f"{name:20}  {field(name, temperature=0):7}  {shares:39}  {counts[truth]}/100")
