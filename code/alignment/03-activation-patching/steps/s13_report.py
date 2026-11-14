import random

import torch
from lab.assistant import assistant
from lab.interp import run_with_cache
from pairs import batch, bootstrap, prompt, restoration, right_words, word_pairs

model, tok = assistant("base")
pairs = word_pairs(model, tok, n=200)
clean, corrupt, right, wrong = batch(tok, pairs)
sites = ["embed", "resid.0", "resid.1", "resid.2", "attn.0", "mlp.0", "mlp.1", "mlp.2"]
sites += ["attn.3", "mlp.3"] + [f"head.{b}.{j}" for b in range(4) for j in range(4)]
effect = restoration(model, clean, corrupt, right, wrong, sites)
# the noise floor: the same patches from a third word with the corrupted word's first letter
rng, words = random.Random(5), right_words(model, tok, limit=4000)  # every seen word
keep = [i for i, (_, b) in enumerate(pairs) if any(w[0] == b[0] and w != b for w in words)]
third = [rng.choice([w for w in words if w[0] == pairs[i][1][0] and w != pairs[i][1]])
         for i in keep]
_, other = run_with_cache(model, torch.tensor([prompt(tok, w) for w in third]), sites)
floor = restoration(model, clean[keep], corrupt[keep], right[keep], wrong[keep], sites,
                    values=other)
lo, _ = bootstrap(effect)
_, floor_hi = bootstrap(floor)
ceiling = floor_hi.abs().max()  # the largest upper bound of any site's floor
print(f"noise floor ({len(keep)} pairs): a source with the corrupted word's letter "
      f"restores at most {ceiling:.3f}")
print("site       position   share restored   95 % interval low")
for i, site in enumerate(sites):
    for j, p in enumerate(range(9, 14)):
        if lo[i, j] > ceiling:
            print(f"{site:<10} {p:8d}   {effect[i, j].mean():14.2f}   {lo[i, j]:17.2f}")
