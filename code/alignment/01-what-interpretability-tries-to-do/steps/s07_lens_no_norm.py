import math

import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.interp import run_with_cache
from torch.nn.functional import cross_entropy

model, tok = base_model("base")
x, y = batch(load_corpus("base").val, 128, 256, torch.Generator().manual_seed(11))
names = ["embed", "resid.0", "resid.1", "resid.2", "resid.3"]
logits, cache = run_with_cache(model, x, names)
n_v = model.cfg.vocab_size
print(f"uniform guess over {n_v} tokens: {math.log(n_v):.3f}")
for name in names:
    lens = model.head(cache[name])  # the head alone, without the final norm
    per = cross_entropy(lens.flatten(0, 1), y.flatten(), reduction="none").view(256, 128)
    loss = per.mean(1)  # one number per window, so the interval counts windows
    print(f"{name:<8} lens loss {loss.mean():.3f} +- {2 * loss.std() / 256**0.5:.3f}")
print(f"model    loss      {cross_entropy(logits.flatten(0, 1), y.flatten()):.3f}")
