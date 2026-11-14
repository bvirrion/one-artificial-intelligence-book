import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.interp import run_with_cache, run_with_patch, site_mean
from torch.nn.functional import cross_entropy

model, tok = base_model("base")
val = load_corpus("base").val
g = torch.Generator().manual_seed(7)
x, y = batch(val, 128, 64, g)
other, _ = batch(val, 128, 64, g)  # other windows, to resample from
heads = [f"head.{b}.{j}" for b in range(4) for j in range(4)]
_, theirs = run_with_cache(model, other, heads)


def loss(patch):
    logits = run_with_patch(model, x, patch)
    return cross_entropy(logits.flatten(0, 1), y.flatten()).item()


clean = loss({})
print(f"clean val loss {clean:.3f}; loss added when each head is replaced by")
print("head      zero     mean   resample")
for h in heads:
    mean = site_mean(model, val, h, windows=256, seed=3)  # (T, d_h), over other windows
    added = [loss({h: torch.zeros_like}) - clean,
             loss({h: lambda t, m=mean: m.expand_as(t)}) - clean,
             loss({h: lambda t, h=h: theirs[h]}) - clean]
    print(f"{h}  " + "  ".join(f"{a:7.3f}" for a in added))
