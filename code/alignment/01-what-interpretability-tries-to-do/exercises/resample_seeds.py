"""Exercise 7: resample ablation of heads 0.1 and 0.3 with three different sets of source windows."""
import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.interp import run_with_cache, run_with_patch
from torch.nn.functional import cross_entropy

model, tok = base_model("base")
val = load_corpus("base").val
x, y = batch(val, 128, 64, torch.Generator().manual_seed(7))


def loss(patch):
    return cross_entropy(run_with_patch(model, x, patch).flatten(0, 1), y.flatten()).item()


clean = loss({})
print("source seed   head.0.1   head.0.3")
for seed in (21, 22, 23):
    other, _ = batch(val, 128, 64, torch.Generator().manual_seed(seed))
    _, theirs = run_with_cache(model, other, ["head.0.1", "head.0.3"])
    added = [loss({h: lambda t, h=h, th=theirs: th[h]}) - clean for h in ("head.0.1", "head.0.3")]
    print(f"{seed:11}   {added[0]:8.3f}   {added[1]:8.3f}")
