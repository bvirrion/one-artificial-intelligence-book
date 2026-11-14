"""Exercise 6: how far each component's mean lies from zero, against its typical size."""
import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.interp import run_with_cache, site_mean

model, tok = base_model("base")
val = load_corpus("base").val
x, _ = batch(val, 128, 64, torch.Generator().manual_seed(7))
names = ["head.0.1", "head.0.3", "attn.0", "mlp.0", "mlp.1", "mlp.3"]
_, cache = run_with_cache(model, x, names)
print("component   typical norm   norm of its mean   ratio")
for n in names:
    typical = cache[n].norm(dim=-1).mean().item()
    mean = site_mean(model, val, n, windows=256, seed=3).norm(dim=-1).mean().item()
    print(f"{n:<10} {typical:13.2f} {mean:18.2f} {mean / typical:7.2f}")
