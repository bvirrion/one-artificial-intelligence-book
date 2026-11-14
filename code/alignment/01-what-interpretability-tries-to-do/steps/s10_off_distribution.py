import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.interp import hooks, run_with_cache, site_mean
from torch.nn.functional import cross_entropy

model, tok = base_model("base")
val = load_corpus("base").val
g = torch.Generator().manual_seed(7)
x, y = batch(val, 128, 64, g)
other, _ = batch(val, 128, 64, g)
_, theirs = run_with_cache(model, other, ["mlp.0"])
# mlp_in.1 is what block 1's feed-forward layer reads
logits, clean = run_with_cache(model, x, ["mlp_in.1"])
base = cross_entropy(logits.flatten(0, 1), y.flatten())
centre = clean["mlp_in.1"].mean(0)
radius = (clean["mlp_in.1"] - centre).norm(dim=-1).flatten().quantile(0.99)
mean = site_mean(model, val, "mlp.0", windows=256, seed=3)
print(f"clean inputs of mlp_in.1: 0.99 lie within {radius:.2f} of their mean")
ways = {"zero": torch.zeros_like, "mean": lambda t: mean.expand_as(t),
        "resample": lambda t: theirs["mlp.0"]}
for way, fn in ways.items():
    seen = {}
    keep = {"mlp.0": fn, "mlp_in.1": lambda t, s=seen: s.update(a=t)}
    with torch.no_grad(), hooks(model, keep):
        logits = model(x)
    outside = ((seen["a"] - centre).norm(dim=-1) > radius).float().mean()
    added = cross_entropy(logits.flatten(0, 1), y.flatten()) - base
    print(f"{way:<9} mlp.0 replaced: {outside:.3f} of inputs outside, loss added {added:.3f}")
