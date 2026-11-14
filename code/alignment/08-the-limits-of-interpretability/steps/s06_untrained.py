import torch
from dicts import SITE, activations, dictionary, untrained_base
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.interp import collect
from lab.sae import sae_report

val = load_corpus("base").val
print("model       FVU   one token in all top 20   top-20 contexts on the commonest token")
for name, untrained in (("BASE", False), ("untrained", True)):
    model = untrained_base() if untrained else base_model("base")[0].eval()
    sae = dictionary(untrained=untrained)
    xv, _ = activations(untrained, "val", windows=256, seed=3)
    acts, ids = collect(model, val, SITE, 256, seed=1)
    codes, tokens = sae.encode(acts), ids.flatten()
    one, shares = 0, []
    for j in range(1024):
        top = codes[:, j].topk(20).indices
        if codes[top[-1], j] <= 0:  # fewer than twenty firings: skip
            continue
        top_tokens = tokens[top]
        common = top_tokens.mode().values
        shares.append((top_tokens == common).float().mean().item())
        one += int(shares[-1] == 1.0)
    print(f"{name:10} {sae_report(sae, xv)['fvu']:.3f}   {one:20d} of {len(shares)}"
          f"   {torch.tensor(shares).mean():.2f}")
