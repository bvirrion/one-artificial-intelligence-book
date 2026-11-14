"""Exercise 4: s01's band test on three dictionaries: chapter 6's, the same trained from a
second seed, and the same trained on an untrained model of BASE's shape."""
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from dicts import SITE, dictionary, untrained_base  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.interp import collect  # noqa: E402


def bands(model, sae, val):
    acts, ids = collect(model, val, SITE, 256, seed=1)
    tokens, codes = ids.flatten(), sae.encode(acts)
    g = torch.Generator().manual_seed(2)
    share = {"top": [], "middle": [], "low": [], "random": []}
    for j in torch.randperm(1024, generator=g).tolist():
        f = codes[:, j]
        on = (f > 0).nonzero().flatten()
        if len(on) < 80:
            continue
        order = on[f[on].argsort(descending=True)]
        label = Counter(tokens[order[:20]].tolist()).most_common(1)[0][0]
        mid = len(order) // 2
        rows = {"top": order[:20], "middle": order[mid - 10 : mid + 10], "low": order[-20:],
                "random": order[torch.randperm(len(order), generator=g)[:20]]}
        for band, r in rows.items():
            share[band].append((tokens[r] == label).float().mean().item())
        if len(share["top"]) == 50:
            break
    return {b: torch.tensor(s) for b, s in share.items()}


val = load_corpus("base").val
trained = base_model("base")[0].eval()
print("dictionary            top   middle    low   random   (mean share of 20 contexts fitting)")
for name, model, sae in (("chapter 6's", trained, dictionary()),
                         ("second seed", trained, dictionary(seed=2)),
                         ("untrained model", untrained_base(), dictionary(untrained=True))):
    s = bands(model, sae, val)
    full = s["top"] == 1.0
    print(f"{name:<18}" + "".join(f"{s[b].mean():8.2f}" for b in s)
          + f"   all-top labels failing at random: {int((s['random'][full] < 0.5).sum())}"
          f" of {int(full.sum())}")
