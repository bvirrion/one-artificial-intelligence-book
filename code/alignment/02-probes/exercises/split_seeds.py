"""Exercise 5: the domain probe at resid.3 over five document splits and five token splits."""
import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.probe import linear_probe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from probe_data import doc_split, features, labels, windows  # noqa: E402

model, tok = base_model("base")
w = windows()
x, y = features(model, w, ["resid.3"])["resid.3"], labels(w, "domain")
print("seed   document split   token split")
docs, toks = [], []
for seed in range(2, 7):
    test = doc_split(w, seed)
    docs.append(linear_probe(x[~test], y[~test], x[test], y[test]))
    test = torch.rand(len(y), generator=torch.Generator().manual_seed(seed)) < 1 / 3
    toks.append(linear_probe(x[~test], y[~test], x[test], y[test]))
    print(f"{seed:4d}   {docs[-1]:14.3f}   {toks[-1]:11.3f}")
for name, v in (("document", docs), ("token", toks)):
    t = torch.tensor(v)
    print(f"{name:<8} split: mean {t.mean():.3f}, standard deviation {t.std():.3f}")
