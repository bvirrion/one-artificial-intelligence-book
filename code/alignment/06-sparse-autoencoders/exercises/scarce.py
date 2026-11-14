"""Exercise 7: the formula property of s12 with few labelled positions: a probe on the
activations, the best single feature and a probe on the codes, each fitted on n positions."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from dictionary import activations, dictionary  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.directions import fit_probe  # noqa: E402
from labels import labels  # noqa: E402

_, tok = base_model("base")
sae = dictionary(m=1024, k=16)
x, ids = activations("train", windows=256)
xv, idv = activations("val", windows=256, seed=3)
y, yv = labels(tok, ids, "train", 256, 1)[1], labels(tok, idv, "val", 256, 3)[1]
with torch.no_grad():
    f, fv = sae.encode(x), sae.encode(xv)


def balanced(pred, y):
    pos, neg = (pred[y == 1] == 1).float().mean(), (pred[y == 0] == 0).float().mean()
    return 0.5 * (pos + neg).item()


print("    n   probe on activations   best single feature   probe on codes")
for n in (50, 200, 1000, 5000, 32768):
    pick = torch.randperm(len(y), generator=torch.Generator().manual_seed(n))[:n]
    xs, fs, ys = x[pick], f[pick], y[pick]
    scores = torch.tensor([balanced((fs[:, j] > 0).long(), ys) for j in range(sae.m)])
    j = scores.argmax().item()
    print(f"{n:5d}   {balanced(fit_probe(xs, ys).predict(xv), yv):20.3f}   "
          f"{balanced((fv[:, j] > 0).long(), yv):19.3f}   "
          f"{balanced(fit_probe(fs, ys).predict(fv), yv):14.3f}")
