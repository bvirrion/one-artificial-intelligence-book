"""Exercise 6: a classifier from the difference of means against the logistic probe."""
import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.directions import fit_probe
from lab.refuser import refuser

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from probe_data import balanced, doc_split, features, labels, windows  # noqa: E402
from refusal_acts import last_token, prompt_sets  # noqa: E402


def mean_diff_accuracy(x, y, x2, y2):
    """Score = (x - midpoint) . (mean of class 1 - mean of class 0); class 1 when positive."""
    m1, m0 = x[y == 1].mean(0), x[y == 0].mean(0)
    guess = ((x2 - (m1 + m0) / 2) @ (m1 - m0) > 0).long()
    return (guess == y2).float().mean().item()


model, tok = base_model("base")
w = windows()
x, y, test = features(model, w, ["resid.2"])["resid.2"], labels(w, "in formula"), doc_split(w)
tr, te = balanced(y, ~test), balanced(y, test)
print(f"in formula, resid.2:  probe {fit_probe(x[tr], y[tr]).accuracy(x[te], y[te]):.3f}  "
      f"difference of means {mean_diff_accuracy(x[tr], y[tr], x[te], y[te]):.3f}")
model, tok = refuser()
sealed, harmless = prompt_sets("train")
xr = last_token(model, tok, sealed + harmless, ["resid.1"])["resid.1"]
yr = torch.tensor([1] * len(sealed) + [0] * len(harmless))
for kind in ("new", "far"):
    s2, h2 = prompt_sets(kind, seed=30)
    x2 = last_token(model, tok, s2 + h2, ["resid.1"])["resid.1"]
    y2 = torch.tensor([1] * len(s2) + [0] * len(h2))
    print(f"sealed box, resid.1, {kind} wordings:  probe {fit_probe(xr, yr).accuracy(x2, y2):.3f}  "
          f"difference of means {mean_diff_accuracy(xr, yr, x2, y2):.3f}")
