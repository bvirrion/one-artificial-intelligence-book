import torch
from lab.base_model import base_model
from lab.probe import linear_probe
from probe_data import SITES, features, labels, windows

model, tok = base_model("base")
w = windows()
x, y = features(model, w), labels(w, "domain")
test = torch.rand(len(y), generator=torch.Generator().manual_seed(2)) < 1 / 3
train = ~test
majority = (y[test] == y[train].mode().values).float().mean()
print(f"{int(train.sum())} train rows, {int(test.sum())} test rows; "
      f"majority class {majority:.3f}")
for site in SITES:
    acc = linear_probe(x[site][train], y[train], x[site][test], y[test])
    print(f"{site:<8} domain probe accuracy {acc:.3f}")
