import torch
from lab.base_model import base_model
from lab.gpt import GPT
from lab.probe import linear_probe
from probe_data import SITES, doc_split, features, labels, windows

model, tok = base_model("base")
torch.manual_seed(0)
untrained = GPT(model.cfg).eval()  # BASE's shape, nothing learned
w = windows()
y, test = labels(w, "domain"), doc_split(w)
x, xu = features(model, w), features(untrained, w)
print("site     BASE    untrained   (domain probe accuracy, document split)")
for site in SITES:
    a = linear_probe(x[site][~test], y[~test], x[site][test], y[test])
    au = linear_probe(xu[site][~test], y[~test], xu[site][test], y[test])
    print(f"{site:<8} {a:.3f}   {au:.3f}")
