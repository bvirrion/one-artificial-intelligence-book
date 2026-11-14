import torch
from lab.base_model import base_model
from lab.directions import control_labels, selectivity
from lab.gpt import GPT
from lab.probe import linear_probe
from probe_data import POSITIONS, SITES, balanced, doc_split, features, labels, windows

model, tok = base_model("base")
torch.manual_seed(0)
untrained = GPT(model.cfg).eval()
w = windows()
x, xu, test = features(model, w), features(untrained, w), doc_split(w)
tokens = w["ids"][:, POSITIONS].reshape(-1)
for prop in ("in formula", "next is a digit", "word start"):
    y = labels(w, prop)
    fake = control_labels(tokens, 2, seed=0)
    tr, te = balanced(y, ~test), balanced(y, test)  # as many of each class: chance is 0.5
    ftr, fte = balanced(fake, ~test), balanced(fake, test)
    print(f"{prop}: {int(y.sum())} of {len(y)} rows; balanced test set of {len(te)}")
    for site in SITES:
        a = linear_probe(x[site][tr], y[tr], x[site][te], y[te])
        au = linear_probe(xu[site][tr], y[tr], xu[site][te], y[te])
        c = linear_probe(x[site][ftr], fake[ftr], x[site][fte], fake[fte])
        print(f"  {site:<8} BASE {a:.3f}  untrained {au:.3f}  control {c:.3f}  "
              f"selectivity {selectivity(a, c):+.3f}")
