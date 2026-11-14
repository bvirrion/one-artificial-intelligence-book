from lab.base_model import base_model
from lab.directions import control_labels, selectivity
from lab.probe import linear_probe
from probe_data import POSITIONS, SITES, doc_split, features, labels, windows

model, tok = base_model("base")
w = windows()
y, test = labels(w, "domain"), doc_split(w)
x = features(model, w)
tokens = w["ids"][:, POSITIONS].reshape(-1)  # the token at each row
fake = control_labels(tokens, n_classes=6, seed=0)  # one random domain per token type
print("site     domain   control   selectivity")
for site in SITES:
    a = linear_probe(x[site][~test], y[~test], x[site][test], y[test])
    c = linear_probe(x[site][~test], fake[~test], x[site][test], fake[test])
    print(f"{site:<8} {a:.3f}    {c:.3f}     {selectivity(a, c):+.3f}")
