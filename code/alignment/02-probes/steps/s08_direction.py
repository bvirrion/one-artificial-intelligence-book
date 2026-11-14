import torch
from lab.base_model import base_model
from lab.directions import fit_probe
from probe_data import balanced, doc_split, features, labels, windows

model, tok = base_model("base")
w = windows()
sites = ["resid.1", "resid.2", "resid.3"]
x, y, test = features(model, w, sites), labels(w, "in formula"), doc_split(w)
train, held = balanced(y, ~test), balanced(y, test)
probes = {s: fit_probe(x[s][train], y[train]) for s in sites}  # keeps the fit, not a score
for s in sites:
    print(f"{s}: accuracy {probes[s].accuracy(x[s][held], y[held]):.3f}")
first, second = train[::2], train[1::2]  # two halves of the training rows
a = fit_probe(x["resid.2"][first], y[first]).direction
b = fit_probe(x["resid.2"][second], y[second]).direction
xs = x["resid.2"][train]
mean_diff = xs[y[train] == 1].mean(0) - xs[y[train] == 0].mean(0)
cos = torch.nn.functional.cosine_similarity
print(f"cosine, two halves of the data at resid.2: {cos(a, b, 0):.2f}")
d = {s: probes[s].direction for s in sites}
print(f"cosine, resid.1 and resid.2: {cos(d['resid.1'], d['resid.2'], 0):.2f}; "
      f"resid.2 and resid.3: {cos(d['resid.2'], d['resid.3'], 0):.2f}")
print(f"cosine, probe and difference of means at resid.2: "
      f"{cos(d['resid.2'], mean_diff, 0):.2f}")
