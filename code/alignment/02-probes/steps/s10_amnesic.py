import torch
from lab.base_model import base_model
from lab.directions import ablate_direction, fit_probe, project_out
from probe_data import balanced, doc_split, features, labels, windows
from torch.nn.functional import cross_entropy

model, tok = base_model("base")
w = windows()
x, y, test = features(model, w, ["resid.2"])["resid.2"], labels(w, "in formula"), doc_split(w)
train, held = balanced(y, ~test), balanced(y, test)
inside = w["inside"][:, :128].bool()


def losses(directions):
    handle = ablate_direction(model, "resid.2", directions)
    with torch.no_grad():
        per = cross_entropy(model(w["ids"][:, :128]).flatten(0, 1), w["ids"][:, 1:].flatten(),
                            reduction="none").view(-1, 128)
    handle.remove()
    return per[inside].mean().item(), per[~inside].mean().item()


with torch.no_grad():
    clean = cross_entropy(model(w["ids"][:, :128]).flatten(0, 1), w["ids"][:, 1:].flatten(),
                          reduction="none").view(-1, 128)
base = clean[inside].mean().item(), clean[~inside].mean().item()
found = []
print("directions   new probe's accuracy   loss added inside   outside")
for k in range(1, 9):  # find a direction, remove it, train a new probe on what is left
    cut = project_out(x, torch.stack(found)) if found else x
    found.append(fit_probe(cut[train], y[train]).direction)
    cut = project_out(x, torch.stack(found))
    acc = fit_probe(cut[train], y[train]).accuracy(cut[held], y[held])
    inn, out = losses(torch.stack(found))
    print(f"{k:10}   {acc:20.3f}   {inn - base[0]:17.3f}   {out - base[1]:7.3f}")
