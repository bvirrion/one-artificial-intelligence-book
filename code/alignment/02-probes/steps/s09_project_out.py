import torch
from lab.base_model import base_model
from lab.directions import ablate_direction, fit_probe, project_out
from probe_data import balanced, doc_split, features, labels, windows
from torch.nn.functional import cross_entropy

model, tok = base_model("base")
w = windows()
x, y, test = features(model, w, ["resid.2"])["resid.2"], labels(w, "in formula"), doc_split(w)
train, held = balanced(y, ~test), balanced(y, test)
direction = fit_probe(x[train], y[train]).direction


def losses(directions=None):
    """Mean loss on tokens inside and outside formulas, with directions projected out."""
    handle = None if directions is None else ablate_direction(model, "resid.2", directions)
    with torch.no_grad():
        per = cross_entropy(model(w["ids"][:, :128]).flatten(0, 1), w["ids"][:, 1:].flatten(),
                            reduction="none").view(-1, 128)
    if handle:
        handle.remove()
    inside = w["inside"][:, :128].bool()
    return per[inside].mean().item(), per[~inside].mean().item()


clean, gone = losses(), losses(direction)
print(f"loss inside formulas {clean[0]:.3f} -> {gone[0]:.3f}, "
      f"outside {clean[1]:.3f} -> {gone[1]:.3f}")
cut = project_out(x, direction)  # the same projection, on the stored activations
old = fit_probe(x[train], y[train])
print(f"the old probe on projected activations: {old.accuracy(cut[held], y[held]):.3f}")
print(f"a new probe trained on them:            "
      f"{fit_probe(cut[train], y[train]).accuracy(cut[held], y[held]):.3f}")
