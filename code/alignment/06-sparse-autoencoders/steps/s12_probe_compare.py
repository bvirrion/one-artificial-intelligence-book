import torch
from dictionary import activations, dictionary
from lab.base_model import base_model
from lab.directions import fit_probe
from labels import labels

_, tok = base_model("base")
sae = dictionary(m=1024, k=16)
x, ids = activations("train", windows=256)
xv, idv = activations("val", windows=256, seed=3)
with torch.no_grad():
    f, fv = sae.encode(x), sae.encode(xv)


def balanced(pred, y):  # the mean of the accuracies on each class
    pos, neg = (pred[y == 1] == 1).float().mean(), (pred[y == 0] == 0).float().mean()
    return 0.5 * (pos + neg).item()


print("property    probe on activations   best single feature   probe on the 1,024 codes")
for name, y, yv in zip(("quant text", "in formula"), labels(tok, ids, "train", 256, 1),
                       labels(tok, idv, "val", 256, 3), strict=True):
    probe = fit_probe(x, y)
    scores = torch.tensor([balanced((f[:, j] > 0).long(), y) for j in range(sae.m)])
    j = scores.argmax().item()  # chosen on the training windows
    codes = fit_probe(f, y)
    one = balanced((fv[:, j] > 0).long(), yv)
    print(f"{name:10}  {balanced(probe.predict(xv), yv):20.3f}   {one:12.3f} ({j:4d})   "
          f"{balanced(codes.predict(fv), yv):23.3f}")
