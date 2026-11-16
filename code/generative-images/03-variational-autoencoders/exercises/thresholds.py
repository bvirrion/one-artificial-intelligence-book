"""Exercise 6: active units at each beta for three thresholds on Var_x E[z | x]."""
import _path  # noqa: F401
import torch
from s01_ae_recall import fashion
from s05_train import trained
from s08_beta import BETAS

_, _, vx, _ = fashion()
print("beta  >0.001  >0.01  >0.1   variances of the units, sorted")
for beta in BETAS:
    model, _ = trained(beta)
    with torch.no_grad():
        var = model.encode(vx)[0].var(0).sort(descending=True).values
    counts = [int((var > t).sum()) for t in (0.001, 0.01, 0.1)]
    print(f"{beta:4}  {counts[0]:6d}  {counts[1]:5d}  {counts[2]:4d}  "
          + " ".join(f"{v:.3f}" for v in var[:10].tolist()))
