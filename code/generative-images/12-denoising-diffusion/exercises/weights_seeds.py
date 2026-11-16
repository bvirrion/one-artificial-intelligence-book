"""Weekend problem: the trained model sampled on five seeds, and true samples on five seeds;
the cluster counts and their chi-squared statistic against equal weights."""
import _path  # noqa: F401
import torch
from lab.toy2d import modes_covered
from s01_forward import RING
from s06_train import trained
from s07_sample import sample


def chi2(counts):
    c = torch.tensor(counts, dtype=torch.float64)
    return float(((c - c.mean()) ** 2 / c.mean()).sum())


model = trained()
for name in ("diffusion", "true"):
    for seed in range(1, 6):
        g = torch.Generator().manual_seed(seed)
        x = sample(model, 4000, g)[0] if name == "diffusion" else RING.sample(4000, g)
        c = modes_covered(x, RING)["counts"]
        print(f"{name:9s} seed {seed}: counts {' '.join(f'{n:3d}' for n in c)},"
              f" chi2 {chi2(c):5.1f}")
