import torch
from lab.toy2d import modes_covered
from s01_forward import RING
from s06_train import trained
from s07_sample import sample

KEEP = (900, 700, 500, 300, 200, 100, 50, 20, 0)

if __name__ == "__main__":
    _, seen = sample(trained(), 4000, torch.Generator().manual_seed(1), keep=KEEP)
    for k in KEEP:
        x = seen[k]
        r = modes_covered(x, RING)
        print(f"after reaching step {k:3d}: mean radius {x.norm(dim=1).mean():.3f},"
              f" spread {x.var(0).mean():.3f}, on a cluster {r['quality']:.3f}")
