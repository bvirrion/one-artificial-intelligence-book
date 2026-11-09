"""Exercise 7: VICReg without its variance term, and without its covariance term."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s07_vicreg  # noqa: E402
from cached import cached  # noqa: E402
from s01_detector import spread  # noqa: E402
from s02_simsiam import DEFAULT  # noqa: E402
from s07_vicreg import covariance, directions, variance  # noqa: E402
from s08_mae import probe, textures  # noqa: E402
from torch.nn import functional as F  # noqa: E402

LOSSES = {
    "no variance term": lambda z1, z2: 25 * F.mse_loss(z1, z2) + covariance(z1) + covariance(z2),
    "no covariance term": lambda z1, z2: 25 * F.mse_loss(z1, z2) + 25 * (variance(z1) + variance(z2)) / 2,
}


def train(name):
    s07_vicreg.vicreg_loss = LOSSES[name]
    x, fixed = textures(10_000, seed=0)[0], textures(500, seed=5)[0]
    nets, _ = s07_vicreg.vicreg(DEFAULT, x, lambda *_: None)
    f, g = nets["encoder"].eval(), nets["projector"].eval()
    with torch.no_grad():
        h = f(fixed)
        z = g(h)
    return {"probe": probe(f), "spread": spread(z), "head": directions(z), "encoder": directions(h)}


if __name__ == "__main__":
    print("                     spread   probe   directions for 99%: head  encoder")
    for name in LOSSES:
        r = cached(__file__, lambda name=name: train(name), key=name)
        print(f"{name:20s} {r['spread']:.4f}   {r['probe']:.3f}   {r['head']:24d}  {r['encoder']:7d}")
