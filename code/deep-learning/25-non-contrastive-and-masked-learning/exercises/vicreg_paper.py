"""Exercise 4: VICReg with the invariance term as the paper's equation (5) writes it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s07_vicreg  # noqa: E402
from cached import cached  # noqa: E402
from s02_simsiam import DEFAULT  # noqa: E402
from s05_probe import probe  # noqa: E402
from s07_vicreg import covariance, variance  # noqa: E402
from s08_mae import textures  # noqa: E402


def per_image_sum(z1, z2):
    """lambda s + mu [v + v'] / 2 + nu [c + c'], with s summed over dimensions as in (5)."""
    s = (z1 - z2).pow(2).sum(1).mean()
    return 25 * s + 25 * (variance(z1) + variance(z2)) / 2 + covariance(z1) + covariance(z2)


def train():
    s07_vicreg.vicreg_loss = per_image_sum
    x, _ = textures(10_000, seed=0)
    nets, losses = s07_vicreg.vicreg(DEFAULT, x, lambda *_: None)
    return {"probe": probe(nets["encoder"]), "loss": sum(losses[-25:]) / 25}


if __name__ == "__main__":
    result = cached(__file__, train)
    print(f"invariance summed over the 64 dimensions: loss {result['loss']:.3f}, "
          f"probe {result['probe']:.3f}")
