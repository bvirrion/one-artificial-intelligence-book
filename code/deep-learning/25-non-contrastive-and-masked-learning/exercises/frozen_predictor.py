"""Exercise 8: SimSiam with its predictor frozen at its random start."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s02_simsiam  # noqa: E402
from cached import cached  # noqa: E402
from s01_detector import spread  # noqa: E402
from s08_mae import probe, textures  # noqa: E402

learned = s02_simsiam.predictor


def train():
    s02_simsiam.predictor = lambda seed=0: learned(seed).requires_grad_(False)
    x, fixed = textures(10_000, seed=0)[0], textures(500, seed=5)[0]
    nets, losses = s02_simsiam.simsiam(s02_simsiam.DEFAULT, x, lambda *_: None)
    f, g = nets["encoder"].eval(), nets["projector"].eval()
    with torch.no_grad():
        detector = spread(g(f(fixed)))
    return {"probe": probe(f), "spread": detector, "loss": sum(losses[-25:]) / 25}


if __name__ == "__main__":
    r = cached(__file__, train)
    print(f"predictor frozen: loss {r['loss']:.3f}, spread {r['spread']:.4f}, probe {r['probe']:.3f}")
