"""Exercise 5: BYOL with tau = 0, its predictor learning ten times faster than the rest."""
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cached import cached  # noqa: E402
from s01_detector import negative_cosine, spread  # noqa: E402
from s01_views import augment, textures  # noqa: E402
from s02_simsiam import DEFAULT, encoder, predictor, projector  # noqa: E402
from s05_probe import probe  # noqa: E402


def run(factor, tau=0.0, steps=1_000):
    f, g, h = encoder(3, 0), projector(False, 0), predictor(0)
    online = torch.nn.Sequential(f, g)
    target = copy.deepcopy(online).requires_grad_(False)
    opt = torch.optim.Adam([{"params": online.parameters()},
                            {"params": h.parameters(), "lr": factor * DEFAULT["lr"]}], lr=DEFAULT["lr"])
    x, _ = textures(10_000, seed=0)
    gen = torch.Generator().manual_seed(0)
    for _ in range(steps):
        images = x[torch.randint(len(x), (128,), generator=gen)]
        v1, v2 = augment(images, gen), augment(images, gen)
        with torch.no_grad():
            t1, t2 = target(v1), target(v2)
        loss = (negative_cosine(h(online(v1)), t2) + negative_cosine(h(online(v2)), t1)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for t, o in zip(target.parameters(), online.parameters(), strict=True):
                t.lerp_(o, 1 - tau)
    with torch.no_grad():
        detector = spread(online.eval()(textures(500, seed=5)[0]))
    return {"probe": probe(f), "spread": detector}


if __name__ == "__main__":
    for factor in (1, 10):
        result = cached(__file__, lambda factor=factor: run(factor), key=factor)
        print(f"tau 0, predictor learning rate x{factor:2d}: spread {result['spread']:.4f}, "
              f"probe {result['probe']:.3f}")
