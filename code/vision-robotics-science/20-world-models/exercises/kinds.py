"""Exercise 5: what a probe reads from each model's latent, the stochastic one after each
round of refitting included, and how many directions the latents use."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import pendpix  # noqa: E402
from models import trained_world  # noqa: E402
from probing import latents, probe  # noqa: E402

train, test = pendpix.record(n=100, seed=2), pendpix.record(n=20, seed=1)
for kind, rounds in (("deterministic", 0), ("stochastic", 0), ("stochastic", 1),
                     ("stochastic", 2), ("latent", 0), ("variance", 0)):
    world = trained_world(kind, rounds=rounds)
    z = latents(world, test)
    s = np.linalg.svd(z - z.mean(0), compute_uv=False) ** 2
    used = int(np.searchsorted(np.cumsum(s) / s.sum(), 0.99) + 1)
    r2 = probe(world, train, test)
    print(f"{kind:13s} round {rounds}: probe R^2 cos {r2[0]:.2f} sin {r2[1]:.2f} "
          f"speed {r2[2]:.2f}; 99% of the variance in {used} of 16 directions")
