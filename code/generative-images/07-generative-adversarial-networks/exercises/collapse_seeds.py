"""Exercise 4: both setups of s06 over three seeds: modes covered every 1,500 steps."""
import _path  # noqa: F401
from s06_ring import SETUPS, run

for name, setup in SETUPS.items():
    for seed in (0, 1, 2):
        history = run(*setup, steps=6000, seed=seed)[1]
        print(f"{name:27s} seed {seed}: modes " + " ".join(str(len(m)) for _, m, _, _ in history)
              + f"; final D loss {history[-1][2]:.3f}")
