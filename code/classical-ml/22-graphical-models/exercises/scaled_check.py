"""Exercise 7: the scaled log-likelihood against the log of the raw one, where the raw one does not underflow."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s08_scaled import forward, forward_scaled, sample  # noqa: E402


def main(T=300):
    x, _ = sample(T, seed=3)
    raw = forward(x)[-1].sum()
    alpha, c = forward_scaled(x)
    return float(f"{raw:.4e}"), round(float(np.log(raw)), 6), round(float(np.log(c).sum()), 6)


if __name__ == "__main__":
    print(main())
