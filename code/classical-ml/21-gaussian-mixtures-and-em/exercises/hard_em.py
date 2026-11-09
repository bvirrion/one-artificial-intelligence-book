"""Exercise 4: hard EM, which gives each point wholly to its most likely component, against soft EM."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s04_loop import (  # noqa: E402
    e_step,  # noqa: E402
    em,
    loglik,
    m_step,
    sample,
)


def hard(x, params, iters=200):
    for _ in range(iters):
        r = e_step(x, **params)
        hard_r = np.eye(2)[r.argmax(1)]
        new = m_step(x, hard_r)
        if all(np.allclose(new[k], params[k]) for k in new):
            break
        params = new
    return params


def main():
    x, _ = sample()
    start = {"w": np.array([0.5, 0.5]), "mu": np.array([0.0, 1.0]), "sd": np.array([1.0, 1.0])}
    soft, _ = em(x, start)
    h = hard(x, start)
    rounded = [{k: [round(float(v), 3) for v in p[k]] for k in p} for p in (soft, h)]
    return rounded[0], rounded[1], round(loglik(x, **soft), 2), round(loglik(x, **h), 2)


if __name__ == "__main__":
    print(main())
