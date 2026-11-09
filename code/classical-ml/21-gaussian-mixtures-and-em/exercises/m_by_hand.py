"""Exercise 2: one M step on four points with given responsibilities."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s04_loop import m_step  # noqa: E402


def main():
    x = np.array([0.0, 1.0, 3.0, 4.0])
    r = np.array([[1.0, 0.0], [0.8, 0.2], [0.2, 0.8], [0.0, 1.0]])
    p = m_step(x, r)
    return {k: [round(float(v), 4) for v in p[k]] for k in ("w", "mu", "sd")}


if __name__ == "__main__":
    print(main())
