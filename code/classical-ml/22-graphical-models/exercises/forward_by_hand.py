"""Exercise 3: the forward table for the rolls 6, 6, 1, by hand and by the code."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s07_forward import START, A, B, forward  # noqa: E402


def main():
    x = np.array([5, 5, 0])
    a1 = START * B[:, 5]
    a2 = np.array([a1 @ A[:, 0], a1 @ A[:, 1]]) * B[:, 5]
    a3 = np.array([a2 @ A[:, 0], a2 @ A[:, 1]]) * B[:, 0]
    code = forward(x)
    rows = [np.round(r, 6).tolist() for r in (a1, a2, a3)]
    return rows, round(float(a3.sum()), 6), bool(np.allclose(code, [a1, a2, a3])), round(float(a3[1] / a3.sum()), 4)


if __name__ == "__main__":
    print(main())
