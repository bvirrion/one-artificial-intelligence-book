"""Exercise 1: one Lloyd iteration on five points of a line, by hand."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_lloyd import assign, lloyd  # noqa: E402


def main():
    X = np.array([[0.0], [1.0], [2.0], [6.0], [10.0]])
    start = np.array([[0.0], [3.0]])
    labels, before = assign(X, start)
    centres, final_labels, history = lloyd(X, start)
    return labels.tolist(), before, centres.ravel().tolist(), history


if __name__ == "__main__":
    print(main())
