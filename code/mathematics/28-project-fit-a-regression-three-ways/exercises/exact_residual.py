"""Exercise 3: check NIST's residual SD for Filip from its own coefficients, in floats and exactly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from fractions import Fraction  # noqa: E402

import numpy as np  # noqa: E402
from s04_nist import DATA, load  # noqa: E402

certified, y, p = load("Filip")
x = np.vander(p[:, 0], 11, increasing=True)
residual = y - x @ certified
print(f"floats:  residual SD {np.sqrt(residual @ residual / 71):.15e}")

lines = (DATA / "Filip.dat").read_text().splitlines()
words = [line.split() for line in lines]
exact_b = [Fraction(w[1]) for w in words if w and w[0][0] == "B" and w[0][1:].isdigit()]
start = next(i for i, w in enumerate(words) if w[:2] == ["Data:", "y"]) + 1
rows = [[Fraction(v) for v in w] for w in words[start:] if w]
total = Fraction(0)
for yi, xi in rows:
    value = Fraction(0)
    for b in reversed(exact_b):                         # Horner, in exact rational arithmetic
        value = value * xi + b
    total += (yi - value) ** 2
print(f"exact:   residual SD {np.sqrt(float(total / 71)):.15e}")
print(f"NIST:    residual SD {0.334801051324544e-02:.15e}")
terms = np.abs(x * certified).max(axis=1)
print(f"largest single term |B_k x^k| over the data: {terms.max():.3e}; sum of terms, typical: {np.median(y):.3f}")
