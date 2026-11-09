"""Exercise 5: KL(pi_theta || pi_theta+h) against h'Fh / 2, on s04's bandit at theta = (2, 0), scale 0.1."""
from pathlib import Path

import numpy as np

names = {}
text = (Path(__file__).resolve().parents[1] / "steps/s04_natural.py").read_text(encoding="utf8")
exec(text[:text.index("\nprint(")], names)
theta, scale = np.array([2.0, 0.0]), 0.1
_, f = names["gradient_and_fisher"](theta, scale)
p = names["policy"](theta, scale)
for size in (1.0, 0.1, 0.01):
    h = size * np.array([0.6, -0.8])
    q = names["policy"](theta + h, scale)
    print(f"|h| {size:5.2f}: KL {(p * np.log(p / q)).sum():.3e}, h'Fh/2 {h @ f @ h / 2:.3e}, "
          f"ratio {(p * np.log(p / q)).sum() / (h @ f @ h / 2):.4f}")
