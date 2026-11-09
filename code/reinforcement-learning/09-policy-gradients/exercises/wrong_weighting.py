"""Exercise 8: s03's theorem with the visits counted without discounting: no longer the gradient."""
from pathlib import Path

import numpy as np

names = {}
step = Path(__file__).resolve().parents[1] / "steps/s03_theorem.py"
exec(step.read_text(encoding="utf8").split("\n\ntheta = np.random")[0], names)
theta = np.random.default_rng(0).normal(size=(3, 2))
pi, p_pi, v, q = names["solve"](theta)
for label, weight in (("discounted visits", names["GAMMA"]), ("undiscounted visits", 1.0)):
    d = np.linalg.inv(np.eye(3) - weight * p_pi)[0]
    grad = d[:, None] * pi * (q - v[:, None])
    print(f"{label:20s} d = {d.round(4)}, largest error {np.abs(grad - names['finite_differences'](theta)).max():.4f}")
