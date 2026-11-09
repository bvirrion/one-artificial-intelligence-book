"""The loss along the straight line from start to end, and contours of a 2-D slice around
the end, filter-normalised, as CSVs."""
import sys
from pathlib import Path

import contourpy
import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_path import f, flat, mlp, test_x, test_y, train  # noqa: E402
from s02_slice import direction, grid  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name
LEVELS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    model = mlp()
    start = flat(model)
    end = train(model)
    rows = []
    for alpha in torch.linspace(-0.5, 1.5, 41).tolist():
        theta = (1 - alpha) * start + alpha * end
        rows.append(f"{alpha:.3f},{f(model, theta):.5f},{f(model, theta, test_x, test_y):.5f}")
    (OUT / "path.csv").write_text("alpha,train,test\n" + "\n".join(rows) + "\n", encoding="utf8")
    steps, losses = grid(model, end, direction(model, end, 1), direction(model, end, 2), size=41)
    a, b = np.meshgrid(steps, steps, indexing="ij")
    lines = []
    for level in LEVELS:
        for line in contourpy.contour_generator(b, a, np.array(losses)).lines(level):
            lines += [f"{u:.4f},{v:.4f},{level}" for u, v in line] + ["nan,nan,nan"]
    (OUT / "slice.csv").write_text("b,a,level\n" + "\n".join(lines) + "\n", encoding="utf8")
