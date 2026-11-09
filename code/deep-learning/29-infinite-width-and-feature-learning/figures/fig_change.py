"""The relative change of the kernel against width, every seed, for the two data sets of
s05; and the real and linearised networks on the circle at two widths, as CSVs."""
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_kernel import init, net  # noqa: E402
from s05_change import SEEDS, WIDTHS, table, train  # noqa: E402
from s09_linear import grid, linearised, x, y  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    circle, digits = table("circle"), table("digits")
    head = ",".join(f"{n}{s}" for n in ("circle", "digits") for s in SEEDS)
    rows = [f"{w}," + ",".join(f"{v:.6f}" for v in (*c, *d)) + f",{sum(c) / 3:.6f},{sum(d) / 3:.6f}"
            for w, c, d in zip(WIDTHS, circle, digits, strict=True)]
    (OUT / "change.csv").write_text(f"width,{head},circle,digits\n" + "\n".join(rows) + "\n",
                                    encoding="utf8")
    columns = {"t": torch.linspace(0, 2 * math.pi, len(grid) + 1)[:-1],
               "target": torch.sin(2 * torch.linspace(0, 2 * math.pi, len(grid) + 1)[:-1])}
    for width in (64, 4_096):
        p = init(width)
        columns[f"real{width}"], columns[f"lin{width}"] = net(train(p, x, y), grid), linearised(p)
    lines = [",".join(f"{columns[k][i]:.5f}" for k in columns) for i in range(len(grid))]
    (OUT / "linear.csv").write_text(",".join(columns) + "\n" + "\n".join(lines) + "\n", encoding="utf8")
