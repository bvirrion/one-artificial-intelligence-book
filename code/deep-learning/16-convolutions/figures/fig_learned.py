"""Write the first-layer filters of the CNN trained in s08, and the gradient map of s12's receptive field."""
import csv
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def run(step, until):
    """Execute a step's source up to the marker, and return its names."""
    source = (HERE / "steps" / f"{step}.py").read_text(encoding="utf8")
    namespace = {"__name__": step}
    exec(compile(source[:source.index(until)], step, "exec"), namespace)  # noqa: S102
    return namespace


def filters():
    """16 filters of 3x3, each scaled to a largest magnitude of 1, laid out 8 by 2 with a blank between."""
    s08 = run("s08_train_cnn", '\nprint("shift by')
    weights = s08["train"](lambda: s08["small_cnn"](1, 10))[0].weight.detach()[:, 0]
    weights = weights / weights.abs().amax(dim=(1, 2), keepdim=True)
    with (OUT / "filters.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["x", "y", "w"])
        for y in range(7):
            for x in range(31):
                k, row, col = (y // 4) * 8 + x // 4, y % 4, x % 4
                blank = row == 3 or col == 3
                out.writerow([x, y, "nan" if blank else f"{weights[k, row, col].item():.3f}"])


def field():
    """Mean |gradient| of output pixel (3, 3) over 100 random inputs, scaled to a largest value of 1."""
    s12 = run("s12_receptive_field", "\narea = ")
    reach = s12["reach"] / s12["reach"].max()
    with (OUT / "field.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["x", "y", "g"])
        for y in range(28):
            for x in range(28):
                out.writerow([x, y, f"{reach[y, x].item():.4f}"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    filters()
    field()


if __name__ == "__main__":
    main()
