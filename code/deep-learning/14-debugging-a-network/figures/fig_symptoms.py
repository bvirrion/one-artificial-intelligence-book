"""Write the chapter's charts from the captured outputs: the loss curves of every run, the gradient norms of the
healthy and the detached network, and the grid of checks that flag each bug (the rules of exercises/triage.py)."""
import csv
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name
RUNS = {"healthy": "s04_batch", "no zero_grad": "s05_no_zero_grad", "shuffled apart": "s06_shuffled_apart",
        "softmax twice": "s07_softmax_twice", "plain list": "s09_plain_list", "no eval mode": "s10_eval_mode",
        "raw pixels": "s11_raw_pixels", "transposed": "s12_transposed", "detached": "s13_detached",
        "per batch": "s14_per_batch"}
CHECKS = ("first loss", "look", "gradients", "one batch", "train, test")


def text(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    curves = {name: [float(v) for v in re.search(r"loss by epoch ([\d. ]+)", text(step))[1].split()]
              for name, step in RUNS.items()}
    with (OUT / "curves.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["epoch", *(name.replace(" ", "_") for name in curves)])
        for epoch in range(10):
            out.writerow([epoch + 1, *(f"{curves[name][epoch]:.3f}" for name in curves)])
    with (OUT / "grads.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["layer", "healthy", "detached"])
        healthy, detached = (re.findall(r"rung 3  (\S+)\s+gradient norm ([\d.]+)", text(RUNS[n])) for n in
                             ("healthy", "detached"))
        for i, ((_, a), (_, b)) in enumerate(zip(healthy, detached, strict=True)):
            out.writerow([i, f"{float(a):.4f}", f"{float(b):.4f}"])
    rows = {}
    for line in text("s15_symptoms").splitlines()[2:]:
        rows[line[:15].strip()] = [float(v) for v in line[15:].split()]
    healthy = rows["healthy"]
    with (OUT / "grid.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["x", "y", "flag"])
        for y, (_name, (first, batch, low, layers, match, train, test, again)) in enumerate(rows.items()):
            flagged = (abs(first - math.log(10)) > 0.5, match < 32,
                       layers < healthy[3] or not 0.1 < low / healthy[2] < 10, batch > 0.01,
                       train > 1.1 * healthy[5] or test < healthy[6] - 0.02 or test != again)
            for x, flag in enumerate(flagged):
                out.writerow([x, y, int(flag)])


if __name__ == "__main__":
    main()
