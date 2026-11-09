"""Write the loss-curve and gradient charts' data from the captured outputs of s03, s07 and s08."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def lines(step):
    """The captured output of a step, without its command line."""
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()[1:]


def curves(step, name):
    """{name + depth: [15 means of 100 steps]} from a training step's report."""
    out, depth = {}, None
    for line in lines(step):
        if "layers" in line:
            depth = line.split()[1]
        elif "mean loss by 100 steps" in line:
            out[f"{name}{depth}"] = [float(v) for v in line.split()[5:]]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    columns = {**curves("s03_plain", "plain"), **curves("s07_residual", "residual")}
    with (OUT / "curves.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["step", *columns])
        for j in range(15):
            out.writerow([100 * (j + 1), *(f"{columns[name][j]:.2f}" for name in columns)])
    grads = {"_".join(line.split()[:2]): line.split()[2:] for line in lines("s08_gradients")}
    with (OUT / "grads.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["block", *grads])
        for b in range(9):
            out.writerow([b + 1, *(grads[name][b] for name in grads)])


if __name__ == "__main__":
    main()
