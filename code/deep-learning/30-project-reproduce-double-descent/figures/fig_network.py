"""The network sweeps, read from the lab cache, as CSVs: cross-entropy and squared error
against parameters, the heat map of width against training length, and test error
against the number of training images at width 50."""
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s03_network import CHECKS, params, run  # noqa: E402
from s04_squared import WIDTHS  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name
CE_WIDTHS = (2, 4, 6, 8, 10, 15, 20, 30, 50, 100, 200, 400)
NS = (250, 500, 750, 1_000, 1_250, 1_500, 2_000, 3_000, 4_000)


def stats(runs, key):
    values = [r[key] for r in runs]
    return f"{statistics.mean(values):.4f},{statistics.stdev(values):.4f}"


def write(name, header, rows):
    (OUT / name).write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ("train_error", "train_loss", "test_error", "test_loss")
    header = "width,params," + ",".join(f"{k},{k}_sd" for k in keys)
    for name, kind, widths, seeds in (("ce.csv", "ce", CE_WIDTHS, 3), ("mse.csv", "mse", WIDTHS, 5)):
        rows = []
        for w in widths:
            runs = [run(w, kind=kind, seed=s)[6_000] for s in range(seeds)]
            rows.append(f"{w},{params(w)}," + ",".join(stats(runs, k) for k in keys))
        write(name, header, rows)
    cells = []
    for i, w in enumerate(WIDTHS):
        for j, step in enumerate(CHECKS):
            runs = [run(w, kind="mse", seed=s)[step] for s in range(5)]
            cells.append(f"{i},{j},{w},{step}," + stats(runs, "test_error") + "," + stats(runs, "train_error"))
    write("heat.csv", "i,j,width,step,test_error,test_error_sd,train_error,train_error_sd", cells)
    rows = []
    for n in NS:
        runs = [run(50, kind="mse", seed=s, n=n)[6_000] for s in range(3)]
        rows.append(f"{n}," + ",".join(stats(runs, k) for k in keys))
    write("samples.csv", "n," + ",".join(f"{k},{k}_sd" for k in keys), rows)
