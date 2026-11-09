"""Chart data: the spiked run against the clean one (s04), each domain's held-out loss (s07), and the health bands
of the smoothed loss, the gradient norm and the attention's update ratio over five seeds (s11).

It reads the captured outputs, so it reruns no training, and writes through lab.runlog.write_csv.
"""
from pathlib import Path

from lab.runlog import write_csv

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()


def series(step, prefix):
    """The numbers after the colon of the line that starts with prefix."""
    line = next(row for row in lines(step) if row.startswith(prefix))
    return [float(v) for v in line.split(":", 1)[1].split()]


if __name__ == "__main__":
    write_csv(OUT / "spike.csv", update=list(range(1192, 1492, 10)),
              raw=series("s04_smooth", "raw over clean"), ema99=series("s04_smooth", "EMA 0.99 over clean"),
              ema999=series("s04_smooth", "EMA 0.999 over clean"))
    table = [row.split() for row in lines("s07_domains")[1:]]
    updates = [int(v) for v in table[0][1:-3]]  # after the domain: the updates, then "fall after 1000"
    write_csv(OUT / "domains.csv", update=updates,
              **{row[0]: [float(v) for v in row[1:1 + len(updates)]] for row in table[1:7]})
    write_csv(OUT / "band.csv", update=list(range(50, 2001, 50)),
              low=series("s11_seeds", "smoothed loss, low"), median=series("s11_seeds", "median, every"),
              high=series("s11_seeds", "high, every"), raw=series("s11_seeds", "raw loss, seed 1"))
    at = series("s11_seeds", "at updates")
    write_csv(OUT / "norms.csv", update=at,
              **{f"{short}_{label}": series("s11_seeds", f"{name}, {label}:")
                 for short, name in (("norm", "norm, EMA 0.9"), ("ratio", "attention ratio / lr"))
                 for label in ("low", "median", "high")})
