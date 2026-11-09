"""Chart data from the captured outputs: validation loss for each addition, two seeds, and gradient norms by block."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name
FIRST = [("one head", "s01_start"), ("+ residual", "s02_residual"), ("+ feed-forward", "s03_feed_forward"),
         ("+ its residual", "s04_ff_residual"), ("+ 2 heads", "s05_heads"), ("+ post-norm", "s08_post_norm"),
         ("pre-norm instead", "s09_pre_norm")]


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def read(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seed1 = {name: re.findall(r"step  3000 .*?val\s+([\d.]+)", read(step))[0] for name, step in FIRST}
    stacked = re.findall(r"step  3000 .*?val\s+([\d.]+)", read("s10_stack"))
    seed1["N = 2"], seed1["N = 4"] = stacked[1], stacked[2]
    seed2 = dict(re.findall(r"^(\S.*?)\s+\d+\s+([\d.]+)$", read("s14_second_seed"), re.M))
    write("ladder.csv", ["x", "row", "seed1", "seed2"], [(i, n, seed1[n], seed2[n]) for i, n in enumerate(seed1)])
    rows = {}
    for kind in ("pre-norm", "post-norm", "no residual"):
        rows[kind] = re.findall(r"^" + kind + r"\s+(.*)$", read("s13_grad_norms"), re.M)[0].split()
    write("grads.csv", ["block", "pre", "post", "none"], [(b + 1, *(rows[k][b] for k in rows)) for b in range(8)])


if __name__ == "__main__":
    main()
