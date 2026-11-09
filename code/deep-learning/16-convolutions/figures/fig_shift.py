"""Write the shift-test chart's data from the captured outputs of s08 and s14."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def rows(step):
    """{name: [accuracy at shift 0..6]} from a step's table."""
    lines = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()[2:]
    return {line[:9].strip(): [float(v) for v in line[9:].split()[:7]] for line in lines}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plain, canvas = rows("s08_train_cnn"), rows("s14_invariant")
    columns = {"mlp": plain["MLP"], "cnn": plain["CNN"], "cnn36": canvas["CNN"], "averaged": canvas["averaged"]}
    with (OUT / "shift.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["shift", *columns])
        for dx in range(7):
            out.writerow([dx, *(f"{columns[name][dx]:.3f}" for name in columns)])


if __name__ == "__main__":
    main()
