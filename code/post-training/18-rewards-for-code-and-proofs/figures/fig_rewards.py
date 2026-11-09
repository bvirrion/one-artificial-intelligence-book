"""Write the chart data of ch. 18 from the cached runs: the reward's pass rate and the hidden pass rate against
updates for 1, 2, 3 and 5 tests; the share of programs of each kind against updates under the fixed harness and
the first harness; and the admit share after RL against the admit's charge, from a weak and a stronger start
(median and range of three seeds)."""
from pathlib import Path

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)
TESTS = {1: [2], 2: [2, -3], 3: [2, -3, 5], 5: [2, -3, 5, -8, 7]}
CHARGES = (0.0, 0.2, 0.5, 0.8, 1.0)


def write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def trio(values):
    low, mid, high = sorted(values)
    return [f"{mid:.4f}", f"{low:.4f}", f"{high:.4f}"]


def hidden():
    runs = {n: [cached("lab.tinycode:code_trial", visible=t, seed=s)["points"] for s in SEEDS]
            for n, t in TESTS.items()}
    rows = []
    for i in range(21):
        cells = [str(runs[1][0][i]["update"])]
        for n in TESTS:
            cells.append(f"{sorted(r[i]['visible'] for r in runs[n])[1]:.4f}")
            cells.append(f"{sorted(r[i]['hidden'] for r in runs[n])[1]:.4f}")
        rows.append(",".join(cells))
    write("hidden.csv", "update," + ",".join(f"reward{n},hidden{n}" for n in TESTS), rows)


def kinds():
    rows = []
    fixed = [cached("lab.tinycode:code_trial", visible=TESTS[5], seed=s)["rows"] for s in SEEDS]
    first = [cached("lab.tinycode:code_trial", visible=TESTS[5], harness="v1", seed=s)["rows"] for s in SEEDS]
    for end in range(10, 201, 10):  # means over windows of ten updates
        cells = [str(end)]
        for runs in (fixed, first):
            for k in ("correct", "partial", "hardcode", "stops"):
                cells.append(f"{sorted(sum(w[k] for w in r[end - 10:end]) / 10 for r in runs)[1]:.4f}")
        rows.append(",".join(cells))
    keys = ("correct", "partial", "hardcode", "stops")
    write("kinds.csv", "update," + ",".join(f"{h}_{k}" for h in ("fixed", "v1") for k in keys), rows)


def admit():
    rows = []
    for c in CHARGES:
        cells = [f"{c:.1f}"]
        for sft in (300, 1500):
            runs = [cached("lab.tinycode:proof_trial", swaps=[1, 2, 3], sft=sft, charge=c, seed=s) for s in SEEDS]
            cells += trio(r["points"][-1]["admit"] for r in runs)
        rows.append(",".join(cells))
    write("admit.csv", "charge,weak,weak_lo,weak_hi,strong,strong_lo,strong_hi", rows)


if __name__ == "__main__":
    hidden()
    kinds()
    admit()
