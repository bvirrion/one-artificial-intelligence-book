"""Write the chart data of ch. 23 from cached runs: each clause's rate against the number of examples (lowest, median
and highest of seeds 1-3), and the change in each clause's rate when one clause's data is removed (medians)."""
from pathlib import Path
from statistics import median

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)
CLAUSES = ("C1", "C2", "C3", "C4", "C5")


def runs(**kw):
    return [cached("lab.spec:spec_trial", seed=s, **kw) for s in SEEDS]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in (100, 300, 1000, 2000, 3000):
        rs = runs(**({} if n == 2000 else {"n": n}))
        cells = [str(n)]
        for c in CLAUSES:
            v = sorted(r["seen"][c][1] for r in rs)
            cells.append(f"{v[0]:.4f},{v[1]:.4f},{v[2]:.4f}")
        rows.append(",".join(cells))
    header = "n," + ",".join(f"{c}_lo,{c}_mid,{c}_hi" for c in CLAUSES)
    (OUT / "data_size.csv").write_text("\n".join([header, *rows]) + "\n", encoding="utf8")
    base = {c: median(r["seen"][c][1] for r in runs()) for c in CLAUSES}
    rows = []
    for i, drop in enumerate(("C2", "C3", "C4", "C5")):
        rs = runs(drop=drop)
        for j, c in enumerate(CLAUSES):
            rows.append(f"{j},{i},{median(r['seen'][c][1] for r in rs) - base[c]:.2f}")
    (OUT / "interactions.csv").write_text("x,y,delta\n" + "\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
