"""Write the chart data of ch. 13 from cached runs: the suite score by generation with 0, 10 and 50 % of real tasks
and with the rule filter (lowest, median and highest of seeds 1-3); the checker's and the label-free signals by
generation, each as a ratio to generation 0 (medians of seeds 1-3)."""
from pathlib import Path
from statistics import median

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)


def write(name, header, rows):
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    conditions = {"r0": {}, "rule": {"keep": "rule"}, "r10": {"real": 0.1}, "r50": {"real": 0.5}}
    runs = {name: [cached("lab.sft:synthetic_trial", seed=s, **kw)["generations"] for s in SEEDS]
            for name, kw in conditions.items()}
    rows = []
    for g in range(6):
        cells = [str(g)]
        for name in conditions:
            v = sorted(r[g]["score"] for r in runs[name])
            cells.append(f"{v[0]:.4f},{v[1]:.4f},{v[2]:.4f}")
        rows.append(",".join(cells))
    write("mix.csv", "gen," + ",".join(f"{c}_lo,{c}_mid,{c}_hi" for c in conditions), rows)
    keys = ("right", "duplicates", "first_entropy", "char_tv")
    base = runs["r0"]
    first = {k: median(r[0]["data"][k] for r in base) for k in keys}
    score0 = median(r[0]["score"] for r in base)
    rows = []
    for g in range(5):
        cells = [str(g), f"{median(r[g]['score'] for r in base) / score0:.4f}"]
        cells += [f"{median(r[g]['data'][k] for r in base) / first[k]:.4f}" for k in keys]
        rows.append(",".join(cells))
    write("signals.csv", "gen,score,right,duplicates,first_entropy,char_tv", rows)


if __name__ == "__main__":
    main()
