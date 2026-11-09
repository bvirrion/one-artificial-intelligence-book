"""Write the deterministic chart data of ch. 20: the score of RL on sums against the age of the
sampling policy (stale.csv: one row per scoring point, median and range of three seeds for each
staleness)."""
from pathlib import Path

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
STALENESS = (0, 2, 8, 32)


def stale():
    runs = {s: [cached("lab.rl_infra:stale_trial", staleness=s, seed=seed)["points"]
                for seed in (1, 2, 3)] for s in STALENESS}
    rows = []
    for i, point in enumerate(runs[0][0]):
        cells = [str(point["update"])]
        for s in STALENESS:
            low, mid, high = sorted(r[i]["score"] for r in runs[s])
            cells += [f"{mid:.4f}", f"{low:.4f}", f"{high:.4f}"]
        rows.append(",".join(cells))
    header = "update," + ",".join(f"m{s},lo{s},hi{s}" for s in STALENESS)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stale.csv").write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


if __name__ == "__main__":
    stale()
