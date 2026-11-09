"""Write the chart data of ch. 12 from cached runs: for each labelling, the share of labels right (median of seeds
1-3) and the reward model's held-out accuracy and best-of-8 gold (lowest, median and highest of seeds 1-3), in the
pocket world and in ch. 11's principles world."""
from pathlib import Path
from statistics import median

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)
NAMES = {"pocket": ("truth", "single", "majority", "ds", "misread", "noise30", "bias10"),
         "principles": ("truth", "noise30", "bias10")}


def three(values) -> str:
    v = sorted(values)
    return f"{v[0]:.4f},{v[1]:.4f},{v[2]:.4f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for world, names in NAMES.items():
        kw = {} if world == "pocket" else {"world": world}
        rows = ["name,right,rm_lo,rm_mid,rm_hi,bo8_lo,bo8_mid,bo8_hi"]
        for name in names:
            rs = [cached("lab.raters:rm_trial", name=name, seed=s, **kw) for s in SEEDS]
            rows.append(f"{name},{median(r['label_accuracy'] for r in rs):.4f},{three(r['rm_held'] for r in rs)},"
                        f"{three(r['best_of_8'] for r in rs)}")
        (OUT / f"{world}.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
