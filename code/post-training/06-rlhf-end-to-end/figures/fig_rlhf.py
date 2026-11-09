"""Write the chart data: reward, gold utility, task score and held-out gold against policy steps, for the three seeds
of the pocket pipeline (cached runs of lab.pocket.pocket_rlhf)."""
from pathlib import Path

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)
KEYS = ("reward", "gold", "task", "held_gold")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    curves = [cached("lab.pocket:pocket_rlhf", seed=s)["curve"] for s in SEEDS]
    header = "step," + ",".join(f"{k}{s}" for s in SEEDS for k in KEYS)
    rows = [f"{rows[0]['step']}," + ",".join(f"{r[k]:.4f}" for r in rows for k in KEYS)
            for rows in zip(*curves, strict=True)]
    (OUT / "curves.csv").write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
