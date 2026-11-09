"""Write the chart data: rule compliance against turn, with and without ghost attention, and the task score against
the number of fine-tuning examples, from the base model and after mid-training (median and range of 3 seeds)."""
import statistics
from pathlib import Path

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {data: [cached("lab.conversations:conversation_trial", data=data, seed=seed) for seed in (1, 2, 3)]
            for data in ("single", "ghost")}
    rows = ["turn,single,single_lo,single_hi,ghost,ghost_lo,ghost_hi,unstated"]
    for t in range(5):
        cells = [str(t + 1)]
        for data in ("single", "ghost"):
            values = [r["system"]["comply"][t] for r in runs[data]]
            cells += [f"{statistics.median(values):.3f}", f"{min(values):.3f}", f"{max(values):.3f}"]
        cells.append(f"{statistics.median(r['unstated']['comply'][t] for r in runs['ghost']):.3f}")
        rows.append(",".join(cells))
    (OUT / "turns.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

    starts = {"base": {"start": "base"}, "mid": {"start": "mid"}, "half": {"start": "mid", "task_share": 0.5}}
    mids = {k: [cached("lab.conversations:mid_trial", seed=seed, **spec) for seed in (1, 2, 3)]
            for k, spec in starts.items()}
    rows = ["examples," + ",".join(f"{k},{k}_lo,{k}_hi" for k in starts)]
    for n in ("30", "300", "3000"):
        cells = [n]
        for k in starts:
            values = [r[n]["score"] for r in mids[k]]
            cells += [f"{statistics.median(values):.3f}", f"{min(values):.3f}", f"{max(values):.3f}"]
        rows.append(",".join(cells))
    (OUT / "budget.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
