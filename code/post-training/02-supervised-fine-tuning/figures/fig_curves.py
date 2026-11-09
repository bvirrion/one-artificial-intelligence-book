"""Write the chart data from the cached fine-tuning runs: score against examples, and the cost in text loss."""
import statistics
from pathlib import Path

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for start in ("small", "random"):
        rows = ["n,seen,plus,minus,new_words,new_wording"]
        for n in (30, 300, 3000):
            runs = [cached("lab.sft:sft_trial", start=start, n=n, seed=seed) for seed in (1, 2, 3)]
            lo, mid, hi = sorted(r["seen"]["score"] for r in runs)
            new = statistics.median(r["new_words"]["score"] for r in runs)
            wording = statistics.median(r["new_wording"]["score"] for r in runs)
            rows.append(f"{n},{mid:.3f},{hi - mid:.3f},{mid - lo:.3f},{new:.3f},{wording:.3f}")
        (OUT / f"data_size_{start}.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

    rows = ["label,after,score"]
    for label, change in [("lr 3e-4", {"lr": 3e-4}), ("lr 1e-3", {"lr": 1e-3}), ("lr 3e-3", {"lr": 3e-3}),
                          ("block 2 and head", {"freeze": 1}), ("head and final norm", {"freeze": 2})]:
        r = cached("lab.sft:sft_trial", start="small", n=3000, seed=1, corpus_loss=True, **change)
        rows.append(f"{label},{r['after']:.3f},{r['seen']['score']:.3f}")
    (OUT / "cost.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
