"""Write the RL figure's data from s09's cached runs: at each price, the small sums' call rate sampled in the first and
the last tenth of training and greedy after it, the direct accuracy after it, and the price at which a call stops
paying, q - p, from the run at price 0 (exercise 6)."""
from pathlib import Path

from lab.sft import cached

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/post-training/26-agent-post-training"
PRICES = (0.0, 0.2, 0.4, 0.6, 0.8)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {c: cached("lab.tool_env:rl_trial", cost=c) for c in PRICES}
    rows = ["price;first;last;greedy;direct;sum_called"]
    for c, r in runs.items():
        rows.append(f"{c:.1f};{r['curve'][0]['small_called']:.4f};{r['curve'][-1]['small_called']:.4f};"
                    f"{r['after']['small']['called']:.4f};{r['direct_after']['small']:.4f};"
                    f"{r['after']['sum']['called']:.4f}")
    (OUT / "rl.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    zero = runs[0.0]
    threshold = zero["after"]["small"]["right"] - zero["direct_before"]["small"]
    (OUT / "rl_threshold.csv").write_text(f"x;y\n{threshold:.4f};0\n{threshold:.4f};1.05\n", encoding="utf8")


if __name__ == "__main__":
    main()
