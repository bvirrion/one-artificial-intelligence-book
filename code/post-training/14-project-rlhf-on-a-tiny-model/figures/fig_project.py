"""Write the chart data of ch. 14 from the project's cached stages: the dashboard of seed 2 with the first batcher
and with the broken one (reward, KL and held-out gold every 25 steps, and the reward model's loss in windows of 100
steps), and the acceptance gold of each method and seed with the half-width of its 95 % interval."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name

from s05_dashboard import pipeline, policy_from  # noqa: E402
from s06_fault import fast_batches as broken  # noqa: E402
from s10_fix import fast_batches as fixed  # noqa: E402
from s11_dpo import dpo  # noqa: E402
from s12_table import gold  # noqa: E402


def write(name, header, rows):
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    good, bad = pipeline(2), pipeline(2, broken)
    rows = []
    for g, b in zip(good["loop"]["curve"][1:], bad["loop"]["curve"][1:], strict=True):
        rows.append(f"{g['step']},{g['score']:.4f},{g['kl']:.4f},{g['held_gold']:.4f},"
                    f"{b['score']:.4f},{b['kl']:.4f},{b['held_gold']:.4f}")
    write("dashboard.csv", "step,reward,kl,gold,reward_bad,kl_bad,gold_bad", rows)
    lg, lb = good["rm"]["losses"], bad["rm"]["losses"]
    rows = [f"{i + 100},{sum(lg[i:i + 100]) / 100:.4f},{sum(lb[i:i + 100]) / 100:.4f}"
            for i in range(0, len(lg), 100)]
    write("rm_loss.csv", "step,loss,loss_bad", rows)
    rows = []
    for seed in (1, 2, 3):
        b, f, (run, made) = pipeline(seed, broken), pipeline(seed, fixed), dpo(seed)
        models = (run["sft"], b["loop"]["weights"], f["loop"]["weights"], made["weights"])
        for method, weights in enumerate(models):
            g, half = gold(policy_from(weights))
            rows.append(f"{method},{seed},{g:.4f},{half:.4f}")
    write("final.csv", "method,seed,gold,half", rows)


if __name__ == "__main__":
    main()
