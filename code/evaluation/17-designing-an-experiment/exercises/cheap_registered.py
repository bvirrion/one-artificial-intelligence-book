"""Exercise 8: the registered plan run at s07's cheap length, 10 epochs, on the same seeds
100-119; its verdict and cost against the full plan's."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import paired_diff  # noqa: E402
from recipe import NEW, cost, runs  # noqa: E402

plan = json.loads((Path(__file__).resolve().parents[1] / "steps/plan.json").read_text())
seeds = range(*plan["seeds"])
for epochs in (10, 40):
    cfg = {**NEW, "epochs": epochs}
    iv = paired_diff(runs(cfg, seeds), runs({**cfg, "warmup": 0}, seeds)).interval
    verdict = "refuted" if iv.high < plan["floor"] else "not refuted"
    print(f"{epochs:>2} epochs: {100 * iv.estimate:+.2f} "
          f"[{100 * iv.low:+.2f}, {100 * iv.high:+.2f}] points, "
          f"{verdict}; {2 * len(seeds) * cost(cfg)} steps")
