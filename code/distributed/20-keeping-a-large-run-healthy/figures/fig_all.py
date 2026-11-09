"""Write the chart data: false alarms a week against the median delay to catch a climbing loss, for the one-window
and the two-window rule (s05, more levels; simulated); the BLOOM chronicles' incidents by kind (s12; record, coded
by us); and the rollback decision's boundaries against the hours since the last known good (s10's formula)."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from s02_threshold import rise  # noqa: E402
from s03_rules import loss_high  # noqa: E402
from s10_decide import DELAY, LOOK, R  # noqa: E402
from s12_logbook import EVENTS  # noqa: E402
from sim import STEP, clean, episodes, faulty  # noqa: E402


def roc():
    rules = {"one": lambda run, level: rise(run) > level, "two": loss_high}
    rng = np.random.default_rng(9)
    starts = [int(rng.integers(5_000, 50_000)) for _ in range(10)]
    cleans = [clean(seed) for seed in range(1, 6)]
    faults = [faulty(100 + i, "climb", at) for i, at in enumerate(starts)]
    rows = ["rule,level,false,delay"]
    for name, rule in rules.items():
        for level in np.arange(0.05, 0.1501, 0.0125):
            false = np.mean([len(episodes(rule(run, level))) for run in cleans])
            delays = []
            for run, at in zip(faults, starts, strict=True):
                fired = episodes(rule(run, level))
                delays.append((fired[fired >= at][0] - at) * STEP / 60)
            rows.append(f"{name},{level:.4f},{max(false, 0.1):.2f},{np.median(delays):.2f}")  # 0 drawn at 0.1
    return rows


def logbook():
    counts = Counter(kind for _, kind, _, _ in EVENTS)
    return ["kind,count"] + [f"{kind},{n}" for kind, n in counts.most_common()]


def decide():
    """Continue below `low`, roll back above `high`, stop and look between them (where low < high)."""
    rows = ["T,low,high"]
    for t in np.arange(0.0, 12.01, 0.25):
        rollback, stop_low, stop_high = (t + R) / (t + R + DELAY), LOOK / DELAY, 1 - LOOK / (t + R)
        rows.append(f"{t:.2f},{min(rollback, stop_low):.4f},{max(rollback, stop_high):.4f}")
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    roc_rows = roc()
    (OUT / "roc_one.csv").write_text("\n".join([roc_rows[0]] + [r for r in roc_rows if r.startswith("one")]) + "\n")
    (OUT / "roc_two.csv").write_text("\n".join([roc_rows[0]] + [r for r in roc_rows if r.startswith("two")]) + "\n")
    (OUT / "logbook.csv").write_text("\n".join(logbook()) + "\n")
    (OUT / "decide.csv").write_text("\n".join(decide()) + "\n")
