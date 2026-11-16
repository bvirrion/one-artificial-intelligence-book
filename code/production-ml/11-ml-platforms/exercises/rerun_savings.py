"""Exercise 7: a year of the three risk models of step s06 on a cached platform, with
cheap stand-in steps and each step's real cost set by hand (minutes of a worker): every
week new data and a retraining of the three models, and 60 experiments on order_risk
(30 on the trees, 30 on the cost of a blocked good order)."""
import tempfile

import numpy as np
from pipekit import Cache, Step, run

MINUTES = {"world": 5, "features": 30, "labels": 1, "split": 1, "train": 20,
           "threshold": 2, "evaluate": 2, "register": 1}


def world(week):
    rng = np.random.default_rng(week)
    return rng.integers(0, 1_000, 400), rng.integers(0, 50, 400)


def build(orders, log):
    return np.column_stack([orders, log])


def labels(orders, kinds):
    return np.isin(orders % 5, kinds)


def split(orders):
    i = np.arange(len(orders))
    return i < 300, i >= 300


def train(matrix, y, rows, trees):
    return float(matrix[rows].sum() + 3 * y[rows].sum()) * trees


def threshold(model, rows, blocked_good):
    return round(model % 1 + blocked_good / 100, 3)


def evaluate(model, t):
    return {"score": round(model * t, 3)}


def register(model, t, report):
    return {"model": model, "t": t, **report}


def pipeline(week, kinds, trees=100, blocked_good=25):
    return [Step("world", world, (), ("orders", "log"), {"week": week}),
            Step("features", build, ("orders", "log"), ("matrix",)),
            Step("labels", labels, ("orders",), ("y",), {"kinds": kinds}),
            Step("split", split, ("orders",), ("train_rows", "test_rows")),
            Step("train", train, ("matrix", "y", "train_rows"), ("model",), {"trees": trees}),
            Step("threshold", threshold, ("model", "test_rows"), ("t",),
                 {"blocked_good": blocked_good}),
            Step("evaluate", evaluate, ("model", "t"), ("report",)),
            Step("register", register, ("model", "t", "report"), ("version",))]


MODELS = {"order_risk": (1, 4), "new_account": (1,), "takeover": (4,)}
runs, spent, by_step = 0, 0, dict.fromkeys(MINUTES, 0)
with tempfile.TemporaryDirectory() as tmp:
    cache = Cache(tmp)
    jobs = [(w, k, {}) for w in range(52) for k in MODELS.values()]
    jobs += [(51, MODELS["order_risk"], {"trees": 100 + 10 * i}) for i in range(1, 31)]
    jobs += [(51, MODELS["order_risk"], {"blocked_good": 25 + i}) for i in range(1, 31)]
    for week, kinds, change in jobs:
        _, ran = run(pipeline(week, kinds, **change), cache)
        runs += 1
        spent += sum(MINUTES[s] for s in ran)
        for s in ran:
            by_step[s] += MINUTES[s]
full = sum(MINUTES.values())
print(f"{runs} runs; without a cache {runs * full / 60:.0f} worker-hours, "
      f"with {spent / 60:.0f}")
print("  retraining (156 runs):", f"{156 * full / 60:.0f} -> "
      f"{(52 * full + 104 * (full - MINUTES['world'] - MINUTES['features'] - MINUTES['split'])) / 60:.0f}")
print("  hours by step with the cache:",
      ", ".join(f"{s} {m / 60:.1f}" for s, m in by_step.items()))
