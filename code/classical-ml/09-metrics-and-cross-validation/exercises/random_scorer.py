"""Exercises 2 and 7: AUC and average precision of a scorer that knows nothing, or is backwards."""
import common  # noqa: F401
import numpy as np
from s02_confusion import scored
from s05_roc import auc_pairs
from s06_prevalence import average_precision


def main():
    y, score = scored()
    rng = np.random.default_rng(0)
    noise = rng.random(len(y))
    ties = (score > 0.01).astype(float)
    rows = {"model": auc_pairs(y, score), "random": auc_pairs(y, noise), "backwards": auc_pairs(y, -score),
            "two values": auc_pairs(y, ties), "constant": auc_pairs(y, np.zeros_like(score))}
    baseline = []
    for prevalence in (0.5, 0.05, 0.005):
        y, _ = scored(prevalence)
        baseline.append((prevalence, float(average_precision(y, rng.random(len(y)))), float(y.mean())))
    return {k: float(v) for k, v in rows.items()}, baseline


if __name__ == "__main__":
    rows, baseline = main()
    print(rows)
    print(baseline)
