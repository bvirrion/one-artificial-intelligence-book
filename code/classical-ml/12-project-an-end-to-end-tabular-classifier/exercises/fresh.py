"""Exercise 4: does the bootstrap interval cover? The generator can give us fresh test sets, which real life cannot."""
import common  # noqa: F401
import numpy as np
from s01_table import campaign
from s04_pipeline import pipeline
from s06_sentinel import with_flag
from s09_models import FINAL, split
from sklearn.metrics import roc_auc_score


def main(fresh=20, boots=300):
    fit, _, last = split(with_flag(campaign()))
    model = pipeline(FINAL).fit(fit[FINAL], fit["y"])
    y, score = last["y"].to_numpy(), model.predict_proba(last[FINAL])[:, 1]
    rng = np.random.default_rng(0)
    boot = [roc_auc_score(y[p], score[p]) for p in (rng.integers(0, len(y), len(y)) for _ in range(boots))]
    others = []
    for seed in range(1, fresh + 1):
        _, _, new = split(with_flag(campaign(seed=seed)))
        others.append(roc_auc_score(new["y"], model.predict_proba(new[FINAL])[:, 1]))
    return float(np.std(boot)), float(np.std(others)), float(np.mean(others))


if __name__ == "__main__":
    print("bootstrap sd {:.4f}  sd over fresh test sets {:.4f}  their mean {:.3f}".format(*main()))
