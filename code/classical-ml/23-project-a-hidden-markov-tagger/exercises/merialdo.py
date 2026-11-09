"""Exercise 7: Baum-Welch on untagged text, started from tables counted on 100 tagged sentences."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s04_viterbi import DEV, HMM, TRAIN, accuracy  # noqa: E402
from s07_unsupervised import e_step  # noqa: E402


def main(iters=10):
    model = HMM(TRAIN[:100])
    untagged = [[w for w, _ in s] for s in TRAIN[:2900]]
    xs = [np.array(model.obs(s)) for s in untagged]
    start, A, B = np.exp(model.log_trans[-1]), np.exp(model.log_trans[:-1]), np.exp(model.log_emit)
    scores = [accuracy([model.tag([w for w, _ in s]) for s in DEV], DEV)]
    for _ in range(iters):
        n_start, n_trans, n_emit, _, _ = e_step(xs, start, A, B)
        start, A = n_start / n_start.sum(), n_trans / n_trans.sum(1, keepdims=True)
        B = (n_emit + 1e-3) / (n_emit + 1e-3).sum(1, keepdims=True)  # keep a little mass on every word
        model.log_trans = np.log(np.vstack([A, start]))
        model.log_emit = np.log(B)
        scores.append(accuracy([model.tag([w for w, _ in s]) for s in DEV], DEV))
    return [round(s, 4) for s in scores]


if __name__ == "__main__":
    print(main())
