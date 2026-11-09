"""Exercise 6: posterior decoding against Viterbi over 20 generated runs of 2000 rolls."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s10_viterbi import posterior, sample, switches, viterbi  # noqa: E402


def main(runs=20):
    rows = []
    for seed in range(runs):
        x, z = sample(2000, seed=seed)
        per_roll, path = posterior(x)[0].argmax(1), viterbi(x)[0]
        rows.append((np.mean(per_roll == z), np.mean(path == z), switches(z), switches(per_roll), switches(path)))
    rows = np.array(rows)
    wins = int(np.sum(rows[:, 0] > rows[:, 1]))
    return [round(float(v), 3) for v in rows.mean(0)], wins


if __name__ == "__main__":
    print(main())
