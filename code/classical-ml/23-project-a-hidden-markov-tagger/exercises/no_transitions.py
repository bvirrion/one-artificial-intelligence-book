"""Exercise 4: an HMM whose transitions are all equal tags each word alone, by its emissions."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s04_viterbi import DEV, HMM, TRAIN, accuracy  # noqa: E402


def main():
    model = HMM(TRAIN)
    flat = HMM(TRAIN)
    flat.log_trans = np.full_like(flat.log_trans, -np.log(len(flat.tags)))
    words = [[w for w, _ in s] for s in DEV]
    by_emission = [[model.tags[int(i)] for i in model.emissions(w).argmax(1)] for w in words]
    a, b, c = (accuracy(x, DEV) for x in ([model.tag(w) for w in words], [flat.tag(w) for w in words], by_emission))
    return round(a, 4), round(b, 4), round(c, 4)


if __name__ == "__main__":
    print(main())
