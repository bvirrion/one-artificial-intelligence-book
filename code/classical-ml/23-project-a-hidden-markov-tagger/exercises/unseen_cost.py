"""Weekend problem: the cost of a word never seen, as the training set shrinks."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s06_suffixes import DEV, HMM, TRAIN, SuffixHMM, accuracy  # noqa: E402


def main():
    out = {}
    for n in (100, 400, 1000, 4000):
        seen = {w for s in TRAIN[:n] for w, _ in s}
        unseen_share = float(np.mean([w not in seen for s in DEV for w, _ in s]))
        row = [n, round(unseen_share, 3)]
        for model in (HMM(TRAIN[:n]), SuffixHMM(TRAIN[:n])):
            tagged = [model.tag([w for w, _ in s]) for s in DEV]
            errors = [(w not in seen) for ps, s in zip(tagged, DEV, strict=True)
                      for p, (w, t) in zip(ps, s, strict=True) if p != t]
            row += [round(accuracy(tagged, DEV), 4), round(float(np.mean(errors)), 3)]
        out[n] = tuple(row[1:])
    return out


if __name__ == "__main__":
    for n, row in main().items():
        print(n, row)
