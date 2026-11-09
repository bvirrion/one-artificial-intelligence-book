"""Exercise 3: the share of dev sentences tagged entirely right, against the token accuracy."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s06_suffixes import DEV, TRAIN, SuffixHMM, accuracy  # noqa: E402


def main():
    model = SuffixHMM(TRAIN)
    tagged = [model.tag([w for w, _ in s]) for s in DEV]
    whole = np.mean([all(p == t for p, (_, t) in zip(ps, s, strict=True)) for ps, s in zip(tagged, DEV, strict=True)])
    mean_len = np.mean([len(s) for s in DEV])
    tok = accuracy(tagged, DEV)
    return round(tok, 4), round(float(whole), 3), round(float(mean_len), 1), round(float(tok ** mean_len), 3)


if __name__ == "__main__":
    print(main())
