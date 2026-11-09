"""Exercise 5: the longest suffix and the rarity threshold of the suffix model, on unseen dev words."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s06_suffixes import DEV, TRAIN, SuffixHMM, accuracy  # noqa: E402


def main():
    out = {}
    for longest in (1, 2, 4, 6):
        for rare in (1, 2, 10, 1000):
            model = SuffixHMM(TRAIN, longest=longest, rare=rare)
            tagged = [model.tag([w for w, _ in s]) for s in DEV]
            out[longest, rare] = round(accuracy(tagged, DEV, lambda w, seen=model.w_ix: w not in seen), 4)
    return out


if __name__ == "__main__":
    print(main())
