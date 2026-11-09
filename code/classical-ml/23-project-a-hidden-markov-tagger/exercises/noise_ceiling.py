"""Exercise 8: the same tagger trained and scored on a corpus generated without the planted annotation noise."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s02_baseline  # noqa: E402
from s01_grammar import generate  # noqa: E402
from s06_suffixes import SuffixHMM, accuracy  # noqa: E402


def main():
    out = {}
    for noise in (0.03, 0.0):
        corpus = generate(6000, noise=noise)
        train, dev = corpus[:4000], corpus[4000:5000]
        model = SuffixHMM(train)
        out[noise] = round(accuracy([model.tag([w for w, _ in s]) for s in dev], dev), 4)
    assert s02_baseline.TRAIN[0] == generate(6000)[0]  # the chapter's own corpus is the noisy one
    return out


if __name__ == "__main__":
    print(main())
