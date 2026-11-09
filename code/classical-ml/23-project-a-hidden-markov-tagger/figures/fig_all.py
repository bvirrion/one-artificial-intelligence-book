"""Figure data for chapter 23: test accuracy per model, learning curves, the confusion matrix, a Viterbi lattice."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s02_baseline import DEV, TEST, TRAIN, MostFrequentTag, accuracy  # noqa: E402
from s06_suffixes import HMM, SuffixHMM  # noqa: E402
from s08_discriminative import Discriminative  # noqa: E402
from s10_curves import tag_all  # noqa: E402

SIZES = (50, 100, 200, 500, 1000, 2000, 4000)


def bars():
    words = [[w for w, _ in s] for s in TEST]
    rows = [("baseline", accuracy([MostFrequentTag(TRAIN).tag(w) for w in words], TEST)),
            ("HMM", accuracy([HMM(TRAIN).tag(w) for w in words], TEST)),
            ("HMM+suffixes", accuracy([SuffixHMM(TRAIN).tag(w) for w in words], TEST)),
            ("softmax", accuracy(tag_all(Discriminative(TRAIN), TEST), TEST))]
    with open(OUT / "bars.csv", "w") as f:
        f.write("i,name,accuracy\n" + "".join(f"{i},{n},{a:.4f}\n" for i, (n, a) in enumerate(rows)))


def curves():
    rows = []
    for n in SIZES:
        hmm, disc = SuffixHMM(TRAIN[:n]), Discriminative(TRAIN[:n])
        rows.append((n, accuracy([hmm.tag([w for w, _ in s]) for s in DEV], DEV), accuracy(tag_all(disc, DEV), DEV)))
    np.savetxt(OUT / "curves.csv", rows, delimiter=",", header="n,hmm,softmax", comments="", fmt=["%d", "%.4f", "%.4f"])


def confusion():
    model = SuffixHMM(TRAIN)
    tags = model.tags
    m = np.zeros((len(tags), len(tags)))
    for s in TEST:
        for p, (_, t) in zip(model.tag([w for w, _ in s]), s, strict=True):
            m[tags.index(t), tags.index(p)] += 1
    rate = m / m.sum(1, keepdims=True)
    rows = [(j, len(tags) - 1 - i, 100 * rate[i, j], int(m[i, j]), 0.0 if i == j else 100 * rate[i, j])
            for i in range(len(tags)) for j in range(len(tags))]  # the true tag's row is drawn top to bottom
    np.savetxt(OUT / "confusion.csv", rows, delimiter=",", header="pred,true,percent,count,error", comments="",
               fmt=["%d", "%d", "%.2f", "%d", "%.2f"])
    wrong = [r for r in rows if r[4] > 0]  # the off-diagonal cells that hold errors, with their counts
    np.savetxt(OUT / "errors.csv", [r[:2] + r[3:4] for r in wrong], delimiter=",", header="pred,true,count",
               comments="", fmt="%d")
    with open(OUT / "tags.txt", "w") as f:
        f.write(",".join(tags) + "\n")


def lattice(sentence="she can watch that light ."):
    model, words = SuffixHMM(TRAIN), sentence.split()
    seen = defaultdict(set)
    for s in TRAIN:
        for w, t in s:
            seen[w].add(t)
    path = model.tag(words)
    rows = [(i, model.tags.index(t), int(t == path[i])) for i, w in enumerate(words) for t in sorted(seen[w])]
    np.savetxt(OUT / "lattice.csv", rows, delimiter=",", header="pos,tag,on_path", comments="", fmt="%d")
    np.savetxt(OUT / "lattice_path.csv", [(i, model.tags.index(t)) for i, t in enumerate(path)], delimiter=",",
               header="pos,tag", comments="", fmt="%d")


if __name__ == "__main__":
    bars()
    curves()
    confusion()
    lattice()
