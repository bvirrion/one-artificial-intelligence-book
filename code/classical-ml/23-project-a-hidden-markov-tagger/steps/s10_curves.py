import numpy as np
from s02_baseline import DEV, TRAIN, accuracy
from s06_suffixes import SuffixHMM
from s08_discriminative import Discriminative, table


def tag_all(disc, sents):
    """All tokens at once, then cut back into sentences: the window model needs no left-to-right pass."""
    flat = disc.model.predict(table(sents)[0])
    return np.split(flat, np.cumsum([len(s) for s in sents])[:-1])


if __name__ == "__main__":
    print("training sentences   HMM with suffixes   window softmax   softmax - HMM")
    for n in (50, 100, 500, 1000, 4000):
        hmm, disc = SuffixHMM(TRAIN[:n]), Discriminative(TRAIN[:n])
        a = accuracy([hmm.tag([w for w, _ in s]) for s in DEV], DEV)
        b = accuracy(tag_all(disc, DEV), DEV)
        print(f"{n:18d} {a:19.4f} {b:16.4f} {b - a:15.4f}")
