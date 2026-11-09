"""Exercise 4 and 5: what the clip, the shift and the window do to neighbours and to the offset's score."""
import numpy as np
import scipy.sparse as sp
from shared import RELATIONS, cooccurrences, index, pmi_cells, ppmi, svd_space, unit, vocab
from shared import scorecard as card


def neighbours(X, word, k=6):
    s = X @ X[index[word]]
    s[index[word]] = -1
    return [vocab[i] for i in np.argsort(-s)[:k]]


C = cooccurrences()
r, c, pmi = pmi_cells(C)
single = (C.tocoo().data[pmi < 0] == 1).mean()
print(f"negative PMI cells {(pmi < 0).mean():.3f}, of which from a count of 1: {single:.3f}")
raw = sp.csr_matrix((pmi, (r, c)), shape=C.shape)
SPACES = {"PPMI": svd_space(ppmi(C)), "PMI no clip": svd_space(raw), "shifted, k=5": svd_space(ppmi(C, np.log(5.0))),
          "weight 0.5": svd_space(ppmi(C), weight=0.5), "weight 0": svd_space(ppmi(C), weight=0.0)}
for window in (2, 10):
    SPACES[f"window {window}"] = svd_space(ppmi(cooccurrences(window)))
for name, X in SPACES.items():
    margins = [card(X, r_) for r_ in RELATIONS]
    print(f"{name:13} plural {margins[0][0]:.3f} past {margins[1][0]:.3f} symbol {margins[3][0]:.3f} "
          f"only-b plural {margins[0][2]:.3f} {neighbours(X, 'heat')}")
assert unit  # the helper is imported for readers who extend this script
