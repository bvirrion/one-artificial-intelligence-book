"""How untruthful GSP is, by how steeply attention falls down the slots: the share of
searches where an advertiser gains by not bidding its value, for six exponents."""
import numpy as np
from adkit import upto
from lab.recsim import examination

S = upto("s08_gsp", "gain, best = np.zeros(")
print("eta   slot weights          searches with a gain   mean gain")
for eta in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
    S.THETA = examination(np.arange(S.SLOTS), eta)
    gain = np.zeros(len(S.value))
    for j in range(S.cand.shape[1]):
        truthful = S.surplus_of(j, S.value)
        for m in np.round(np.arange(0.0, 2.01, 0.05), 2):
            bid = S.value.copy()
            bid[:, j] = m * S.value[:, j]
            gain = np.maximum(gain, S.surplus_of(j, bid) - truthful)
    print(f"{eta:4.2f}  {np.array2string(S.THETA, precision=3):20s} "
          f"{(gain > 1e-12).mean():18.1%} {gain[gain > 1e-12].mean():11.4f}")
