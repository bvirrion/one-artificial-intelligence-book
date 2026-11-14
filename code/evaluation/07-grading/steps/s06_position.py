import numpy as np
from describe import rubric
from judges import judge, pairs

test = pairs(1000, seed=22, first=0.5)
ask = judge("pair")
words = [w for w, *_ in test]
a_first = np.array(ask(words, [a + "|" + b for _, a, b, _ in test])) > 0.5
b_first = np.array(ask(words, [b + "|" + a for _, a, b, _ in test])) > 0.5
margin = np.array([abs(rubric(w, a) - rubric(w, b)) for w, a, b, _ in test])
flipped = a_first == b_first  # the verdict follows the position, not the reply
print(f"verdicts that change with the order: {flipped.mean():.3f}"
      f" ({flipped.sum()} of {len(test)})")
for m in (1, 2, 3):
    at = margin == m
    first = (a_first & b_first & at).sum()
    print(f"  margin {m} point(s): {at.sum():>4} pairs, flips {flipped[at].mean():.3f},"
          f" of which favour the first reply {first / max(1, flipped[at].sum()):.2f}")
