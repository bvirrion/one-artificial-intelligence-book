"""Transitions from the last two items, backing off to the last one where the pair is unseen."""
from collections import Counter, defaultdict

import skit as K

pairs = defaultdict(Counter)
for s in K.train:
    for a, b, c in zip(s[:-2], s[1:-1], s[2:], strict=True):
        pairs[(a, b)][c] += 1
score = K.transitions(K.history).copy()
found = 0
for i, h in enumerate(K.history):
    nxt = pairs.get((h[-2], h[-1]))
    if nxt:
        found += 1
        for item, c in nxt.items():
            score[i, item] += 1_000 * c  # the pair's counts first, the last item's after
print(f"test histories whose last two items were seen together in training: {found / len(K.held):.1%}")
print(f"recall at 10: last item {K.judge(K.transitions(K.history))[0]:.4f}, "
      f"last two items {K.judge(score)[0]:.4f}")
