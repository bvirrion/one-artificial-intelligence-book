"""Sequence models for recommendation on the generated shop (chapter 17)."""
import numpy as np
from lab.recsim import make_recsim
from seqrec import sessions

world = make_recsim(seed=0)  # generated: 5,000 users, 2,000 items, 120 days
data = sessions()  # 12 items each, from lab.recsim; generated once and cached
train, test = data["train_items"], data["test_items"]  # before day 90, from day 90
known = np.isin(test, train).all(axis=1)  # False: an item never seen in training
history, held = test[known, :-1], test[known, -1]  # the 12th item from the first 11

prev, nxt = train[:, :-1].ravel(), train[:, 1:].ravel()
series = world.series_next[prev] == nxt
complement = (world.complement[prev] == nxt) & ~series
repeat = (prev == nxt) & ~series & ~complement
fresh = 1 - series.mean() - complement.mean() - repeat.mean()
print(f"{len(train):,} sessions before day 90 to train on, {len(test):,} after to test")
print(f"{known.sum():,} test sessions whose items all appeared in training")
print(f"next item: next in a series {series.mean():.1%}, the last item's complement "
      f"{complement.mean():.1%},\n  the same again {repeat.mean():.1%}, "
      f"a draw from taste {fresh:.1%}")
