"""Stage 3a: candidates from chapter 15's item tower, and how many of the best
substitutes they hold (chapter 28)."""
import numpy as np
from subshop import CAT, CUT, ITEM, KNOWN, LAUNCH, N, best, candidates, events

print(f"item tower: {KNOWN.sum():,} items indexed, {ITEM[KNOWN].nbytes / 1e6:.3f} MB; "
      f"{(~KNOWN).sum()} have no vector")
users, wanted, day = events(5_000, CUT, 120, seed=11)  # the days after training
new = ~KNOWN[wanted]
print(f"test events on days {CUT}-119: {len(users):,}; the wanted item has no vector "
      f"in {new.sum()} ({new.mean():.3f})")
users, wanted, day = users[~new], wanted[~new], day[~new]

truth = best(users, wanted, day)
cands = candidates(wanted, day, n=75)
print("candidates  recall of the 3 best substitutes")
for n in (5, 10, 25, 50, 75):
    hit = np.mean([len(t & set(c[:n])) / 3 for t, c in zip(truth, cands, strict=True)])
    print(f"{n:10d}  {hit:.3f}")
rng = np.random.default_rng(0)
hit = []
for t, w, d in zip(truth, wanted, day, strict=True):
    ok = np.flatnonzero((CAT == CAT[w]) & (LAUNCH <= d) & (np.arange(N) != w))
    hit.append(len(t & set(rng.choice(ok, 50, replace=False))) / 3)
print(f"50 at random from the category: {np.mean(hit):.3f}")
