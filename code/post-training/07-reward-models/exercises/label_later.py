"""Exercise 7: spend labels on the later policy's own replies: ch. 6's 2000 pairs plus 0, 200 or 1000 fresh pairs
from the later policy, three seeds."""
from lab.sft import cached

print("later pairs added  seed  held-out  later policy  best reply right")
for n in (0, 200, 1000):
    for seed in (1, 2, 3):
        r = cached("lab.rm_trials:onpolicy_trial", seed=seed, n_later=n)  # about 30 s each, cached
        print(f"{n:17d}  {seed:4d}  {r['held']:8.3f}  {r['later']:12.3f}  {r['best_right']:16.2f}")
