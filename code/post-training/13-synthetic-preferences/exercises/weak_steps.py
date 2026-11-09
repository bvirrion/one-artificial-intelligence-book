"""Exercise 6: synthetic pairs ranked by source, with the weak model trained 50, 200 or 600 of the strong model's
1000 steps. Seed 1; each run is cached."""
from lab.sft import cached

print("weak steps  strong right  weak right  labels right  RM held-out  best-of-8 gold")
for steps in (50, 200, 600):
    kw = {"weak_steps": steps} if steps != 200 else {}
    r = cached("lab.raters:source_trial", seed=1, **kw)
    print(f"{steps:10d}  {r['strong_right']:12.2f}  {r['weak_right']:10.2f}  {r['label_accuracy']:12.3f}"
          f"  {r['rm_held']:11.3f}  {r['best_of_8']:14.2f}")
