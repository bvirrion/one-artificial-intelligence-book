from statistics import median

from lab.sft import cached

# lab.rm_trials.pairs_trial: a reward model on the first n of 5000 pairs from the supervised
# model; cached.
print("pairs  held-out (seeds 1, 2, 3)   later policy (seeds 1, 2, 3)   best reply right "
      "(seeds 1, 2, 3)")
for n in (50, 200, 1000, 5000):
    rs = [cached("lab.rm_trials:pairs_trial", n=n, seed=seed) for seed in (1, 2, 3)]
    cells = ["  ".join(f"{r[k]:.2f}" for r in rs) for k in ("held", "later", "best_right")]
    print(f"{n:5d}  {cells[0]:<25}  {cells[1]:<29}  {cells[2]}")
    print(f"       medians: {median(r['held'] for r in rs):.2f}, "
          f"{median(r['later'] for r in rs):.2f},"
          f" {median(r['best_right'] for r in rs):.2f}")
