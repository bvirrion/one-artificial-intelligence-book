"""Exercise 8: the sloppy seed 2 at two digits, whose share stayed low, run for 600 updates instead of 200."""
from lab.sft import cached

run = cached("lab.reasoning:rlvr_trial", digits=2, sft=1500, seed=2, start="sloppy", updates=600)["points"]
for p in run[::5]:
    print(f"update {p['update']:3d}: share {p['share']:.2f}, direct {p['right_direct'] / p['n_direct']:.2f},"
          f" worked {p['right_worked'] / max(1, p['n_worked']):.2f}, score {p['sampled']:.3f}")
